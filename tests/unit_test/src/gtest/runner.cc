//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#include "runner.h"

#include <errno.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <linux/limits.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>

extern char** environ;

namespace pccl_ut {

namespace {

using Clock = std::chrono::steady_clock;
using Envs = std::vector<std::pair<std::string, std::string>>;

constexpr int kKillGraceMs = 5000;
constexpr int kUnkillableWaitMs = 10000;  // Guard against kernel/driver D-state hangs.
constexpr int kCleanExitGraceMs = 200;    // Grace for transient helpers (e.g. OpenMPI orted) on exit 0.
constexpr int kReapWaitMs = 5000;
constexpr int kExitDeviceWedged = 86;     // Distinct exit code signaling unsafe local cleanup to CI.
constexpr double kMinStartBudgetSec = 5.0;
constexpr size_t kMaxReadPerPump = 1 << 20;

struct GlobalConfig {
  std::string bin_dir;
  std::string config_root;
  int cards = 0;
  int case_timeout_override = 0;
  int total_timeout_sec = 0;
  bool verbose = false;
  bool allow_skip = false;
  std::vector<std::string> visible_devices;
  Clock::time_point start_time = Clock::now();
};

GlobalConfig& Config() {
  static GlobalConfig cfg;
  return cfg;
}

struct RunResult {
  bool passed = false;
  bool fatal_stop = false;
  std::string failure;
  std::string command_line;
  std::string output;
};

volatile sig_atomic_t g_active_pgid = 0;
volatile sig_atomic_t g_stop_signal = 0;
bool g_device_wedged = false;
bool g_stop_failure_recorded = false;

// First SIGINT/SIGTERM stops the active case and skips remaining cases so GTest
// flushes summary and XML; a second signal terminates immediately.
void OnTerminationSignal(int sig) {
  pid_t pgid = static_cast<pid_t>(g_active_pgid);
  if (pgid > 0) kill(-pgid, SIGKILL);
  if (g_stop_signal != 0) {
    signal(sig, SIG_DFL);
    raise(sig);
    return;
  }
  g_stop_signal = sig;
}

void InstallSignalHandlers() {
  struct sigaction sa;
  memset(&sa, 0, sizeof(sa));
  sa.sa_handler = OnTerminationSignal;
  sigemptyset(&sa.sa_mask);
  sigaddset(&sa.sa_mask, SIGINT);
  sigaddset(&sa.sa_mask, SIGTERM);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
}

double SecondsSince(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

double RemainingBudgetSec() {
  const GlobalConfig& cfg = Config();
  return cfg.total_timeout_sec <= 0 ? 1e18
                                    : static_cast<double>(cfg.total_timeout_sec) - SecondsSince(cfg.start_time);
}

// Keeps the leading 16 KiB and trailing 48 KiB; compacts tail at 2x capacity for amortized O(1).
class LogBuffer {
 public:
  void Append(const char* data, size_t n) {
    if (head_.size() < kHeadKeep) {
      size_t take = std::min(n, kHeadKeep - head_.size());
      head_.append(data, take);
      data += take;
      n -= take;
    }
    if (n == 0) return;
    tail_.append(data, n);
    if (tail_.size() > 2 * kTailKeep) {
      dropped_ += tail_.size() - kTailKeep;
      tail_.erase(0, tail_.size() - kTailKeep);
    }
  }

  std::string Str() const {
    size_t cut = tail_.size() > kTailKeep ? tail_.size() - kTailKeep : 0;
    if (dropped_ + cut == 0) return head_ + tail_;
    return head_ + "\n... [" + std::to_string(dropped_ + cut) + " bytes truncated] ...\n" +
           tail_.substr(cut);
  }

 private:
  static constexpr size_t kHeadKeep = 16 * 1024;
  static constexpr size_t kTailKeep = 48 * 1024;
  std::string head_;
  std::string tail_;
  size_t dropped_ = 0;
};

std::string DetectBinDir() {
  char buf[PATH_MAX];
  ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf));
  if (len <= 0 || static_cast<size_t>(len) >= sizeof(buf)) return ".";
  std::string exe(buf, static_cast<size_t>(len));
  size_t slash = exe.find_last_of('/');
  return slash == std::string::npos ? "." : (slash == 0 ? "/" : exe.substr(0, slash));
}

std::string DetectConfigRoot(const std::string& bin_dir) {
  struct stat st;
  for (const std::string& dir : {bin_dir + "/..", bin_dir + "/../tests/unit_test",
                                 bin_dir + "/../../pccl/tests/unit_test",
                                 std::string("."), std::string("./tests/unit_test")}) {
    if (stat((dir + "/hggc_graph_test_configs").c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return dir;
  }
  return "";
}

std::string JoinPath(const std::string& base, const std::string& rel) {
  if ((!rel.empty() && rel[0] == '/') || base.empty()) return rel;
  return base.back() == '/' ? (base + rel) : (base + "/" + rel);
}

std::vector<std::string> SplitCsv(const std::string& csv) {
  std::vector<std::string> items;
  std::stringstream ss(csv);
  for (std::string tok; std::getline(ss, tok, ',');) {
    size_t s = 0, e = tok.size();
    while (s < e && std::isspace(static_cast<unsigned char>(tok[s]))) ++s;
    while (e > s && std::isspace(static_cast<unsigned char>(tok[e - 1]))) --e;
    if (e > s) items.push_back(tok.substr(s, e - s));
  }
  return items;
}

std::string SanitizeTestName(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) out.push_back((std::isalnum(static_cast<unsigned char>(c)) || c == '_') ? c : '_');
  return out.empty() ? "Test" : out;
}

std::string FormatCommand(const Envs& envs, const std::vector<std::string>& argv) {
  std::ostringstream oss;
  for (const auto& kv : envs) oss << kv.first << "=" << kv.second << " ";
  for (size_t i = 0; i < argv.size(); ++i) oss << (i ? " " : "") << argv[i];
  return oss.str();
}

void PrintUsage(const char* prog) {
  std::cout << "Usage: " << prog << " [options] [gtest options]\n"
            << "Coordinator options:\n"
            << "  --bin_dir=<dir>         Directory containing unit test executables (default: binary dir)\n"
            << "  --config_root=<dir>     Root directory containing hggc_graph_test_configs/ (default: auto)\n"
            << "  --cards=<N>             Declared card allocation for this run (optional check)\n"
            << "  --case_timeout=<sec>    Override per-subcase timeout in seconds\n"
            << "  --total_timeout=<sec>   Soft total budget in seconds (stops starting new cases)\n"
            << "  --allow_skip            Do not fail the run when selected cases are skipped\n"
            << "  --verbose               Print captured child output even on PASS\n"
            << "  --help                  Print this help message\n";
}

bool ParsePositiveInt(const std::string& val, int* out) {
  if (val.empty()) return false;
  char* end = nullptr;
  long parsed = strtol(val.c_str(), &end, 10);
  if (!end || *end != '\0' || parsed <= 0 || parsed > 1000000) return false;
  *out = static_cast<int>(parsed);
  return true;
}

// Matches "--flag=val" or "--flag val". Returns 1 on match, 0 on mismatch, -1 on missing value.
int MatchFlag(int argc, char** argv, int* idx, const char* flag, std::string* val) {
  const std::string arg = argv[*idx];
  const size_t flen = strlen(flag);
  if (arg == flag) {
    if (*idx + 1 >= argc) {
      std::cerr << "Missing value for option: " << flag << "\n";
      return -1;
    }
    *val = argv[++(*idx)];
    return 1;
  }
  if (arg.size() > flen && arg.compare(0, flen, flag) == 0 && arg[flen] == '=') {
    *val = arg.substr(flen + 1);
    return 1;
  }
  return 0;
}

int InitConfig(int argc, char** argv) {
  InstallSignalHandlers();
  GlobalConfig& cfg = Config();
  cfg.bin_dir = DetectBinDir();
  cfg.config_root = DetectConfigRoot(cfg.bin_dir);
  cfg.start_time = Clock::now();
  const char* vis = getenv("HGGC_VISIBLE_DEVICES");
  if (vis && vis[0] != '\0') cfg.visible_devices = SplitCsv(vis);

  const std::pair<const char*, std::string*> str_flags[] = {
      {"--bin_dir", &cfg.bin_dir}, {"--config_root", &cfg.config_root},
  };
  const std::pair<const char*, int*> int_flags[] = {
      {"--cards", &cfg.cards},
      {"--case_timeout", &cfg.case_timeout_override},
      {"--total_timeout", &cfg.total_timeout_sec},
  };

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return 1;
    }
    if (arg == "--verbose" || arg == "-v") {
      cfg.verbose = true;
      continue;
    }
    if (arg == "--allow_skip") {
      cfg.allow_skip = true;
      continue;
    }
    std::string val;
    bool handled = false;
    for (const auto& f : str_flags) {
      int m = MatchFlag(argc, argv, &i, f.first, &val);
      if (m < 0) return -1;
      if (m > 0) {
        *f.second = val;
        handled = true;
        break;
      }
    }
    if (handled) continue;
    for (const auto& f : int_flags) {
      int m = MatchFlag(argc, argv, &i, f.first, &val);
      if (m < 0) return -1;
      if (m > 0) {
        if (!ParsePositiveInt(val, f.second)) {
          std::cerr << "Invalid " << f.first << " value: " << val << "\n";
          return -1;
        }
        handled = true;
        break;
      }
    }
    if (!handled) {
      std::cerr << "Unknown option: " << arg << "\n";
      PrintUsage(argv[0]);
      return -1;
    }
  }

  if (cfg.cards > 0 && !cfg.visible_devices.empty() &&
      static_cast<int>(cfg.visible_devices.size()) < cfg.cards &&
      !::testing::GTEST_FLAG(list_tests)) {
    std::cerr << "Error: --cards=" << cfg.cards << " exceeds visible devices ("
              << cfg.visible_devices.size() << ") in HGGC_VISIBLE_DEVICES\n";
    return -1;
  }
  return 0;
}

// Maps logical sub-topology indices (e.g. "0,3") onto parent HGGC_VISIBLE_DEVICES ("4,5,6,7" -> "4,7").
std::string MapLogicalDevices(const std::string& logical_csv,
                              const std::vector<std::string>& parent_visible,
                              std::string* error) {
  if (logical_csv.empty()) return "";
  std::vector<std::string> logical = SplitCsv(logical_csv);
  if (logical.empty() || parent_visible.empty()) return logical_csv;

  std::ostringstream mapped;
  for (size_t i = 0; i < logical.size(); ++i) {
    char* end = nullptr;
    long idx = strtol(logical[i].c_str(), &end, 10);
    if (!end || *end != '\0' || idx < 0 || static_cast<size_t>(idx) >= parent_visible.size()) {
      *error = "Logical device index '" + logical[i] + "' exceeds visible device count (" +
               std::to_string(parent_visible.size()) + ")";
      return "";
    }
    if (i > 0) mapped << ",";
    mapped << parent_visible[static_cast<size_t>(idx)];
  }
  return mapped.str();
}

// Strips GTEST_* so coordinator sharding/XML settings do not leak into workers.
std::vector<std::string> BuildChildEnv(const Envs& overrides) {
  std::vector<std::string> env;
  for (char** e = environ; e && *e; ++e) {
    std::string kv(*e);
    std::string key = kv.substr(0, kv.find('='));
    if (key.compare(0, 6, "GTEST_") == 0) continue;
    bool overridden = std::any_of(overrides.begin(), overrides.end(),
                                  [&](const auto& o) { return o.first == key; });
    if (!overridden) env.push_back(std::move(kv));
  }
  for (const auto& o : overrides) env.push_back(o.first + "=" + o.second);
  return env;
}

std::vector<char*> ToCStrings(const std::vector<std::string>& v) {
  std::vector<char*> out;
  out.reserve(v.size() + 1);
  for (const auto& s : v) out.push_back(const_cast<char*>(s.c_str()));
  out.push_back(nullptr);
  return out;
}

// Blocks SIGINT/SIGTERM across fork() until g_active_pgid is published; child calls only async-signal-safe APIs.
bool SpawnChild(const std::vector<std::string>& argv, const std::vector<std::string>& envv,
                pid_t* out_pid, int* out_fd, std::string* error) {
  std::vector<char*> c_argv = ToCStrings(argv);
  std::vector<char*> c_envp = ToCStrings(envv);

  int fds[2];
  if (pipe2(fds, O_CLOEXEC) != 0) {
    *error = std::string("pipe2() failed: ") + strerror(errno);
    return false;
  }

  sigset_t block, old_mask;
  sigemptyset(&block);
  sigaddset(&block, SIGINT);
  sigaddset(&block, SIGTERM);
  sigprocmask(SIG_BLOCK, &block, &old_mask);
  if (g_stop_signal != 0) {
    sigprocmask(SIG_SETMASK, &old_mask, nullptr);
    close(fds[0]);
    close(fds[1]);
    *error = std::string("Interrupted by signal ") + strsignal(g_stop_signal) + " before fork";
    return false;
  }

  const pid_t parent_pid = getpid();
  const pid_t pid = fork();
  if (pid == 0) {
    setpgid(0, 0);
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    if (getppid() != parent_pid) _exit(127);
    signal(SIGINT, SIG_DFL);
    signal(SIGTERM, SIG_DFL);
    sigprocmask(SIG_SETMASK, &old_mask, nullptr);
    int devnull = open("/dev/null", O_RDONLY);
    if (devnull >= 0 && devnull != STDIN_FILENO) {
      dup2(devnull, STDIN_FILENO);
      close(devnull);
    }
    dup2(fds[1], STDOUT_FILENO);
    dup2(fds[1], STDERR_FILENO);
    execvpe(c_argv[0], c_argv.data(), c_envp.data());
    static constexpr char kErr[] = "pcclUnitTest: execvpe failed\n";
    ssize_t ignored = write(STDERR_FILENO, kErr, sizeof(kErr) - 1);
    (void)ignored;
    _exit(127);
  }

  const int fork_errno = errno;
  close(fds[1]);
  if (pid < 0) {
    sigprocmask(SIG_SETMASK, &old_mask, nullptr);
    close(fds[0]);
    *error = std::string("fork() failed: ") + strerror(fork_errno);
    return false;
  }
  setpgid(pid, pid);
  g_active_pgid = static_cast<sig_atomic_t>(pid);
  sigprocmask(SIG_SETMASK, &old_mask, nullptr);

  int flags = fcntl(fds[0], F_GETFL, 0);
  if (flags >= 0) fcntl(fds[0], F_SETFL, flags | O_NONBLOCK);
  *out_pid = pid;
  *out_fd = fds[0];
  return true;
}

// Caps each pump to kMaxReadPerPump so chatty workers cannot starve deadline checks. Returns true on EOF.
bool DrainFd(int fd, LogBuffer* buf, size_t max_bytes = kMaxReadPerPump) {
  char tmp[4096];
  size_t total = 0;
  while (total < max_bytes) {
    ssize_t n = read(fd, tmp, sizeof(tmp));
    if (n > 0) {
      buf->Append(tmp, static_cast<size_t>(n));
      total += static_cast<size_t>(n);
    } else if (n == 0) {
      return true;
    } else if (errno != EINTR) {
      return false;
    }
  }
  return false;
}

struct ChildIo {
  pid_t pid = -1;
  int fd = -1;
  bool eof = false;
  LogBuffer log;
  int status = 0;
};

enum class Wait { kExited, kDeadline, kInterrupted, kError };

Wait PumpUntil(ChildIo* c, Clock::time_point deadline, bool honor_stop) {
  for (;;) {
    if (!c->eof) {
      struct pollfd pfd = {c->fd, POLLIN, 0};
      poll(&pfd, 1, 50);
      c->eof = DrainFd(c->fd, &c->log);
    } else {
      usleep(20000);
    }
    pid_t w = waitpid(c->pid, &c->status, WNOHANG);
    if (w == c->pid) return Wait::kExited;
    if (w < 0 && errno != EINTR) return Wait::kError;
    if (honor_stop && g_stop_signal != 0) return Wait::kInterrupted;
    if (Clock::now() >= deadline) return Wait::kDeadline;
  }
}

enum class ReapStatus { kClean, kKilledResidual, kWedged };

bool DrainZombies() {
  pid_t r;
  while ((r = waitpid(-1, nullptr, WNOHANG)) > 0 || (r < 0 && errno == EINTR)) {}
  return r < 0 && errno == ECHILD;
}

bool ProcessGroupAlive(pid_t pgid) {
  return kill(-pgid, 0) == 0 || errno == EPERM;
}

// Reaps reparented subreaper children (including ranks that left the initial pgid via setsid/setpgid).
// On a clean worker exit, allows a brief grace period for transient runtime helpers (e.g. OpenMPI orted)
// to exit on their own before force-killing genuine leaks and failing the case.
ReapStatus ReapDescendants(pid_t pgid, int clean_grace_ms) {
  if (DrainZombies() && !ProcessGroupAlive(pgid)) return ReapStatus::kClean;
  if (clean_grace_ms > 0) {
    const auto grace_end = Clock::now() + std::chrono::milliseconds(clean_grace_ms);
    while (Clock::now() < grace_end) {
      usleep(5000);
      if (DrainZombies() && !ProcessGroupAlive(pgid)) return ReapStatus::kClean;
    }
  }

  char children_path[64];
  snprintf(children_path, sizeof(children_path), "/proc/self/task/%d/children", static_cast<int>(getpid()));
  const auto end = Clock::now() + std::chrono::milliseconds(kReapWaitMs);
  for (;;) {
    kill(-pgid, SIGKILL);
    std::ifstream in(children_path);
    for (long c; in >> c;) {
      if (c > 0) {
        kill(-static_cast<pid_t>(c), SIGKILL);
        kill(static_cast<pid_t>(c), SIGKILL);
      }
    }
    if (DrainZombies() && !ProcessGroupAlive(pgid)) return ReapStatus::kKilledResidual;
    if (Clock::now() >= end) return ReapStatus::kWedged;
    usleep(10000);
  }
}

void Execute(const std::vector<std::string>& argv, const Envs& envs, int timeout_sec,
             bool budget_clamped, RunResult* result) {
  ChildIo c;
  const auto started = Clock::now();
  std::string err;
  if (!SpawnChild(argv, BuildChildEnv(envs), &c.pid, &c.fd, &err)) {
    if (g_stop_signal != 0) result->fatal_stop = true;
    result->failure = "Setup/wait error: " + err;
    return;
  }

  bool reaped = false;
  bool timed_out = false;
  bool interrupted = false;
  switch (PumpUntil(&c, started + std::chrono::seconds(timeout_sec), /*honor_stop=*/true)) {
    case Wait::kExited:
      reaped = true;
      break;
    case Wait::kDeadline:
      timed_out = true;
      kill(-c.pid, SIGTERM);
      reaped = PumpUntil(&c, Clock::now() + std::chrono::milliseconds(kKillGraceMs), false) == Wait::kExited;
      break;
    case Wait::kInterrupted:
      interrupted = true;
      break;
    case Wait::kError:
      err = std::string("waitpid() failed: ") + strerror(errno);
      break;
  }

  bool unkillable = false;
  if (!reaped && err.empty()) {
    kill(-c.pid, SIGKILL);
    reaped = PumpUntil(&c, Clock::now() + std::chrono::milliseconds(kUnkillableWaitMs), false) == Wait::kExited;
    if (!reaped) {
      unkillable = true;
      g_device_wedged = true;
    }
  }

  const bool clean_exit = reaped && err.empty() && !timed_out && !interrupted &&
                          WIFEXITED(c.status) && WEXITSTATUS(c.status) == 0;
  g_active_pgid = 0;
  const ReapStatus reap_status = ReapDescendants(c.pid, clean_exit ? kCleanExitGraceMs : 0);
  const bool descendants_wedged = reap_status == ReapStatus::kWedged;
  const bool left_residual = reap_status == ReapStatus::kKilledResidual;
  if (descendants_wedged) g_device_wedged = true;
  if (!c.eof) DrainFd(c.fd, &c.log, (unkillable || descendants_wedged) ? kMaxReadPerPump : SIZE_MAX);
  close(c.fd);

  result->output = c.log.Str();
  const double dur = SecondsSince(started);
  if (reaped && !descendants_wedged && !left_residual && err.empty() && !timed_out && !interrupted &&
      WIFEXITED(c.status) && WEXITSTATUS(c.status) == 0) {
    result->passed = true;
    return;
  }

  std::ostringstream msg;
  if (!err.empty()) {
    msg << "Setup/wait error: " << err;
    if (descendants_wedged) result->fatal_stop = true;
  } else if (unkillable) {
    msg << "Worker survived SIGKILL for " << kUnkillableWaitMs / 1000
        << "s (stuck in kernel/driver?); remaining cases will not run";
    result->fatal_stop = true;
  } else if (descendants_wedged) {
    msg << "Descendant process(es) survived SIGKILL for " << kReapWaitMs / 1000
        << "s (stuck in kernel/driver?); remaining cases will not run";
    result->fatal_stop = true;
  } else if (interrupted) {
    msg << "Worker interrupted by coordinator signal after " << dur << "s";
    result->fatal_stop = true;
  } else if (timed_out && budget_clamped) {
    msg << "Worker stopped by total budget after " << dur << "s (case timeout clamped to " << timeout_sec << "s)";
    result->fatal_stop = true;
  } else if (timed_out) {
    msg << "Worker TIMED OUT after " << dur << "s (limit " << timeout_sec << "s)";
  } else if (WIFSIGNALED(c.status)) {
    int sig = WTERMSIG(c.status);
    msg << "Worker killed by signal " << sig << " (" << strsignal(sig) << ") after " << dur << "s";
  } else if (WIFEXITED(c.status) && WEXITSTATUS(c.status) == 0 && left_residual) {
    msg << "Worker exited 0 after " << dur << "s but left residual descendant process(es) (killed during cleanup)";
  } else {
    msg << "Worker failed with exit code " << (WIFEXITED(c.status) ? WEXITSTATUS(c.status) : -1)
        << " after " << dur << "s";
  }
  result->failure = msg.str();
}

RunResult RunWorker(const RunSpec& spec) {
  const GlobalConfig& cfg = Config();
  RunResult result;

  int timeout_sec = cfg.case_timeout_override > 0 ? cfg.case_timeout_override : spec.timeout_sec;
  if (timeout_sec <= 0) timeout_sec = 120;
  bool budget_clamped = false;
  const double remaining = RemainingBudgetSec();
  if (remaining < timeout_sec) {
    timeout_sec = std::max(1, static_cast<int>(std::floor(remaining)));
    budget_clamped = true;
  }

  const std::string exe_path = JoinPath(cfg.bin_dir, spec.binary);
  if (access(exe_path.c_str(), X_OK) != 0) {
    result.failure = "Setup/wait error: Unit test binary not found or not executable: " + exe_path;
    return result;
  }

  std::vector<std::string> run_args = spec.args;
  if ((cfg.case_timeout_override > 0 || timeout_sec > 120) &&
      (spec.binary == "pcclCommGrowTest" || spec.binary == "pcclCommRevokeTest")) {
    // Grow/Revoke default to alarm(120); keep their internal alarm beyond our deadline.
    run_args.push_back("--timeout=" + std::to_string(timeout_sec + 5));
  }
  if (!spec.config_file.empty()) {
    const std::string cfg_path = JoinPath(cfg.config_root, spec.config_file);
    if (access(cfg_path.c_str(), R_OK) != 0) {
      result.failure = "Setup/wait error: Test config not found: " + cfg_path +
                       " (pass --config_root=<dir containing hggc_graph_test_configs/>)";
      return result;
    }
    run_args.push_back("--test_config_file");
    run_args.push_back(cfg_path);
  }

  Envs envs = spec.envs;
  std::string map_err;
  const std::string mapped = MapLogicalDevices(spec.devices, cfg.visible_devices, &map_err);
  if (!map_err.empty()) {
    result.failure = "Setup/wait error: " + map_err;
    return result;
  }
  if (!mapped.empty()) {
    envs.emplace_back("HGGC_VISIBLE_DEVICES", mapped);
  } else if (spec.use_mpi) {
    const char* vis = getenv("HGGC_VISIBLE_DEVICES");
    if (vis && vis[0] != '\0') envs.emplace_back("HGGC_VISIBLE_DEVICES", vis);
  }

  std::vector<std::string> argv;
  if (spec.use_mpi) {
    argv = {"mpirun", "--allow-run-as-root", "-np", std::to_string(spec.np)};
    argv.insert(argv.end(), spec.mpi_args.begin(), spec.mpi_args.end());
    for (const auto& kv : envs) {
      argv.push_back("-x");
      argv.push_back(kv.first + "=" + kv.second);
    }
  }
  argv.push_back(exe_path);
  argv.insert(argv.end(), run_args.begin(), run_args.end());
  result.command_line = FormatCommand(spec.use_mpi ? Envs{} : envs, argv);

  Execute(argv, envs, timeout_sec, budget_clamped, &result);
  return result;
}

std::string NotRunReason() {
  if (g_stop_signal != 0) return std::string("interrupted by signal ") + strsignal(g_stop_signal);
  if (g_device_wedged) return "a previous case left an unkillable process (device likely wedged)";
  if (RemainingBudgetSec() <= kMinStartBudgetSec) {
    return "total timeout budget (" + std::to_string(Config().total_timeout_sec) + "s) exhausted";
  }
  return "";
}

void ExpectWorkerPass(const RunSpec& spec) {
#ifndef MPI_SUPPORT
  if (spec.use_mpi) GTEST_SKIP() << "Built without MPI support (rebuild with MPI=1)";
#endif
  const std::string why = NotRunReason();
  if (!why.empty()) {
    if (!g_stop_failure_recorded) {
      g_stop_failure_recorded = true;
      ADD_FAILURE() << "Not run (stopping remaining cases): " << why;
      return;
    }
    GTEST_SKIP() << "Not run: " << why;
  }
  RunResult res = RunWorker(spec);
  if (Config().verbose && !res.output.empty()) std::cout << res.output << std::flush;
  if (!res.passed) {
    if (res.fatal_stop) g_stop_failure_recorded = true;
    std::ostringstream msg;
    msg << res.failure;
    if (!res.command_line.empty()) msg << "\nCommand: " << res.command_line;
    if (!res.output.empty()) msg << "\n--- Worker output ---\n" << res.output << "\n--- End output ---";
    ADD_FAILURE() << msg.str();
  }
}

class WorkerTest : public ::testing::Test {
 public:
  explicit WorkerTest(RunSpec spec) : spec_(std::move(spec)) {}
  void TestBody() override { ExpectWorkerPass(spec_); }

 private:
  RunSpec spec_;
};

}  // namespace

void RegisterWorkerCase(const std::string& suite, const std::string& name, RunSpec spec) {
  static std::set<std::string> seen;
  const std::string clean_suite = SanitizeTestName(suite);
  const std::string clean_name = SanitizeTestName(name);
  if (!seen.insert(clean_suite + "." + clean_name).second) {
    std::cerr << "Duplicate test name: " << clean_suite << "." << clean_name << "\n";
    std::exit(2);
  }
  ::testing::RegisterTest(clean_suite.c_str(), clean_name.c_str(), nullptr, nullptr, __FILE__, __LINE__,
                          [s = std::move(spec)]() -> WorkerTest* { return new WorkerTest(s); });
}

RunSpec MakeCollSpec(const std::string& algo, const std::string& proto, const std::string& coll_type,
                     const CollSize& sz, int num_gpus, const std::string& devices) {
  RunSpec spec;
  spec.binary = "collPcclUnitTest";
  spec.envs = {{"NCCL_ALGO", algo}, {"NCCL_PROTO", proto}};
  spec.devices = devices;
  spec.timeout_sec = sz.timeout_sec;
  spec.args = {"--coll_type=" + coll_type, std::string("--dtype=") + sz.dtype};
  if (sz.fixed_elems > 0) {
    spec.args.push_back("--num_elems=" + std::to_string(sz.fixed_elems));
  } else {
    spec.args.push_back("--min_num_elems=" + std::to_string(sz.min_elems));
    spec.args.push_back("--max_num_elems=" + std::to_string(sz.max_elems));
  }
  spec.args.push_back("--num_gpus=" + std::to_string(num_gpus));
  spec.args.push_back("--num_iterations=" + std::to_string(sz.iters));
  return spec;
}

RunSpec MakeGraphSpec(const std::string& config_rel_path, int num_threads, int num_gpus,
                      const std::string& devices, bool use_mpi, int np, int timeout_sec) {
  RunSpec spec;
  spec.binary = "hggcGraphUnitTest";
  spec.devices = devices;
  spec.use_mpi = use_mpi;
  spec.np = np;
  spec.timeout_sec = timeout_sec;
  if (use_mpi) {
    const char* ld = getenv("LD_LIBRARY_PATH");
    if (ld && ld[0] != '\0') spec.envs.emplace_back("LD_LIBRARY_PATH", ld);
    const char* dbg = getenv("NCCL_DEBUG");
    spec.envs.emplace_back("NCCL_DEBUG", (dbg && dbg[0] != '\0') ? dbg : "INFO");
    const char* sub = getenv("NCCL_DEBUG_SUBSYS");
    spec.envs.emplace_back("NCCL_DEBUG_SUBSYS", (sub && sub[0] != '\0') ? sub : "^ALLOC");
  }
  if (num_gpus > 0) spec.args.push_back("--num_gpus=" + std::to_string(num_gpus));
  spec.args.push_back("--num_threads=" + std::to_string(num_threads));
  spec.config_file = config_rel_path;
  return spec;
}

}  // namespace pccl_ut

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  int init_rc = pccl_ut::InitConfig(argc, argv);
  if (init_rc != 0) return init_rc > 0 ? 0 : 1;

  if (!::testing::GTEST_FLAG(list_tests)) {
    // Pure CPU coordinator (no HGGC/MPI init); adopts orphaned descendants for cleanup.
    if (prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0) {
      std::cerr << "Error: prctl(PR_SET_CHILD_SUBREAPER) failed: " << strerror(errno)
                << " (cannot guarantee orphaned worker cleanup)\n";
      return 1;
    }
  }

  pccl_ut::RegisterCheckinSuites();
  pccl_ut::RegisterDailySuites();
  pccl_ut::RegisterLaunchSuites();

  const int rc = RUN_ALL_TESTS();
  if (pccl_ut::g_device_wedged) return pccl_ut::kExitDeviceWedged;
  if (pccl_ut::g_stop_signal != 0) return 128 + pccl_ut::g_stop_signal;
  if (rc != 0 || ::testing::GTEST_FLAG(list_tests)) return rc;

  const ::testing::UnitTest* ut = ::testing::UnitTest::GetInstance();
  const int executed = ut->successful_test_count() + ut->failed_test_count();
  const int skipped = ut->skipped_test_count();
  if (executed == 0) {
    std::cerr << "Error: no unit tests were executed (matched=" << ut->test_to_run_count()
              << ", skipped=" << skipped << "); check --gtest_filter or build configuration\n";
    return 1;
  }
  if (skipped > 0 && !pccl_ut::Config().allow_skip) {
    std::cerr << "Error: " << skipped
              << " unit test(s) were skipped unexpectedly (rebuild with MPI=1 or pass --allow_skip)\n";
    return 1;
  }
  return 0;
}
