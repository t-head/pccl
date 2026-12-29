/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <exception>
#include <map>
#include <memory>
#include <mutex>

#include "alloc.h"
#include "checks.h"
#include "comm.h"
#include "diagnostics_checks.h"
#include "diagnostics_checks_common.h"
#include "utils.h"

namespace {

enum pcclPpuSnapStatus : uint32_t {
  PpuSnapSubmitted,
  PpuSnapUnavailable,
  PpuSnapBusy,
  PpuSnapDuplicate,
  PpuSnapChecked
};

// RAS reports prerequisites and submission status before the deferred capture runs.
struct pcclPpuSnapData {
  int64_t busId;
  int64_t pid;
  pcclPpuSnapStatus status;
  int32_t device;
  char host[64];
  char message[384];
  char runDirectory[768];
};

struct pcclPpuSnapTask {
  int64_t busId;
  int device;
  char runDirectory[PATH_MAX + 1];
};

struct pcclPpuSnapBatch {
  int next;
  int count;
  pcclPpuSnapTask tasks[MAX_GPUS_PER_NODE];
};

// The RAS thread queues and consumes one local dump batch at a time.
pcclPpuSnapBatch batch;

using CaptureDevice = int (*)(int, const char*, char*, size_t);
using SnapLibrary = std::unique_ptr<void, int (*)(void*)>;

CaptureDevice loadCapture(SnapLibrary& lib, char* error, size_t size) {
  lib.reset(dlopen("libppu_snap.so", RTLD_NOW | RTLD_LOCAL));
  auto capture = lib ? reinterpret_cast<CaptureDevice>(dlsym(lib.get(), "ppu_snap_try_capture_device")) : nullptr;
  if (!capture) {
    const char* reason = dlerror();
    const char* action = lib ? "Update libppu_snap.so to a version with ppu_snap_try_capture_device"
                             : "Install libppu_snap.so and check LD_LIBRARY_PATH for the application";
    snprintf(error, size, "Cannot start capture. %s (%s)", action, reason ? reason : "loader error");
  }
  return capture;
}

// These prerequisites are shared by all PPUs in this process.
struct pcclPpuSnapEnvironment {
  char error[256];
  char warnings[256];
};

void appendAccessWarning(char* text, size_t size, const char* path, const char* impact, const char* action) {
  const int error = errno;
  const size_t used = strlen(text);
  snprintf(text + used, size - used, "%s%s (%s). %s. %s.", used ? " " : "", path,
           error == ENOENT ? "missing" : strerror(error), impact, action);
}

void checkMemoryDevice(pcclPpuSnapEnvironment& env, const char* path, const char* impact, const char* onMissing) {
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0)
    appendAccessWarning(env.warnings, sizeof(env.warnings), path, impact,
                        errno == ENOENT ? onMissing : "Check read permissions");
  else
    close(fd);
}

void checkEnvironment(pcclPpuSnapEnvironment& env) {
  if (pcclParamStateMonitorDumpWhenExceptionDisable() != 0) {
    snprintf(env.error, sizeof(env.error), "Capture disabled. Set PCCL_STATE_MONITOR_DUMP_WHEN_EXCEPTION_DISABLE=0");
    return;
  }
  SnapLibrary lib(nullptr, dlclose);
  if (!loadCapture(lib, env.error, sizeof(env.error))) return;
  // The driver opens the debugfs root to lock and enumerate devices.
  if (faccessat(AT_FDCWD, "/sys/kernel/debug/alixpu/", R_OK | X_OK, AT_EACCESS) != 0) {
    const int error = errno;
    snprintf(env.error, sizeof(env.error),
             "Cannot start capture. Cannot access /sys/kernel/debug/alixpu (%s). %sCheck debugfs mount and permissions",
             strerror(error), error == EACCES || error == EPERM
                                  ? "By default, the application process needs root privileges for capture. "
                                  : "");
    return;
  }
  checkMemoryDevice(env, "/dev/fmem", "Host reads may fail", "Load fmem.ko on host and map /dev/fmem");
  checkMemoryDevice(env, "/dev/mem", "Device reads may fail", "Check device mapping");
}

bool findDevice(pcclPpuSnapData& record, const char* bdf) {
  char information[128];
  snprintf(information, sizeof(information), "/proc/driver/alixpu/ppus/%s/information", bdf);
  FILE* input = fopen(information, "r");
  if (input == nullptr) {
    snprintf(record.message, sizeof(record.message), "Cannot read %s (%s). Check driver procfs mounts and permissions",
             information, strerror(errno));
    return false;
  }
  char* line = nullptr;
  size_t lineCapacity = 0;
  int minor = -1;
  while (getline(&line, &lineCapacity, input) >= 0) {
    int parsed;
    char extra;
    if (sscanf(line, " Device Minor : %4d %c", &parsed, &extra) != 1) continue;
    minor = parsed;
    break;
  }
  free(line);
  fclose(input);
  if (minor < 1 || minor > 4096) {
    snprintf(record.message, sizeof(record.message), "Invalid Device Minor in %s. Check the installed PPU driver",
             information);
    return false;
  }

  // Convert the one-based Device Minor to the zero-based debugfs PPU index.
  record.device = minor - 1;
  return true;
}

void checkDeviceEnvironment(pcclPpuSnapData& record, const char* bdf) {
  // Check permissions without reading hardware data or taking the driver's capture lock.
  char path[128];
  snprintf(path, sizeof(path), "/sys/kernel/debug/alixpu/PPU%d/", record.device);
  if (faccessat(AT_FDCWD, path, R_OK | X_OK, AT_EACCESS) != 0) {
    appendAccessWarning(record.message, sizeof(record.message), path, "Device data may be incomplete", "Check debugfs");
  }
  snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/resource", bdf);
  if (faccessat(AT_FDCWD, path, R_OK, AT_EACCESS) != 0) {
    appendAccessWarning(record.message, sizeof(record.message), path, "BAR lookup may fail", "Check sysfs access");
  }
}

bool monitorCaptureTriggered(const rasDiagnosticsContext* ctx, int64_t busId, bool mark) {
  if (!ctx->hasCommFilter || ctx->diagSeq == 0) return false;

  // Different ranks can trigger separate diagnostics for the same timeout.
  std::lock_guard<std::recursive_mutex> lock(ncclCommsMutex);
  for (int i = 0; i < nNcclComms; i++) {
    auto& rasComm = ncclComms[i];
    auto* comm = rasComm.comm;
    if (comm == nullptr || !__atomic_load_n(&comm->peerInfoValid, __ATOMIC_ACQUIRE)) continue;
    if (comm->busId != busId || !rasDiagnosticsCommMatchesContext(ctx, comm)) continue;
    if (rasComm.lastPpuSnapIndex >= ctx->diagSeq) return true;
    if (mark) rasComm.lastPpuSnapIndex = ctx->diagSeq;
    break;
  }
  return false;
}

void recordSubmission(const rasDiagnosticsContext* ctx, pcclPpuSnapData& record, const pcclPpuSnapTask& task) {
  monitorCaptureTriggered(ctx, record.busId, /*mark*/true);
  record.status = PpuSnapSubmitted;
  record.device = task.device;
  const size_t len = strlen(task.runDirectory);
  if (len < sizeof(record.runDirectory)) {
    memcpy(record.runDirectory, task.runDirectory, len + 1);
  } else {
    snprintf(record.message, sizeof(record.message), "Directory path exceeds report limit. Shorten PCCL_DEBUG_DUMP_DIR");
  }
}

void submitCapture(const rasDiagnosticsContext* ctx, pcclPpuSnapData& record, char* root, bool busy) {
  if (monitorCaptureTriggered(ctx, record.busId, /*mark*/false)) {
    record.status = PpuSnapDuplicate;
    return;
  }
  if (busy) {
    if (!ctx->hasCommFilter || ctx->diagSeq == 0) {
      record.status = PpuSnapBusy;
      return;
    }
    // Monitor requests can share a pending capture or append another device.
    for (int i = batch.next; i < batch.count; i++) {
      if (batch.tasks[i].busId == record.busId) {
        recordSubmission(ctx, record, batch.tasks[i]);
        return;
      }
    }
  }
  if (batch.count == MAX_GPUS_PER_NODE) {
    record.status = PpuSnapBusy;
    return;
  }
  if (root[0] == '\0') {
    char rootPath[PATH_MAX + 1] = {};
    int rootLength = 0;
    if (createOrFillDumpDir(rootPath, PATH_MAX, "ppu_snap", &rootLength) != ncclSuccess ||
        rootLength <= 0 || rootLength >= PATH_MAX) {
      snprintf(record.message, sizeof(record.message),
               "Cannot create snapshot directory. Check PCCL_DEBUG_DUMP_DIR, write access and dump quota");
      return;
    }
    if (realpath(rootPath, root) == nullptr) {
      root[0] = '\0';
      snprintf(record.message, sizeof(record.message), "Cannot resolve dump directory (%s). Check PCCL_DEBUG_DUMP_DIR",
               strerror(errno));
      return;
    }
  }
  // The driver requires a new absolute directory in an existing parent.
  auto& task = batch.tasks[batch.count];
  const int len = snprintf(task.runDirectory, sizeof(task.runDirectory), "%s/capture-XXXXXX", root);
  if (len < 0 || static_cast<size_t>(len) + sizeof("/capture/snapshot.tgz") > PATH_MAX) {
    snprintf(record.message, sizeof(record.message), "Snapshot path too long. Shorten PCCL_DEBUG_DUMP_DIR");
    return;
  }
  if (mkdtemp(task.runDirectory) == nullptr) {
    snprintf(record.message, sizeof(record.message),
             "Cannot create snapshot directory (%s). Check write access and free space under PCCL_DEBUG_DUMP_DIR",
             strerror(errno));
    return;
  }

  task.busId = record.busId;
  task.device = record.device;
  batch.count++;
  recordSubmission(ctx, record, task);
}

void prepareSnapshot(const rasDiagnosticsContext* ctx, pcclPpuSnapData& record, const pcclPpuSnapEnvironment& env,
                     char* root, bool busy) {
  if (env.error[0]) {
    snprintf(record.message, sizeof(record.message), "%s", env.error);
    return;
  }
  char bdf[32];
  if (record.busId < 0 || int64ToBusId(record.busId, bdf) != ncclSuccess) {
    snprintf(record.message, sizeof(record.message), "Cannot identify the PPU. Check the device PCI bus ID");
    return;
  }
  if (!findDevice(record, bdf)) return;

  snprintf(record.message, sizeof(record.message), "%s", env.warnings);
  checkDeviceEnvironment(record, bdf);

  if (ctx->triggerLocalDump) submitCapture(ctx, record, root, busy);
  else record.status = PpuSnapChecked;
}

// The driver may fail before creating its own capture.log.
void recordCaptureError(const pcclPpuSnapTask& task, const char* error) {
  WARN_IMPL(false, "PPU%d snapshot failed under %s: %s", task.device, task.runDirectory, error);
  char path[PATH_MAX + sizeof("/error.txt")];
  snprintf(path, sizeof(path), "%s/error.txt", task.runDirectory);
  FILE* file = fopen(path, "w");
  if (file) {
    fprintf(file, "PPU%d: %s\n", task.device, error);
    fclose(file);
  }
}

bool captureDevice(const pcclPpuSnapTask& task) {
  char error[384] = {};
  SnapLibrary lib(nullptr, dlclose);
  auto capture = loadCapture(lib, error, sizeof(error));
  if (!capture) {
    recordCaptureError(task, error);
    return true;
  }

  char directory[PATH_MAX + sizeof("/capture")];
  snprintf(directory, sizeof(directory), "%s/capture", task.runDirectory);
  const int status = capture(task.device, directory, error, sizeof(error));
  if (status == EBUSY) return false;
  if (status == 0) {
    INFO(NCCL_RAS, "PPU%d snapshot saved to %s/snapshot.tgz", task.device, directory);
  } else {
    error[sizeof(error) - 1] = '\0';
    if (!error[0]) snprintf(error, sizeof(error), "ppu_snap_try_capture_device: %s", strerror(status));
    recordCaptureError(task, error);
  }
  return true;
}

ncclResult_t fillDeviceIdentity(const rasDiagnosticsCommSnapshot* comm, void* checkData) {
  auto* record = static_cast<pcclPpuSnapData*>(checkData);
  record->busId = comm->busId;
  record->pid = getpid();
  record->device = -1;
  record->status = PpuSnapUnavailable;
  (void)getHostName(record->host, sizeof(record->host), '\0');
  return ncclSuccess;
}

} // namespace

void rasPpuSnapProgress(int64_t now, int64_t* nextWakeup) {
  if (batch.count == 0 || rasCollectivesHead != nullptr) return;

  // Let peer and client responses drain before blocking the RAS thread.
  for (auto* conn = rasConnsHead; conn; conn = conn->next) {
    if (!ncclIntruQueueEmpty(&conn->sendQ)) return;
  }
  for (auto* client = rasClientsHead; client; client = client->next) {
    if (!ncclIntruQueueEmpty(&client->sendQ)) return;
  }

  const auto& task = batch.tasks[batch.next];
  const int64_t start = clockNano();
  if (!captureDevice(task)) return;
  const int64_t elapsed = clockNano() - start;
  if (elapsed > RAS_KEEPALIVE_TIMEOUT_WARN) {
    WARN_IMPL(false, "PPU%d snapshot took %.1f seconds and may cause RAS timeouts. "
                     "Consider increasing PCCL_RAS_TIMEOUT_FACTOR (currently %ld).",
              task.device, static_cast<double>(elapsed) / CLOCK_UNITS_PER_SEC, ncclParamRasTimeoutFactor());
  }

  // Return to poll between devices, even if the capture failed.
  if (++batch.next == batch.count) {
    batch.next = batch.count = 0;
  } else {
    *nextWakeup = now;
  }
}

void rasPpuSnapCancelPending() {
  for (int i = batch.next; i < batch.count; i++)
    recordCaptureError(batch.tasks[i], "RAS terminated before capture");
  batch.next = batch.count = 0;
}

ncclResult_t rasDiagnosticsPpuSnapCollectLocal(const rasDiagnosticsContext* ctx, rasDiagnosticsLocalData* data) {
  if (data == nullptr || ctx == nullptr) return ncclInvalidArgument;
  *data = {};

  // Check each local device once even when several communicators share it.
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(pcclPpuSnapData), fillDeviceIdentity, data));
  if (data->nRecords == 0) return ncclSuccess;
  pcclPpuSnapEnvironment env = {};
  checkEnvironment(env);
  const bool busy = batch.count != 0;
  char root[PATH_MAX + 1] = {};
  std::map<int64_t, pcclPpuSnapData*> snapshotsByBusId;
  for (int i = 0; i < data->nRecords; i++) {
    char* row = data->records + static_cast<size_t>(i) * data->recordStride;
    auto* record = reinterpret_cast<pcclPpuSnapData*>(row + sizeof(rasDiagnosticsRankHeader));
    try {
      auto& snapshot = snapshotsByBusId[record->busId];
      if (snapshot == nullptr) {
        snapshot = record;
        prepareSnapshot(ctx, *record, env, root, busy);
      } else {
        *record = *snapshot;
      }
    } catch (const std::exception& error) {
      // Keep other devices and checks available if preparation fails.
      record->status = PpuSnapUnavailable;
      snprintf(record->message, sizeof(record->message), "%s", error.what());
    }
  }
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsPpuSnapSummarize(const rasDiagnosticsContext* ctx, const rasDiagnosticsReporter* reporter,
                                            const char* data, int nData) {
  if (ctx == nullptr || reporter == nullptr || reporter->emit == nullptr) return ncclInvalidArgument;
  if (!ctx->triggerLocalDump && ctx->summaryOnly) return ncclSuccess;
  const size_t stride = rasDiagnosticsLocalRecordStride(sizeof(pcclPpuSnapData));
  if (nData < 0 || static_cast<size_t>(nData) % stride != 0 || (nData != 0 && data == nullptr)) {
    return ncclInternalError;
  }
  if (nData == 0) {
    NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "PPU snapshot: no %s records received",
                                    ctx->triggerLocalDump ? "submission" : "environment check"));
  }

  ncclResult_t ret = ncclSuccess;
  const int nRecords = nData / stride;
  char* records = nullptr;
  bool* covered = nullptr;
  bool allPassed = nData > 0 && ctx->nLegTimeouts == 0;
  const char* statuses[] = {"submitted", "unavailable", "busy", "duplicate request skipped", "limited access"};
  if (nRecords > 0) {
    NCCLCHECK(ncclCalloc(&records, nData));
    memcpy(records, data, nData);
    qsort(records, nRecords, stride, rasDiagnosticsRankHeaderCompare);
  }
  if (!ctx->triggerLocalDump && nRecords > 1) NCCLCHECKGOTO(ncclCalloc(&covered, nRecords), ret, exit);

  for (int i = 0; i < nRecords; i++) {
    if (covered && covered[i]) continue;
    const char* record = records + i * stride;
    const auto* rank = rasDiagnosticsRankHeaderFromRecord(record);
    pcclPpuSnapData result;
    memcpy(&result, record + sizeof(*rank), sizeof(result));
    if (result.status > PpuSnapChecked) {
      ret = ncclInternalError;
      goto exit;
    }
    result.host[sizeof(result.host) - 1] = '\0';
    result.message[sizeof(result.message) - 1] = '\0';
    result.runDirectory[sizeof(result.runDirectory) - 1] = '\0';
    if (result.status == PpuSnapChecked && !result.message[0]) continue;
    allPassed = false;
    // Group identical environment warnings within the same communicator.
    if (covered && result.message[0]) {
      int ranks[RAS_DIAG_RANK_SET_MAX] = {rank->commRank};
      int stored = 1, count = 1;
      for (int j = i + 1; j < nRecords; j++) {
        if (covered[j]) continue;
        const char* next = records + j * stride;
        const auto* otherRank = rasDiagnosticsRankHeaderFromRecord(next);
        if (rasDiagnosticsCommIdCompare(&rank->commId, &otherRank->commId) != 0) break;
        const auto* other = reinterpret_cast<const pcclPpuSnapData*>(next + sizeof(*otherRank));
        if (other->status != result.status) continue;
        if (strncmp(other->message, result.message, sizeof(result.message) - 1) != 0) continue;
        covered[j] = true;
        if (stored < RAS_DIAG_RANK_SET_MAX) ranks[stored++] = otherRank->commRank;
        ++count;
      }
      if (count > 1) {
        char rankSet[128];
        rasDiagnosticsFormatRankSet(rankSet, sizeof(rankSet), ranks, stored, count);
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, "[WARN] ", "PPU snapshot comm 0x%lx rank(s) %s: %s - %s",
                                          static_cast<unsigned long>(rank->commId.commHash), rankSet,
                                          statuses[result.status], result.message), ret, exit);
        continue;
      }
    }
    char bdf[32] = "unknown";
    if (result.busId >= 0) NCCLCHECKGOTO(int64ToBusId(result.busId, bdf), ret, exit);
    char device[24] = " PPU?";
    if (result.status == PpuSnapDuplicate) device[0] = '\0';
    else if (result.device >= 0) snprintf(device, sizeof(device), " PPU%d", result.device);
    NCCLCHECKGOTO(rasDiagnosticsReport(reporter, result.message[0] ? "[WARN] " : RAS_DIAG_TAG_INFO,
                                      "PPU snapshot comm 0x%lx rank %d host %s pid %ld BDF %s%s: %s%s%s",
                                      static_cast<unsigned long>(rank->commId.commHash), rank->commRank, result.host,
                                      static_cast<long>(result.pid), bdf, device, statuses[result.status],
                                      result.message[0] ? " - " : "", result.message), ret, exit);
    if (result.runDirectory[0] != '\0') {
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "PPU snapshot directory on %s: %s",
                                        result.host, result.runDirectory), ret, exit);
    }
  }
  if (!ctx->triggerLocalDump && allPassed) {
    NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_OK,
                                      "PPU snapshot environment checks passed for all reported devices"), ret, exit);
  }
  if (ctx->nLegTimeouts > 0) {
    NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                      "PPU snapshot %s incomplete: %d response leg(s) timed out",
                                      ctx->triggerLocalDump ? "submissions" : "environment checks", ctx->nLegTimeouts),
                  ret, exit);
  }
exit:
  free(records);
  free(covered);
  return ret;
}
