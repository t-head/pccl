// SPDX-License-Identifier: BSD-3-Clause
// Two independent PCCL communicators on the same two devices.
// Each GTest case runs in a fresh process. Pass 0 for independent streams or 1 for serial order.
#include <hggc_runtime.h>
#include <pccl.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#define HG(call) do { hggcError_t e = (call); if (e != hggcSuccess) { \
  fprintf(stderr, "%d %s: %s\n", __LINE__, #call, hggcGetErrorString(e)); exit(2); } } while (0)
#define PC(call) do { pcclResult_t e = (call); if (e != pcclSuccess) { \
  fprintf(stderr, "%d %s: %s\n", __LINE__, #call, pcclGetErrorString(e)); exit(3); } } while (0)

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr int ranks = 2, count = 4096;

struct Gate {
  std::atomic<bool> open{false}, expired{false};
};
static void hold(void* arg) {
  auto* gate = static_cast<Gate*>(arg);
  const auto limit = Clock::now() + 5s;
  while (!gate->open.load()) {
    if (Clock::now() >= limit) { gate->expired.store(true); break; }
    std::this_thread::sleep_for(100us);
  }
}

struct Team {
  pcclComm_t comm[ranks];
  hggcStream_t stream[ranks];
  int *send[ranks], *recv[ranks];
  int initial;
  bool exchange = false;
  hggcGraph_t graph[ranks] = {};
  hggcGraphExec_t exec[ranks] = {};

  void init(int base) {
    initial = base;
    int devices[] = {0, 1};
    PC(pcclCommInitAll(comm, ranks, devices));
    for (int i = 0; i < ranks; ++i) {
      HG(hggcSetDevice(i));
      HG(hggcStreamCreateWithFlags(&stream[i], hggcStreamNonBlocking));
      HG(hggcMalloc((void**)&send[i], count * sizeof(int)));
      HG(hggcMalloc((void**)&recv[i], count * sizeof(int)));
      int values[count];
      for (int j = 0; j < count; ++j) values[j] = base + i + j;
      HG(hggcMemcpy(send[i], values, sizeof(values), hggcMemcpyHostToDevice));
    }
  }
  void clear() {
    for (int i = 0; i < ranks; ++i) {
      HG(hggcSetDevice(i));
      HG(hggcMemsetAsync(recv[i], 0, count * sizeof(int), stream[i]));
      HG(hggcStreamSynchronize(stream[i]));
    }
  }
  void enqueue() {
    PC(pcclGroupStart());
    for (int i = 0; i < ranks; ++i) {
      HG(hggcSetDevice(i));
      if (exchange) {
        PC(pcclSend(send[i], count, pcclInt32, 1 - i, comm[i], stream[i]));
        PC(pcclRecv(recv[i], count, pcclInt32, 1 - i, comm[i], stream[i]));
      } else {
        PC(pcclAllReduce(send[i], recv[i], count, pcclInt32, pcclSum, comm[i], stream[i]));
      }
    }
    PC(pcclGroupEnd());
  }
  void capture() {
    for (int i = 0; i < ranks; ++i) {
      HG(hggcSetDevice(i));
      HG(hggcStreamBeginCapture(stream[i], hggcStreamCaptureModeThreadLocal));
    }
    enqueue();
    for (int i = 0; i < ranks; ++i) {
      HG(hggcSetDevice(i));
      HG(hggcStreamEndCapture(stream[i], &graph[i]));
    }
    // End all thread-local captures before instantiating on either device.
    for (int i = 0; i < ranks; ++i) {
      HG(hggcSetDevice(i));
      HG(hggcGraphInstantiateWithFlags(&exec[i], graph[i], 0));
    }
  }
  void replay() {
    for (int i = 0; i < ranks; ++i) {
      HG(hggcSetDevice(i));
      HG(hggcGraphLaunch(exec[i], stream[i]));
    }
  }
  void dropGraph() {
    for (int i = 0; i < ranks; ++i) {
      HG(hggcSetDevice(i));
      HG(hggcGraphExecDestroy(exec[i]));
      HG(hggcGraphDestroy(graph[i]));
    }
  }
  void check() {
    for (int i = 0; i < ranks; ++i) {
      HG(hggcSetDevice(i));
      HG(hggcStreamSynchronize(stream[i]));
      int values[count];
      HG(hggcMemcpy(values, recv[i], sizeof(values), hggcMemcpyDeviceToHost));
      for (int j = 0; j < count; ++j) {
        int expected = exchange ? initial + (1 - i) + j : 2 * (initial + j) + 1;
        if (values[j] != expected) {
          fprintf(stderr, "data error device=%d index=%d value=%d\n", i, j, values[j]);
          exit(4);
        }
      }
    }
  }
  void destroy() {
    for (int i = 0; i < ranks; ++i) {
      HG(hggcSetDevice(i));
      PC(pcclCommDestroy(comm[i]));
      HG(hggcStreamDestroy(stream[i]));
      HG(hggcFree(send[i]));
      HG(hggcFree(recv[i]));
    }
  }
};

static bool ready(hggcStream_t s) {
  hggcError_t status = hggcStreamQuery(s);
  if (status == hggcErrorNotReady) return false;
  HG(status);
  return true;
}

static bool probe(Team& first, Team& second, bool grouped, bool ordered, int graphs = 0) {
  first.clear();
  second.clear();
  Gate gate;
  HG(hggcSetDevice(0));
  HG(hggcLaunchHostFunc(first.stream[0], hold, &gate));
  if (grouped) PC(pcclGroupStart());
  if (graphs & 1) first.replay(); else first.enqueue();
  if (graphs & 2) second.replay(); else second.enqueue();
  if (grouped) PC(pcclGroupEnd());
  HG(hggcSetDevice(0));
  const auto limit = Clock::now() + 250ms;
  while (!ready(second.stream[0]) && Clock::now() < limit) std::this_thread::sleep_for(200us);
  const bool passed = ready(second.stream[0]);
  const bool blocked = !ready(first.stream[0]);
  gate.open.store(true);
  first.check();
  second.check();
  const bool valid = blocked && !gate.expired.load();
  printf("group=%d graphs=%d first=%d gate_valid=%d second_early=%d data=OK expected_order=%d\n",
         grouped, graphs, first.initial, valid, passed, ordered);
  return valid && passed != ordered;
}

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3 || (strcmp(argv[1], "0") && strcmp(argv[1], "1"))) return 1;
  if (argc == 3 && strcmp(argv[2], "graph") && strcmp(argv[2], "mixed")) return 1;
  setbuf(stdout, nullptr);
  const bool ordered = atoi(argv[1]) != 0;
  Team a, b;
  b.exchange = argc == 3 && !strcmp(argv[2], "mixed");
  printf("team_A=AllReduce team_B=%s count=%d ranks=%d\n",
         b.exchange ? "SendRecv" : "AllReduce", count, ranks);
  a.init(10);
  b.init(20);
  a.enqueue(); a.check();
  b.enqueue(); b.check();
  bool ok = probe(a, b, false, ordered);
  ok &= probe(b, a, false, ordered);
  ok &= probe(a, b, true, ordered);
  ok &= probe(b, a, true, ordered);
  if (argc == 3 && !strcmp(argv[2], "graph")) {
    a.capture(); b.capture();
    ok &= probe(a, b, false, ordered, 3);
    ok &= probe(b, a, false, ordered, 3);
    ok &= probe(a, b, false, ordered, 1);
    ok &= probe(b, a, false, ordered, 2);
    a.dropGraph(); b.dropGraph();
  }
  if (ordered) {
    a.clear(); b.clear();
    for (int i = 0; i < 32; ++i) {
      Team& first = i % 2 ? a : b;
      Team& second = i % 2 ? b : a;
      first.enqueue(); second.enqueue();
    }
    a.check(); b.check();
    printf("alternating_pairs=32 final_data=OK\n");
  }
  a.destroy();
  b.clear(); b.enqueue(); b.check();
  b.destroy();
  printf("surviving_comm=OK %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 5;
}
