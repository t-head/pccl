// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <thread>
#include <vector>
#include "hggc_runtime.h"
#include "pccl.h"
#include "logger.h"

namespace {
constexpr int ranks = 2;
enum Task { largeReduce, broadcastRoot1, sumReduce, broadcastRoot0, smallReduce, taskCount };
// Int8 keeps these tasks on the ordinary collective path. The smaller
// PreMulSum moves ahead of the larger one. The two Broadcasts also swap order.
constexpr int counts[taskCount] = {128 * 1024, 32 * 1024, 16 * 1024, 8 * 1024, 64 * 1024};

struct Rank {
  pcclComm_t comm;
  hggcStream_t stream;
  hggcGraph_t graph;
  hggcGraphExec_t exec;
  pcclRedOp_t ops[taskCount];
  int8_t* send[taskCount];
  int8_t* recv[taskCount];
};

int8_t input(int rank, int task, int index, int epoch) {
  return 1 + task + 2 * rank + index % 3 + epoch;
}

int8_t scale(int rank, int task) {
  if (task == largeReduce) return 1 + rank;
  if (task == smallReduce) return 2 - rank;
  return 1;
}

void enqueue(Rank& d, int first) {
  for (int t = first; t < taskCount; ++t) {
    if (t == broadcastRoot1 || t == broadcastRoot0) {
      int root = t == broadcastRoot1 ? 1 : 0;
      PCCLCHECK(pcclBroadcast(d.send[t], d.recv[t], counts[t], pcclInt8, root, d.comm, d.stream));
    } else {
      PCCLCHECK(pcclAllReduce(d.send[t], d.recv[t], counts[t], pcclInt8, d.ops[t], d.comm, d.stream));
    }
  }
}

void submit(Rank (&devices)[ranks], int first, pcclSimInfo_t* sim) {
  PCCLCHECK(pcclGroupStart());
  for (int r = 0; r < ranks; ++r) {
    HGGCCHECK(hggcSetDevice(r));
    enqueue(devices[r], first);
  }
  if (sim) {
    PCCLCHECK(pcclGroupSimulateEnd(sim));
  } else {
    PCCLCHECK(pcclGroupEnd());
  }
}

void capture(int r, Rank* d) {
  HGGCCHECK(hggcSetDevice(r));
  HGGCCHECK(hggcStreamBeginCapture(d->stream, hggcStreamCaptureModeThreadLocal));
  PCCLCHECK(pcclGroupStart());
  enqueue(*d, largeReduce);
  PCCLCHECK(pcclGroupEnd());
  HGGCCHECK(hggcStreamEndCapture(d->stream, &d->graph));
  HGGCCHECK(hggcGraphInstantiate(&d->exec, d->graph, nullptr, nullptr, 0));
}
}  // namespace

int main() {
  Rank devices[ranks] = {};
  pcclComm_t comms[ranks];
  PCCLCHECK(pcclCommInitAll(comms, ranks, nullptr));
  for (int r = 0; r < ranks; ++r) {
    HGGCCHECK(hggcSetDevice(r));
    Rank& d = devices[r];
    d.comm = comms[r];
    HGGCCHECK(hggcStreamCreate(&d.stream));
    for (int t = 0; t < taskCount; ++t) {
      d.ops[t] = pcclSum;
      if (t == largeReduce || t == smallReduce) {
        int8_t scalar = scale(r, t);
        PCCLCHECK(pcclRedOpCreatePreMulSum(&d.ops[t], &scalar, pcclInt8, pcclScalarHostImmediate, d.comm));
      }
      HGGCCHECK(hggcMalloc(&d.send[t], counts[t] * sizeof(int8_t)));
      HGGCCHECK(hggcMalloc(&d.recv[t], counts[t] * sizeof(int8_t)));
    }
  }

  // Warm the eager path, then replay the same captured graph twice. Changing
  // every input and clearing every output makes stale replay results detectable.
  for (int epoch = 0; epoch < 3; ++epoch) {
    for (int r = 0; r < ranks; ++r) {
      HGGCCHECK(hggcSetDevice(r));
      for (int t = 0; t < taskCount; ++t) {
        std::vector<int8_t> values(counts[t]);
        for (int i = 0; i < counts[t]; ++i) values[i] = input(r, t, i, epoch);
        size_t bytes = values.size() * sizeof(int8_t);
        HGGCCHECK(hggcMemcpy(devices[r].send[t], values.data(), bytes, hggcMemcpyHostToDevice));
        HGGCCHECK(hggcMemset(devices[r].recv[t], -1, bytes));
      }
    }

    if (epoch == 0) {
      submit(devices, largeReduce, nullptr);
    } else {
      if (epoch == 1) {
        std::thread workers[ranks];
        for (int r = 0; r < ranks; ++r) workers[r] = std::thread(capture, r, &devices[r]);
        for (auto& worker : workers) worker.join();
      }
      for (int r = 0; r < ranks; ++r) {
        HGGCCHECK(hggcSetDevice(r));
        HGGCCHECK(hggcGraphLaunch(devices[r].exec, devices[r].stream));
      }
    }

    for (int r = 0; r < ranks; ++r) {
      HGGCCHECK(hggcSetDevice(r));
      HGGCCHECK(hggcStreamSynchronize(devices[r].stream));
      for (int t = 0; t < taskCount; ++t) {
        std::vector<int8_t> values(counts[t]);
        HGGCCHECK(hggcMemcpy(values.data(), devices[r].recv[t], values.size() * sizeof(int8_t), hggcMemcpyDeviceToHost));
        for (int i = 0; i < counts[t]; ++i) {
          int expected = t == broadcastRoot1 || t == broadcastRoot0
              ? input(t == broadcastRoot1 ? 1 : 0, t, i, epoch)
              : scale(0, t) * input(0, t, i, epoch) + scale(1, t) * input(1, t, i, epoch);
          if (values[i] != expected) {
            ERROR("epoch %d rank %d task %d element %d: got %d, expected %d", epoch, r, t, i, values[i], expected);
            return testInternalError;
          }
        }
      }
    }
  }

  pcclSimInfo_t group = PCCL_SIM_INFO_INITIALIZER;
  pcclSimInfo_t last = PCCL_SIM_INFO_INITIALIZER;
  submit(devices, largeReduce, &group);
  submit(devices, smallReduce, &last);
  if (!(last.estimatedTime > 0.f) || group.estimatedTime != last.estimatedTime) {
    ERROR("group estimate %g us, last submitted AllReduce estimate %g us", group.estimatedTime, last.estimatedTime);
    return testInternalError;
  }

  for (int r = 0; r < ranks; ++r) {
    HGGCCHECK(hggcSetDevice(r));
    Rank& d = devices[r];
    HGGCCHECK(hggcGraphExecDestroy(d.exec));
    HGGCCHECK(hggcGraphDestroy(d.graph));
    for (int t = 0; t < taskCount; ++t) {
      if (t == largeReduce || t == smallReduce) PCCLCHECK(pcclRedOpDestroy(d.ops[t], d.comm));
      HGGCCHECK(hggcFree(d.send[t]));
      HGGCCHECK(hggcFree(d.recv[t]));
    }
    HGGCCHECK(hggcStreamDestroy(d.stream));
    PCCLCHECK(pcclCommDestroy(d.comm));
  }
  printf("Mixed group passed on %d ranks: eager and two graph replays. Group and last AllReduce estimates: %g us\n",
         ranks, group.estimatedTime);
  return testSuccess;
}
