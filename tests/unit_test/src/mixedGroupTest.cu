// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdlib>
#include <vector>
#include "hggc_runtime.h"
#include "pccl.h"
#include "logger.h"

namespace {
constexpr int ranks = 2;
enum Task { largeReduce, broadcast, smallReduce, taskCount };
// Int8 Sum keeps both AllReduces on the ordinary collective path on all devices.
constexpr int counts[] = {128 * 1024, 32 * 1024, 64 * 1024};
constexpr int root = 1;

struct Rank {
  pcclComm_t comm;
  hggcStream_t stream;
  int8_t* send[taskCount];
  int8_t* recv[taskCount];
};

int8_t input(int rank, int task, int index) {
  return 10 * (task + 1) + 3 * rank + index % 7;
}

// The large AllReduce puts the AllReduce bin first. The smaller AllReduce
// moves to its head, leaving Broadcast at the tail of the execution queue.
void submit(Rank (&devices)[ranks], int first, int end, pcclSimInfo_t* sim) {
  PCCLCHECK(pcclGroupStart());
  for (int r = 0; r < ranks; ++r) {
    HGGCCHECK(hggcSetDevice(r));
    Rank& d = devices[r];
    for (int t = first; t < end; ++t) {
      if (t == broadcast) {
        PCCLCHECK(pcclBroadcast(d.send[t], d.recv[t], counts[t], pcclInt8, root, d.comm, d.stream));
      } else {
        PCCLCHECK(pcclAllReduce(d.send[t], d.recv[t], counts[t], pcclInt8, pcclSum, d.comm, d.stream));
      }
    }
  }
  if (sim) {
    PCCLCHECK(pcclGroupSimulateEnd(sim));
  } else {
    PCCLCHECK(pcclGroupEnd());
  }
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
      std::vector<int8_t> values(counts[t]);
      for (int i = 0; i < counts[t]; ++i) values[i] = input(r, t, i);
      size_t bytes = values.size() * sizeof(int8_t);
      HGGCCHECK(hggcMalloc(&d.send[t], bytes));
      HGGCCHECK(hggcMalloc(&d.recv[t], bytes));
      HGGCCHECK(hggcMemcpy(d.send[t], values.data(), bytes, hggcMemcpyHostToDevice));
      HGGCCHECK(hggcMemset(d.recv[t], 0, bytes));
    }
  }

  submit(devices, largeReduce, taskCount, nullptr);
  for (int r = 0; r < ranks; ++r) {
    HGGCCHECK(hggcSetDevice(r));
    HGGCCHECK(hggcStreamSynchronize(devices[r].stream));
    for (int t = 0; t < taskCount; ++t) {
      std::vector<int8_t> values(counts[t]);
      HGGCCHECK(hggcMemcpy(values.data(), devices[r].recv[t], values.size() * sizeof(int8_t), hggcMemcpyDeviceToHost));
      for (int i = 0; i < counts[t]; ++i) {
        int expected = t == broadcast ? input(root, t, i) : input(0, t, i) + input(1, t, i);
        if (values[i] != expected) {
          ERROR("rank %d task %d element %d: got %d, expected %d", r, t, i, values[i], expected);
          return testInternalError;
        }
      }
    }
  }

  pcclSimInfo_t group = PCCL_SIM_INFO_INITIALIZER;
  pcclSimInfo_t last = PCCL_SIM_INFO_INITIALIZER;
  submit(devices, largeReduce, taskCount, &group);
  submit(devices, smallReduce, taskCount, &last);
  if (!(last.estimatedTime > 0.f) || group.estimatedTime != last.estimatedTime) {
    ERROR("group estimate %g us, last submitted AllReduce estimate %g us", group.estimatedTime, last.estimatedTime);
    return testInternalError;
  }

  for (int r = 0; r < ranks; ++r) {
    HGGCCHECK(hggcSetDevice(r));
    Rank& d = devices[r];
    for (int t = 0; t < taskCount; ++t) {
      HGGCCHECK(hggcFree(d.send[t]));
      HGGCCHECK(hggcFree(d.recv[t]));
    }
    HGGCCHECK(hggcStreamDestroy(d.stream));
    PCCLCHECK(pcclCommDestroy(d.comm));
  }
  printf("Mixed group passed on %d ranks. Group and last AllReduce estimates: %g us\n", ranks, group.estimatedTime);
  return testSuccess;
}
