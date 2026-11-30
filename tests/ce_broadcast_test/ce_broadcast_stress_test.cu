//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#include <hggc_runtime.h>
#include <mpi.h>
#include <pccl.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

static int rank;
static constexpr size_t bufferBytes = 1024 * 1024 + 3;
static constexpr int computeThreads = 512;
static constexpr int graphCases = 8;
static constexpr int graphReplays = 3;

static void fail(const char* what, int status = 1) {
  fprintf(stderr, "rank %d: %s (status %d)\n", rank, what, status);
  MPI_Abort(MPI_COMM_WORLD, status);
  std::abort();
}

#define CHECK(call) do { int status = (call); if (status != 0) fail(#call, status); } while (0)

struct BroadcastCase {
  int root;
  bool inPlace;
  size_t count;
};

struct TestGraph {
  hggcGraph_t graph;
  hggcGraphExec_t exec;
};

static BroadcastCase makeCase(int index) {
  return {index % 2, index % 4 >= 2, index % 8 < 4 ? bufferBytes : 31};
}

// One mapped word per block lets the host prove the entire grid is resident.
__global__ void holdCompute(volatile int* control, unsigned* output, unsigned long long maxCycles) {
  __shared__ int done;
  unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned value = index + 1;
  unsigned long long start = clock64();
  if (threadIdx.x == 0) {
    control[1 + blockIdx.x] = 1;
    __threadfence_system();
  }
  for (;;) {
    if (threadIdx.x == 0) done = control[0] ? 2 : (clock64() - start >= maxCycles ? 3 : 0);
    __syncthreads();
    if (done) break;
    for (int i = 0; i < 64; ++i) {
      value ^= value >> 13;
      value = value * 1664525U + 1013904223U;
    }
    __syncthreads();
  }
  output[index] = value;
  if (threadIdx.x == 0) {
    control[1 + blockIdx.x] = done;
    __threadfence_system();
  }
}

struct CeBroadcastTest {
  pcclComm_t comm;
  pcclWindow_t window;
  hggcStream_t work;
  hggcStream_t collective;
  unsigned char *send, *recv, *expected, *result;
  int *hostControl, *devControl;
  volatile int* control;
  unsigned* output;
  int blocks;
  unsigned long long maxCycles;

  explicit CeBroadcastTest(int ranks) {
    CHECK(hggcSetDevice(rank));
    CHECK(hggcStreamCreateWithFlags(&work, hggcStreamNonBlocking));
    CHECK(hggcStreamCreateWithFlags(&collective, hggcStreamNonBlocking));

    pcclUniqueId id;
    if (rank == 0) CHECK(pcclGetUniqueId(&id));
    CHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    pcclConfig_t config = PCCL_CONFIG_INITIALIZER;
    config.CTAPolicy = PCCL_CTA_POLICY_ZERO;
    CHECK(pcclCommInitRankConfig(&comm, ranks, id, rank, &config));

    CHECK(pcclMemAlloc((void**)&send, bufferBytes));
    CHECK(pcclMemAlloc((void**)&recv, bufferBytes));
    CHECK(pcclCommWindowRegister(comm, recv, bufferBytes, &window, PCCL_WIN_COLL_SYMMETRIC));
    CHECK(hggcMallocHost(&expected, bufferBytes));
    CHECK(hggcMallocHost(&result, bufferBytes));

    int sms, clockKHz;
    CHECK(hggcDeviceGetAttribute(&sms, hggcDevAttrMultiProcessorCount, rank));
    CHECK(hggcDeviceGetAttribute(&clockKHz, hggcDevAttrClockRate, rank));
    blocks = sms - 1;  // Leave at least one SM available for gpuBarrier.
    if (blocks <= 0 || clockKHz <= 0) fail("invalid device clock or SM count");
    maxCycles = (unsigned long long)clockKHz * 10000;
    CHECK(hggcHostAlloc(&hostControl, sizeof(int) * (1 + blocks), hggcHostAllocMapped));
    CHECK(hggcHostGetDevicePointer(&devControl, hostControl, 0));
    CHECK(hggcMalloc(&output, (size_t)blocks * computeThreads * sizeof(*output)));
    control = hostControl;
  }

  void prepare(const BroadcastCase& test, int epoch) {
    for (size_t i = 0; i < test.count; ++i) {
      expected[i] = (i * 17 + epoch * 29 + test.root) & 255;
      result[i] = expected[i] ^ 0xff;
    }
    // Host-to-device DMA avoids adding an SM kernel to the overlap test.
    CHECK(hggcMemcpyAsync(recv, result, test.count, hggcMemcpyHostToDevice, collective));
    if (rank == test.root) {
      CHECK(hggcMemcpyAsync(test.inPlace ? recv : send, expected, test.count, hggcMemcpyHostToDevice, collective));
    }
  }

  void enqueue(const BroadcastCase& test) {
    const void* src = test.inPlace ? recv : (rank == test.root ? send : nullptr);
    CHECK(pcclBroadcast(src, recv, test.count, pcclUint8, test.root, comm, collective));
  }

  void verify(const BroadcastCase& test, int epoch) {
    CHECK(hggcMemcpyAsync(result, recv, test.count, hggcMemcpyDeviceToHost, collective));
    CHECK(hggcStreamSynchronize(collective));
    if (memcmp(expected, result, test.count)) {
      fprintf(stderr, "rank %d: root=%d inPlace=%d bytes=%zu epoch=%d\n",
              rank, test.root, (int)test.inPlace, test.count, epoch);
      fail("incorrect broadcast payload");
    }
  }

  void execute(const BroadcastCase& test, int epoch, const TestGraph* graph = nullptr) {
    prepare(test, epoch);
    CHECK(hggcStreamSynchronize(collective));
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    if (graph) {
      CHECK(hggcGraphLaunch(graph->exec, collective));
    } else {
      enqueue(test);
    }
    verify(test, epoch);
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
  }

  void warmUp() {
    *control = 1;
    holdCompute<<<blocks, computeThreads, 0, work>>>(devControl, output, maxCycles);
    CHECK(hggcGetLastError());
    CHECK(hggcStreamSynchronize(work));
    // Initialize lazy CE resources and stream hints before capturing Broadcast.
    execute({0, true, bufferBytes}, 0);
  }

  void startCompute() {
    std::fill(hostControl, hostControl + blocks + 1, 0);
    holdCompute<<<blocks, computeThreads, 0, work>>>(devControl, output, maxCycles);
    CHECK(hggcGetLastError());
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    for (int b = 0; b < blocks; ++b) {
      while (control[1 + b] != 1) {
        if (std::chrono::steady_clock::now() >= deadline) fail("compute grid did not become resident");
        std::this_thread::yield();
      }
    }
  }

  void stopCompute() {
    *control = 1;
    CHECK(hggcStreamSynchronize(work));
    for (int b = 0; b < blocks; ++b) {
      if (control[1 + b] != 2) fail("compute grid timed out waiting for broadcast");
    }
  }

  void runStress(int rounds) {
    for (int round = 0; round < rounds; ++round) {
      const BroadcastCase test = makeCase(round);
      prepare(test, round + 1);
      if (rank != test.root) enqueue(test);
      startCompute();
      // Both grids must be resident before root submits its Broadcast.
      CHECK(MPI_Barrier(MPI_COMM_WORLD));
      if (rank == test.root) enqueue(test);
      verify(test, round + 1);
      if (hggcStreamQuery(work) != hggcErrorNotReady) fail("compute did not overlap broadcast");
      CHECK(MPI_Barrier(MPI_COMM_WORLD));
      stopCompute();
    }
    if (rank == 0) {
      printf("EAGER PASS: %d rounds, %d resident blocks per device\n", rounds, blocks);
      fflush(stdout);
    }
  }

  TestGraph capture(const BroadcastCase& test) {
    TestGraph graph;
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    CHECK(hggcStreamBeginCapture(collective, hggcStreamCaptureModeThreadLocal));
    enqueue(test);
    CHECK(hggcStreamEndCapture(collective, &graph.graph));
    CHECK(hggcGraphInstantiate(&graph.exec, graph.graph, nullptr, nullptr, 0));
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    return graph;
  }

  void runGraphs(int firstEpoch) {
    int epoch = firstEpoch;
    for (int index = 0; index < graphCases; ++index) {
      const BroadcastCase test = makeCase(index);
      if (rank == 0) {
        printf("GRAPH: root=%d layout=%s bytes=%zu replays=%d\n",
               test.root, test.inPlace ? "in-place" : "out-of-place", test.count, graphReplays);
        fflush(stdout);
      }
      TestGraph graph = capture(test);
      for (int replay = 0; replay < graphReplays; ++replay) {
        execute(test, epoch++, &graph);
        execute(test, epoch++);
      }
      CHECK(hggcGraphExecDestroy(graph.exec));
      CHECK(hggcGraphDestroy(graph.graph));
    }
  }

  ~CeBroadcastTest() {
    CHECK(pcclCommWindowDeregister(comm, window));
    CHECK(pcclCommDestroy(comm));
    CHECK(pcclMemFree(recv));
    CHECK(pcclMemFree(send));
    CHECK(hggcFreeHost(hostControl));
    CHECK(hggcFreeHost(result));
    CHECK(hggcFreeHost(expected));
    CHECK(hggcFree(output));
    CHECK(hggcStreamDestroy(collective));
    CHECK(hggcStreamDestroy(work));
  }
};

int main(int argc, char** argv) {
  CHECK(MPI_Init(&argc, &argv));
  CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  CHECK(setenv("PCCL_CHECK_POINTERS", "0", 1));
  int ranks, devices;
  CHECK(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
  CHECK(hggcGetDeviceCount(&devices));
  if (ranks != 2 || devices < ranks) fail("expected 2 MPI ranks and at least 2 visible PPUs per rank");
  const int rounds = argc == 2 ? atoi(argv[1]) : 64;
  if (argc > 2 || rounds < 4) fail("usage: ce_broadcast_stress_test [rounds >= 4]");

  {
    CeBroadcastTest test(ranks);
    test.warmUp();
    test.runStress(rounds);
    test.runGraphs(rounds + 1);
  }
  if (rank == 0) {
    printf("PASS: %d stress rounds, %d graph replays, %d interleaved eager broadcasts, "
           "both roots, in-place and out-of-place\n",
           rounds, graphCases * graphReplays, graphCases * graphReplays);
  }
  CHECK(MPI_Finalize());
  return 0;
}
