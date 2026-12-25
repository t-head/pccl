//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#include "hggc_runtime.h"
#include "hggc.h"
#include "drv_eit_pccl.h"
#include "pccl.h"
#include <mpi.h>
#include "logger.h"
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

enum Op { Gather, Reduce, Scatter };
static const char* const kernels[] = {"AllGather_ST", "AllReduce_RSxLD_AGxST", "ReduceScatter_LD"};

static void configure(const char* key, const char* value) {
  if (setenv(key, value, 1) != 0) {
    perror(key);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}

// The public runtime version differs from the driver extension version.
static bool expectBatching() {
  const HGeitPccl* table = nullptr;
  HGdriverVersionInfo v = {};
  if (hggcGetExportTable(reinterpret_cast<const void**>(&table),
                         reinterpret_cast<const hggcUUID_t*>(&HG_EIT_ID_PCCL)) != hggcSuccess ||
      !table || table->struct_size < offsetof(HGeitPccl, hgDriverGetVersion) + sizeof(table->hgDriverGetVersion) ||
      !table->hgDriverGetVersion || table->hgDriverGetVersion(&v) != HGGC_SUCCESS) {
    return false;
  }
  return v.driver.major > 7 || (v.driver.major == 7 && v.driver.minor >= 1);
}

// Only rank zero emits Symk plan records. Keep the stream private to this run.
static FILE* capturePlans() {
  FILE* log = tmpfile();
  if (!log) {
    perror("Symk tuning log");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  char path[64];
  snprintf(path, sizeof(path), "/proc/self/fd/%d", fileno(log));
  configure("PCCL_DEBUG_FILE", path);
  configure("PCCL_PER_COMM_HASH_DEBUG_FILE", "");
  configure("PCCL_DEBUG_DEV", "-1");
  configure("PCCL_DEBUG", "INFO");
  configure("PCCL_DEBUG_SUBSYS", "TUNING");
  return log;
}

// Consume just this submission. A numerical match alone could be ordinary fallback.
static void checkPlans(FILE* log, const char* kernel, int works, int limit) {
  if (!log) return;
  clearerr(log);
  char line[4096];
  while (fgets(line, sizeof(line), log)) {
    const char* record = strstr(line, "[Symmetric]:");
    if (!record) continue;
    const char* name = strstr(record, "-> Kernel ");
    const char* count = strstr(record, " nWorks ");
    char actual[96];
    int n = 0;
    const int expected = std::min(works, limit);
    if (!works || !name || !count || sscanf(name, "-> Kernel %95s", actual) != 1 ||
        strcmp(actual, kernel) || sscanf(count, " nWorks %d", &n) != 1 || n != expected) {
      fprintf(stderr, "Expected %s nWorks %d, got %s", kernel, expected, record);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    works -= n;
  }
  if (ferror(log) || works != 0) {
    fprintf(stderr, "Missing %s dispatch for %d work(s), or unreadable tuning log\n", kernel, works);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}

// Distinguish work, peer, replay and position with exact FP32 sums.
static float value(int w, int rank, int replay, int i) {
  return 1 + 8192*w + 512*rank + 128*replay + i%127;
}

static void checkGroup(pcclComm_t comm, hggcStream_t stream, int rank, int ranks,
                       Op op, bool inPlace, const std::vector<int>& counts, FILE* log, int limit,
                       const char* kernel = nullptr) {
  std::vector<int> offsets;
  const int works = std::count_if(counts.begin(), counts.end(), [](int n) { return n != 0; });
  int capacity = 0;
  for (int count : counts) {
    offsets.push_back(capacity + 32);
    capacity += ranks*count + 64; // Guards on both sides, including empty calls.
  }
  const size_t bytes = 2*capacity*sizeof(float);
  void* allocation = nullptr;
  pcclWindow_t window = nullptr;
  PCCLCHECK(pcclMemAlloc(&allocation, bytes));
  PCCLCHECK(pcclCommWindowRegister(comm, allocation, bytes, &window, PCCL_WIN_COLL_SYMMETRIC));
  if (window == nullptr) {
    fprintf(stderr, "rank %d: symmetric registration unavailable\n", rank);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  float* buffer = static_cast<float*>(allocation);
  auto input = [&](int w) {
    return offsets[w] + (inPlace && op == Gather ? rank*counts[w] : 0);
  };
  auto output = [&](int w) {
    return offsets[w] + (inPlace ? (op == Scatter ? rank*counts[w] : 0) : capacity);
  };
  auto submit = [&]() {
    PCCLCHECK(pcclGroupStart());
    for (int w = 0; w < (int)counts.size(); ++w) {
      float* src = buffer + input(w);
      float* dst = buffer + output(w);
      if (op == Gather) {
        PCCLCHECK(pcclAllGather(src, dst, counts[w], pcclFloat32, comm, stream));
      } else if (op == Reduce) {
        PCCLCHECK(pcclAllReduce(src, dst, counts[w], pcclFloat32, pcclSum, comm, stream));
      } else {
        PCCLCHECK(pcclReduceScatter(src, dst, counts[w], pcclFloat32, pcclSum, comm, stream));
      }
    }
    PCCLCHECK(pcclGroupEnd());
  };

  hggcGraph_t graph;
  hggcGraphExec_t exec;
  for (int pass = 0; pass < 3; ++pass) {
    std::vector<float> expected(2*capacity, -1), got(2*capacity);
    for (int w = 0; w < (int)counts.size(); ++w) {
      for (int i = 0; i < counts[w]*(op == Scatter ? ranks : 1); ++i)
        expected[input(w)+i] = value(w, rank, pass, i);
    }
    HGGCCHECK(hggcMemcpy(buffer, expected.data(), bytes, hggcMemcpyHostToDevice));
    if (pass == 0) {
      submit();
    } else {
      if (pass == 1) {
        HGGCCHECK(hggcStreamBeginCapture(stream, hggcStreamCaptureModeThreadLocal));
        submit();
        HGGCCHECK(hggcStreamEndCapture(stream, &graph));
        HGGCCHECK(hggcGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      }
      HGGCCHECK(hggcGraphLaunch(exec, stream));
    }
    HGGCCHECK(hggcStreamSynchronize(stream));
    // Eager and capture each schedule once. Replay reuses the captured plans.
    checkPlans(log, kernel ? kernel : kernels[op], pass < 2 ? works : 0, limit);
    HGGCCHECK(hggcMemcpy(got.data(), buffer, bytes, hggcMemcpyDeviceToHost));
    for (int w = 0; w < (int)counts.size(); ++w) {
      for (int i = 0; i < counts[w]; ++i) {
        float sum = 0;
        for (int peer = 0; peer < ranks; ++peer) {
          if (op == Gather)
            expected[output(w)+peer*counts[w]+i] = value(w, peer, pass, i);
          else
            sum += value(w, peer, pass, i + (op == Scatter ? rank*counts[w] : 0));
        }
        if (op != Gather) expected[output(w)+i] = sum;
      }
    }
    for (int i = 0; i < 2*capacity; ++i) {
      if (got[i] != expected[i]) {
        fprintf(stderr, "rank %d op %d inPlace %d pass %d index %d got %g expected %g\n",
                rank, op, inPlace, pass, i, got[i], expected[i]);
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
    }
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
  }
  HGGCCHECK(hggcGraphExecDestroy(exec));
  HGGCCHECK(hggcGraphDestroy(graph));
  PCCLCHECK(pcclCommWindowDeregister(comm, window));
  PCCLCHECK(pcclMemFree(allocation));
}

// Only the output must be symmetric. Vary the local input alignment across
// ranks, including non-word offsets, without changing any output slot.
static void checkGather2D(pcclComm_t comm, hggcStream_t stream, int rank, int ranks) {
  constexpr int count = 4*2048 + 512 + 128;
  constexpr int offsets[] = {0, 1, 2, 3, 4, 16, 64, 128};
  const int offset = offsets[rank%8];
  std::vector<unsigned char> src(count), dst(count*ranks);
  for (int i = 0; i < count; ++i) src[i] = (rank*17 + i)%251;
  unsigned char* input = nullptr;
  void* output = nullptr;
  pcclWindow_t window = nullptr;
  HGGCCHECK(hggcMalloc(&input, count + offset));
  HGGCCHECK(hggcMemcpy(input + offset, src.data(), count, hggcMemcpyHostToDevice));
  PCCLCHECK(pcclMemAlloc(&output, dst.size()));
  PCCLCHECK(pcclCommWindowRegister(comm, output, dst.size(), &window, PCCL_WIN_COLL_SYMMETRIC));
  if (window == nullptr) MPI_Abort(MPI_COMM_WORLD, 1);
  HGGCCHECK(hggcMemset(output, 0xff, dst.size()));
  PCCLCHECK(pcclAllGather(input + offset, output, count, pcclUint8, comm, stream));
  HGGCCHECK(hggcStreamSynchronize(stream));
  HGGCCHECK(hggcMemcpy(dst.data(), output, dst.size(), hggcMemcpyDeviceToHost));
  for (int peer = 0; peer < ranks; ++peer) {
    for (int i = 0; i < count; ++i) {
      if (dst[peer*count+i] != (peer*17 + i)%251) {
        fprintf(stderr, "rank %d: ST_2D mismatch at peer %d byte %d\n", rank, peer, i);
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
    }
  }
  PCCLCHECK(pcclCommWindowDeregister(comm, window));
  PCCLCHECK(pcclMemFree(output));
  HGGCCHECK(hggcFree(input));
}

int main(int argc, char** argv) {
  MPICHECK(MPI_Init(&argc, &argv));
  int rank, ranks;
  MPICHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  MPICHECK(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
  const bool help = argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"));
  const char* kernel = std::getenv("PCCL_SYM_KERNEL");
  const bool autoLL = argc == 2 && !strcmp(argv[1], "--auto-ll");
  const bool test2D = (argc == 2 && !strcmp(argv[1], "--st-2d")) ||
                      (argc == 1 && kernel && !strcmp(kernel, "AllGather_ST_2D"));
  if (help || (argc != 1 && !test2D && !autoLL)) {
    if (rank == 0) printf("Usage: mpirun -np 4 ./build/pcclSymkGroupTest [--auto-ll]\n"
                          "       mpirun -np 8 ./build/pcclSymkGroupTest --st-2d\n");
    MPICHECK(MPI_Finalize());
    return help ? 0 : 1;
  }
  if (autoLL && ranks != 4) {
    if (rank == 0) fprintf(stderr, "Use four ranks on a switched ICN for --auto-ll.\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  if (test2D ? (ranks != 8 && ranks != 16) : (ranks < 2 || ranks > 8)) {
    if (rank == 0) fprintf(stderr, "Use 8 or 16 local ranks for ST_2D and 2 to 8 for grouped tests.\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  // Pin this fixture to bulk ST, LD/ST and LD (bits 3, 1 and 7), or ST_2D (bit 5).
  configure("PCCL_ENABLE_EXT_KERNEL", "0");
  if (!autoLL) {
    configure("PCCL_SYM_KERNEL_ID", test2D ? "32" : "138");
    if (!std::getenv("PCCL_SYM_CTAS")) configure("PCCL_SYM_CTAS", "4");
    configure("PCCL_WORK_ARGS_BYTES", "1024");
  }
  FILE* log = rank == 0 ? capturePlans() : nullptr;
  HGGCCHECK(hggcSetDevice(rank));
  pcclUniqueId id;
  if (rank == 0) PCCLCHECK(pcclGetUniqueId(&id));
  MPICHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
  pcclComm_t comm;
  hggcStream_t stream;
  PCCLCHECK(pcclCommInitRank(&comm, ranks, id, rank));
  HGGCCHECK(hggcStreamCreate(&stream));
  if (autoLL) {
    // Two independent 32 KiB FP32 sums must each keep the automatic LL choice.
    checkGroup(comm, stream, rank, ranks, Reduce, false, {8192, 8192}, log, 1, "AllReduce_AGxLL_R");
  } else if (test2D) {
    checkGather2D(comm, stream, rank, ranks);
    checkPlans(log, "AllGather_ST_2D", 1, 1);
  } else {
    // A 1 KiB plan fits seven works with all channel slots reserved.
    const int limit = rank == 0 && expectBatching() ? 7 : 1;
    if (rank == 0) printf("Checking Symk %s dispatch for AG, AR and RS\n",
                          limit == 1 ? "single-work" : "batched (3 and 7+2)");
    for (Op op : {Gather, Reduce, Scatter}) {
      for (bool inPlace : {false, true}) {
        // Four CTAs share 4 + 16 + 4 cells. Both edges of the middle work
        // share channels with a neighbor. Leave partial packs in each work.
        checkGroup(comm, stream, rank, ranks, op, inPlace, {1023, 0, 4093, 1021}, log, limit);
        // Reserving all channel entries leaves room for seven works in 1 KiB.
        checkGroup(comm, stream, rank, ranks, op, inPlace, {1, 9, 257, 17, 1024, 5, 259, 3, 515}, log, limit);
      }
    }
  }
  PCCLCHECK(pcclCommFinalize(comm));
  PCCLCHECK(pcclCommDestroy(comm));
  HGGCCHECK(hggcStreamDestroy(stream));
  if (rank == 0) printf("%s passed on %d ranks\n",
                        test2D ? "ST_2D mixed input alignment" :
                        autoLL ? "Automatic LL dispatch" : "Grouped symmetric collectives", ranks);
  if (log) fclose(log);
  MPICHECK(MPI_Finalize());
  return testSuccess;
}
