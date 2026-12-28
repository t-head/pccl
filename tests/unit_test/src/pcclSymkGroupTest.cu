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
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

enum Op { AllGather, AllReduce, ReduceScatter, Broadcast, AlltoAll, Scatter, Gather };
static const char* const opNames[] = {
    "AllGather", "AllReduce", "ReduceScatter", "Broadcast", "AlltoAll", "Scatter", "Gather"};
static const char* const kernels[] = {"AllGather_ST", "AllReduce_RSxLD_AGxST", "ReduceScatter_LD"};

struct CeCase {
  const char* option;
  const char* rankZeroMode;
  const char* peerMode;
  int waitBits;  // Zero expects a kernel barrier.
};

static const CeCase ceCases[] = {
    {"--ce-shm=kernel",   "0", "0", 0},
    {"--ce-shm=write64",  "1", "1", 64},
    {"--ce-shm=memcpy",   "2", "2", 32},
    {"--ce-shm=mixed",    "0", "1", 0},
    {"--ce-shm=mismatch", "1", "2", 0},
};

// Check the negotiated path on every rank, independent of how the driver batches operations.
static void checkCeBarriers(hggcGraph_t graph, const CeCase& ce, int rank, int ranks, Op op) {
  size_t count = 0;
  HGGCCHECK(hggcGraphGetNodes(graph, nullptr, &count));
  std::vector<hggcGraphNode_t> nodes(count);
  HGGCCHECK(hggcGraphGetNodes(graph, nodes.data(), &count));
  int kernelCount = 0, copies = 0;
  const bool wide = ce.waitBits == 64;
  const auto waitOp = wide ? HG_STREAM_MEM_OP_WAIT_VALUE_64 : HG_STREAM_MEM_OP_WAIT_VALUE_32;
  const auto writeOp = wide ? HG_STREAM_MEM_OP_WRITE_VALUE_64 : HG_STREAM_MEM_OP_WRITE_VALUE_32;
  const size_t alignment = wide ? sizeof(uint64_t) : sizeof(uint32_t);
  // Graph node enumeration need not follow stream order. Match flags by address.
  std::set<HGdeviceptr> waits, resets, sends;
  auto fail = [&](const char* reason) {
    fprintf(stderr, "rank %d %s %s: %s (kernels=%d waits=%zu resets=%zu sends=%zu flagCopies=%d)\n",
            rank, opNames[op], ce.option, reason, kernelCount, waits.size(), resets.size(), sends.size(), copies);
    MPI_Abort(MPI_COMM_WORLD, 1);
  };
  for (auto node : nodes) {
    HGgraphNodeType type;
    HGCHECK(hgGraphNodeGetType((HGgraphNode)node, &type));
    if (type == HG_GRAPH_NODE_TYPE_KERNEL) ++kernelCount;
    if (type == HG_GRAPH_NODE_TYPE_MEMCPY) {
      HGGC_MEMCPY3D copy = {};
      HGCHECK(hgGraphMemcpyNodeGetParams((HGgraphNode)node, &copy));
      // All payloads in this fixture are larger than a single flag.
      if (copy.WidthInBytes == sizeof(uint32_t) && copy.Height == 1 && copy.Depth == 1) ++copies;
    }
    if (type != HG_GRAPH_NODE_TYPE_BATCH_MEM_OP) continue;
    HGGC_BATCH_MEM_OP_NODE_PARAMS params = {};
    HGCHECK(hgGraphBatchMemOpNodeGetParams((HGgraphNode)node, &params));
    if (params.count && !params.paramArray) fail("missing graph memory operations");
    for (unsigned i = 0; i < params.count; ++i) {
      const auto& memOp = params.paramArray[i];
      if (memOp.operation == waitOp) {
        const auto& wait = memOp.waitValue;
        if (wait.flags != HG_STREAM_WAIT_VALUE_EQ || (wide ? wait.value64 : wait.value) != 1 ||
            wait.address % alignment || !waits.insert(wait.address).second) fail("invalid or duplicate wait");
      } else if (memOp.operation == writeOp) {
        const auto& write = memOp.writeValue;
        const uint64_t value = wide ? write.value64 : write.value;
        if (write.flags != HG_STREAM_WRITE_VALUE_DEFAULT || write.address % alignment) fail("invalid flag write");
        if (value == 0) {
          if (!resets.insert(write.address).second) fail("duplicate reset");
        } else if (!wide || value != 1 || !sends.insert(write.address).second) {
          fail("invalid or duplicate signal");
        }
      } else {
        fail("unexpected graph memory operation");
      }
    }
  }
  const int phases = op == Broadcast && ranks > 2 ? 3 : 2;
  const size_t flags = ce.waitBits ? phases * (ranks - 1) : 0;
  if (kernelCount != (ce.waitBits ? 0 : phases) || waits.size() != flags || waits != resets ||
      sends.size() != (wide ? flags : 0) || copies != (ce.waitBits == 32 ? (int)flags : 0)) {
    fail("unexpected barriers");
  }
}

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
  // Reserve 128 passes and eight ranks per work.
  return 1 + ((w*128 + replay)*8 + rank)*128 + i%127;
}

struct GroupTest {
  pcclComm_t comm;
  hggcStream_t stream;
  int rank, ranks;
  FILE* log;
  const CeCase* ce;

  void check(const std::vector<Op>& ops, bool inPlace, const std::vector<int>& counts,
             int limit = 1, const char* kernel = nullptr) const;
};

void GroupTest::check(const std::vector<Op>& ops, bool inPlace, const std::vector<int>& counts,
                      int limit, const char* kernel) const {
  const int root = ranks - 1;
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
  auto input = [&](Op op, int w) {
    return offsets[w] + (inPlace && op == AllGather ? rank*counts[w] : 0);
  };
  auto output = [&](Op op, int w) {
    return offsets[w] + (inPlace ? (op == ReduceScatter ? rank*counts[w] : 0) : capacity);
  };
  auto submit = [&](Op op) {
    PCCLCHECK(pcclGroupStart());
    for (int w = 0; w < (int)counts.size(); ++w) {
      float* src = buffer + input(op, w);
      float* dst = buffer + output(op, w);
      if (op == AllGather) {
        PCCLCHECK(pcclAllGather(src, dst, counts[w], pcclFloat32, comm, stream));
      } else if (op == AllReduce) {
        PCCLCHECK(pcclAllReduce(src, dst, counts[w], pcclFloat32, pcclSum, comm, stream));
      } else if (op == ReduceScatter) {
        PCCLCHECK(pcclReduceScatter(src, dst, counts[w], pcclFloat32, pcclSum, comm, stream));
      } else if (op == Broadcast) {
        PCCLCHECK(pcclBroadcast(src, dst, ranks*counts[w], pcclFloat32, root, comm, stream));
      } else if (op == AlltoAll) {
        PCCLCHECK(pcclAlltoAll(src, dst, counts[w], pcclFloat32, comm, stream));
      } else if (op == Scatter) {
        PCCLCHECK(pcclScatter(src, dst, counts[w], pcclFloat32, root, comm, stream));
      } else {
        PCCLCHECK(pcclGather(src, dst, counts[w], pcclFloat32, root, comm, stream));
      }
    }
    PCCLCHECK(pcclGroupEnd());
  };

  struct Capture {
    hggcGraph_t graph = nullptr;
    hggcGraphExec_t exec = nullptr;
  };
  std::vector<Capture> captures(ops.size());
  // Run each collective twice before switching. Every third launch is eager,
  // so each captured graph sees both consecutive replays and other collectives.
  const int passes = ce ? 100 : 3;
  for (int pass = 0; pass < passes; ++pass) {
    const size_t index = (pass / 2) % ops.size();
    const Op op = ops[index];
    auto& capture = captures[index];
    const bool fullInput = op == ReduceScatter || op == Broadcast || op == AlltoAll || op == Scatter;
    if (ce && rank == pass % ranks) usleep(1000);
    std::vector<float> expected(2*capacity, -1), got(2*capacity);
    for (int w = 0; w < (int)counts.size(); ++w) {
      for (int i = 0; i < counts[w]*(fullInput ? ranks : 1); ++i)
        expected[input(op, w)+i] = value(w, rank, pass, i);
    }
    HGGCCHECK(hggcMemcpy(buffer, expected.data(), bytes, hggcMemcpyHostToDevice));
    if (pass % 3 == 0) {
      submit(op);
    } else {
      if (!capture.exec) {
        HGGCCHECK(hggcStreamBeginCapture(stream, hggcStreamCaptureModeThreadLocal));
        submit(op);
        HGGCCHECK(hggcStreamEndCapture(stream, &capture.graph));
        if (ce) checkCeBarriers(capture.graph, *ce, rank, ranks, op);
        HGGCCHECK(hggcGraphInstantiate(&capture.exec, capture.graph, nullptr, nullptr, 0));
      }
      HGGCCHECK(hggcGraphLaunch(capture.exec, stream));
    }
    HGGCCHECK(hggcStreamSynchronize(stream));
    // Eager and capture each schedule once. Replay reuses the captured plans.
    if (!ce) checkPlans(log, kernel ? kernel : kernels[op], pass < 2 ? works : 0, limit);
    HGGCCHECK(hggcMemcpy(got.data(), buffer, bytes, hggcMemcpyDeviceToHost));
    for (int w = 0; w < (int)counts.size(); ++w) {
      if (op == AllReduce || op == ReduceScatter) {
        const int offset = op == ReduceScatter ? rank*counts[w] : 0;
        for (int i = 0; i < counts[w]; ++i) {
          float sum = 0;
          for (int peer = 0; peer < ranks; ++peer) sum += value(w, peer, pass, offset+i);
          expected[output(op, w)+i] = sum;
        }
        continue;
      }
      if (op == Gather && rank != root) continue;
      const int chunks = op == Scatter ? 1 : ranks;
      for (int chunk = 0; chunk < chunks; ++chunk) {
        const int source = op == Broadcast || op == Scatter ? root : chunk;
        const int part = op == Broadcast ? chunk : (op == AlltoAll || op == Scatter ? rank : 0);
        for (int i = 0; i < counts[w]; ++i)
          expected[output(op, w)+chunk*counts[w]+i] = value(w, source, pass, part*counts[w]+i);
      }
    }
    for (int i = 0; i < 2*capacity; ++i) {
      if (got[i] != expected[i]) {
        fprintf(stderr, "rank %d %s inPlace %d pass %d index %d got %g expected %g\n",
                rank, opNames[op], inPlace, pass, i, got[i], expected[i]);
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
    }
    // Let CE barriers protect buffer reuse without a host rendezvous between launches.
    if (!ce || pass == passes - 1) MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
  }
  for (auto& capture : captures) {
    HGGCCHECK(hggcGraphExecDestroy(capture.exec));
    HGGCCHECK(hggcGraphDestroy(capture.graph));
  }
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
  const CeCase* ce = nullptr;
  for (const auto& c : ceCases) {
    if (argc == 2 && !strcmp(argv[1], c.option)) ce = &c;
  }
  if (help || (argc != 1 && !test2D && !autoLL && !ce)) {
    if (rank == 0) printf("Usage: mpirun -np 4 ./build/pcclSymkGroupTest [--auto-ll]\n"
                          "       mpirun -np 8 ./build/pcclSymkGroupTest --st-2d\n"
                          "       mpirun -np 4 ./build/pcclSymkGroupTest "
                          "--ce-shm=kernel|write64|memcpy|mixed|mismatch\n");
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
  configure("PCCL_ENABLE_EXT_KERNEL", "0");
  if (ce) {
    configure("PCCL_CTA_POLICY", std::to_string(PCCL_CTA_POLICY_ZERO).c_str());
    configure("PCCL_CE_SHM_MEM_OP", rank == 0 ? ce->rankZeroMode : ce->peerMode);
    configure("PCCL_CE_BROADCAST_ALGO", "1");
    configure("PCCL_CE_OKI_ENABLE_AG", "0");
  } else if (!autoLL) {
    // Pin this fixture to bulk ST, LD/ST and LD (bits 3, 1 and 7), or ST_2D (bit 5).
    configure("PCCL_SYM_KERNEL_ID", test2D ? "32" : "138");
    if (!std::getenv("PCCL_SYM_CTAS")) configure("PCCL_SYM_CTAS", "4");
    configure("PCCL_WORK_ARGS_BYTES", "1024");
  }
  FILE* log = !ce && rank == 0 ? capturePlans() : nullptr;
  HGGCCHECK(hggcSetDevice(rank));
  pcclUniqueId id;
  if (rank == 0) PCCLCHECK(pcclGetUniqueId(&id));
  MPICHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
  pcclComm_t comm;
  hggcStream_t stream;
  PCCLCHECK(pcclCommInitRank(&comm, ranks, id, rank));
  HGGCCHECK(hggcStreamCreate(&stream));
  const GroupTest test{comm, stream, rank, ranks, log, ce};
  if (ce) {
    test.check({AllGather, Broadcast, AlltoAll, Scatter, Gather}, false, {4093});
  } else if (autoLL) {
    // Two independent 32 KiB FP32 sums must each keep the automatic LL choice.
    test.check({AllReduce}, false, {8192, 8192}, 1, "AllReduce_AGxLL_R");
  } else if (test2D) {
    checkGather2D(comm, stream, rank, ranks);
    checkPlans(log, "AllGather_ST_2D", 1, 1);
  } else {
    // A 1 KiB plan fits seven works with all channel slots reserved.
    const int limit = rank == 0 && expectBatching() ? 7 : 1;
    if (rank == 0) printf("Checking Symk %s dispatch for AG, AR and RS\n",
                          limit == 1 ? "single-work" : "batched (3 and 7+2)");
    for (Op op : {AllGather, AllReduce, ReduceScatter}) {
      for (bool inPlace : {false, true}) {
        // Four CTAs share 4 + 16 + 4 cells. Both edges of the middle work
        // share channels with a neighbor. Leave partial packs in each work.
        test.check({op}, inPlace, {1023, 0, 4093, 1021}, limit);
        // Reserving all channel entries leaves room for seven works in 1 KiB.
        test.check({op}, inPlace, {1, 9, 257, 17, 1024, 5, 259, 3, 515}, limit);
      }
    }
  }
  PCCLCHECK(pcclCommFinalize(comm));
  PCCLCHECK(pcclCommDestroy(comm));
  HGGCCHECK(hggcStreamDestroy(stream));
  if (rank == 0) printf("%s passed on %d ranks\n",
                        ce ? ce->option : test2D ? "ST_2D mixed input alignment" :
                        autoLL ? "Automatic LL dispatch" : "Grouped symmetric collectives", ranks);
  if (log) fclose(log);
  MPICHECK(MPI_Finalize());
  return testSuccess;
}
