/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "pccl_internal.h"
#include "param.h"
#include "comm.h"
#include "graph/topo.h"
#include "ce_coll.h"
#include "alloc.h"
#include "symmetric.h"
#include "utils.h"
#include "dev_runtime.h"
#include "ce_coll_direct_tree.h"
#include <algorithm>
#include <cmath>
#include <cstring>

PCCL_PARAM(CeAg2StageMinSize, "CE_AG_2STAGE_MIN_SIZE", 0);
PCCL_PARAM(CeAg2StageOptMinSize, "CE_AG_2STAGE_OPT_MIN_SIZE", 0);

namespace {

enum broadcastAlgo {
  BCAST_ALGO_DIRECT = 0,
  BCAST_ALGO_SINGLE_TREE = 1,
  BCAST_ALGO_MULTI_TREE = 2,
};

struct broadcastConfig {
  PPU_TYPE ppuType;
  int nRanks;
  size_t multiTreeMinBytes;  // threshold to switch from DIRECT / SINGLE_TREE to MULTI_TREE
  size_t sliceEquivBytes;    // alpha_eff * BW_agg in bytes for K* = round(sqrt((H-1)*B / sliceEquivBytes))
};

// CE broadcast tuning table for direct-connect platforms.
const struct broadcastConfig broadcastConfigs[] = {
// ppuType,     nRanks, multiTreeMinBytes, sliceEquivBytes
  { _PPU_ZW810E, 4,     1_MB,              1_MB },
  { _PPU_ZW810E, 8,     1_MB,              2_MB },
  { _ZW_M890L,   4,     2_MB,              2_MB },
  { _ZW_M890L,   8,     1_MB,              4_MB },
};
const int broadcastConfigsCount = sizeof(broadcastConfigs) / sizeof(broadcastConfigs[0]);

}  // namespace

struct pcclCeAllGatherStrategy {
  int peerNumStage1;
  int peerNumStage2;
  int icnConnectedPeers[NCCL_MAX_LOCAL_RANKS];
};

struct pcclCeDirectCollConfig {
  // Strategy lifecycle management: Initialized at communicator setup and destroyed
  // when the communicator is finalized to ensure proper resource cleanup
  struct pcclCeAllGatherStrategy* agOneStageStrategy;
  struct pcclCeAllGatherStrategy* agTwoStageStrategy;
  int* topoArray;
  struct rootPlans* bcastPlans;
};

// Machine types that support two-stage topology optimization for CE allgather
static const PPU_TYPE ceAllGatherTwoStageTypes[] = {
  _PPU_ZW810,
  _PPU_ZW810E,
  _ZW_M890P,
  _ZW_M890L,
  _ZW_M530
};
static const int ceAllGatherTwoStageTypesCount = sizeof(ceAllGatherTwoStageTypes) / sizeof(ceAllGatherTwoStageTypes[0]);

static inline bool isCeAllGatherTwoStageSupported(PPU_TYPE ppuType) {
  for (int i = 0; i < ceAllGatherTwoStageTypesCount; i++) {
    if (ppuType == ceAllGatherTwoStageTypes[i]) return true;
  }
  return false;
}

ncclResult_t pcclCeDirectInitConfigs(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  struct pcclCeDirectCollConfig* config = nullptr;
  struct pcclCeAllGatherStrategy* strategy = nullptr;
  NCCLCHECKGOTO(ncclCalloc(&config, 1), ret, fail);
  comm->ceCollConfigs = config;

  NCCLCHECKGOTO(ncclCalloc(&config->agOneStageStrategy, 1), ret, fail);
  config->agOneStageStrategy->peerNumStage1 = comm->nRanks - 1;
  config->agOneStageStrategy->peerNumStage2 = 0;
  for (int i = 0; i < comm->nRanks - 1; i++) {
    config->agOneStageStrategy->icnConnectedPeers[i] = (i + comm->rank + 1) % comm->nRanks;
  }

  // Capture direct ICN link multiplicity matrix for topology-aware CE collectives.
  if (comm->nNodes == 1 && comm->nRanks >= 2 && comm->nRanks <= maxTreeRanks &&
      comm->topo->nodes[NVS].count == 0) {
    NCCLCHECKGOTO(ncclCalloc(&config->topoArray, (size_t)comm->nRanks * comm->nRanks), ret, fail);
    NCCLCHECKGOTO(pcclFillPPUTopoArray(config->topoArray, comm), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&config->bcastPlans, comm->nRanks), ret, fail);
  }

  if (comm->nRanks != 8) return ncclSuccess;

  NCCLCHECKGOTO(ncclCalloc(&strategy, 1), ret, fail);
  config->agTwoStageStrategy = strategy;

  // Initialize counts: by default, all peers participate in stage 1
  strategy->peerNumStage1 = comm->nRanks - 1;
  strategy->peerNumStage2 = 0;
  for (int i = 0; i < comm->nRanks - 1; i++) {
    strategy->icnConnectedPeers[i] = (i + comm->rank + 1) % comm->nRanks;
  }

  // Apply topology optimization for specific PPU hardware types when running with 8 ranks
  // See ceAllGatherTwoStageTypes for supported machine types
  if (config->topoArray != nullptr && isCeAllGatherTwoStageSupported(comm->ppuType)) {
    int* topoArray = config->topoArray;
    int directPeers = 0;
    for (int peer = 0; peer < comm->nRanks; peer++) {
      if (peer != comm->rank) {
        if (topoArray[comm->rank * comm->nRanks + peer]) {
          strategy->icnConnectedPeers[directPeers++] = peer;
        }
      }
    }

    // Topology requirement: Each peer must have exactly 4 direct connections via ICN
    // This constraint ensures optimal two-stage communication patterns for this specific hardware
    if (directPeers == 4) {
      int isolatedPeerIndex = 0;
      for (int i = 0; i < directPeers; i++) {
        int peerI = strategy->icnConnectedPeers[i];
        bool isolatePeerFlag = true;
        for (int j = 0; j < directPeers; j++) {
          if (i == j) continue;
          int peerJ = strategy->icnConnectedPeers[j];
          if (topoArray[peerI * comm->nRanks + peerJ]) {
            isolatePeerFlag = false;
            break;
          }
        }
        if (isolatePeerFlag) {
          isolatedPeerIndex = i;
          break;
        }
      }

      // Reorder so that the isolated peer (not in the 4FC region) comes first
      std::swap(strategy->icnConnectedPeers[0], strategy->icnConnectedPeers[isolatedPeerIndex]);

      // Update stage counts for optimized two-stage operation
      strategy->peerNumStage1 = 4;
      strategy->peerNumStage2 = 3;
    }
  }

  return ret;
fail:
  if (config != nullptr) {
    NCCLCHECKIGNORE(ncclFree(config->bcastPlans), ret);
    NCCLCHECKIGNORE(ncclFree(config->topoArray), ret);
    NCCLCHECKIGNORE(ncclFree(config->agTwoStageStrategy), ret);
    NCCLCHECKIGNORE(ncclFree(config->agOneStageStrategy), ret);
    NCCLCHECKIGNORE(ncclFree(config), ret);
    comm->ceCollConfigs = nullptr;
  }
  return ret;
}

ncclResult_t pcclCeDirectFreeConfigs(ncclComm_t comm) {
  struct pcclCeDirectCollConfig* config = (struct pcclCeDirectCollConfig*)comm->ceCollConfigs;
  if (config == nullptr) return ncclSuccess;
  NCCLCHECK(ncclFree(config->bcastPlans));
  NCCLCHECK(ncclFree(config->topoArray));
  NCCLCHECK(ncclFree(config->agTwoStageStrategy));
  NCCLCHECK(ncclFree(config->agOneStageStrategy));
  NCCLCHECK(ncclFree(config));
  comm->ceCollConfigs = nullptr;
  return ncclSuccess;
}

static const struct broadcastConfig* broadcastGetConfig(PPU_TYPE ppuType, int nRanks) {
  for (int i = 0; i < broadcastConfigsCount; i++) {
    if (broadcastConfigs[i].ppuType == ppuType && broadcastConfigs[i].nRanks == nRanks) {
      return &broadcastConfigs[i];
    }
  }
  return nullptr;
}

static struct rootPlans* broadcastGetRootPlans(ncclComm_t comm, int rootRank) {
  struct pcclCeDirectCollConfig* config = (struct pcclCeDirectCollConfig*)comm->ceCollConfigs;
  if (config == nullptr || config->topoArray == nullptr || config->bcastPlans == nullptr) return nullptr;
  if (rootRank < 0 || rootRank >= comm->nRanks) return nullptr;
  struct rootPlans* rp = &config->bcastPlans[rootRank];
  if (rp->initialized) return rp;
  rp->initialized = true;
  initRootPlans(comm->nRanks, config->topoArray, rootRank, comm->rank, rp);
  return rp;
}

// ============================================================================
// CE Direct Broadcast selection & execution
// ============================================================================

static ncclResult_t broadcastSelectAlgo(ncclComm_t comm, const struct rootPlans* rp, size_t totalBytes, enum broadcastAlgo* algoOut) {
  int64_t overrideAlgo = pcclParamCeBroadcastAlgo();
  if (overrideAlgo != -1) {
    switch (overrideAlgo) {
      case BCAST_ALGO_DIRECT:
        *algoOut = BCAST_ALGO_DIRECT;
        return ncclSuccess;
      case BCAST_ALGO_MULTI_TREE:
        if (comm->nRanks > 2 && rp && rp->multiTree.valid) {
          *algoOut = BCAST_ALGO_MULTI_TREE;
          return ncclSuccess;
        }
        break;
      case BCAST_ALGO_SINGLE_TREE:
        if (comm->nRanks > 2 && rp && !rp->rootDirectAllIcn && rp->singleTree.valid) {
          *algoOut = BCAST_ALGO_SINGLE_TREE;
          return ncclSuccess;
        }
        break;
      default:
        break;
    }
    ERROR("Unsupported PCCL_CE_BROADCAST_ALGO=%ld for CE Direct Broadcast (nRanks=%d rootDirectAllIcn=%d singleValid=%d multiValid=%d; supported: 0=DIRECT, 1=SINGLE_TREE, 2=MULTI_TREE)",
          (long)overrideAlgo, comm->nRanks, rp ? (int)rp->rootDirectAllIcn : 0,
          rp ? (int)rp->singleTree.valid : 0, rp ? (int)rp->multiTree.valid : 0);
    return ncclInvalidUsage;
  }

  if (totalBytes == 0 || comm->nRanks <= 2) {
    *algoOut = BCAST_ALGO_DIRECT;
    return ncclSuccess;
  }

  const struct broadcastConfig* cfg = broadcastGetConfig(comm->ppuType, comm->nRanks);
  if (cfg != nullptr && totalBytes >= cfg->multiTreeMinBytes && rp && rp->multiTree.valid) {
    *algoOut = BCAST_ALGO_MULTI_TREE;
    return ncclSuccess;
  }
  *algoOut = (rp && !rp->rootDirectAllIcn && rp->singleTree.valid) ? BCAST_ALGO_SINGLE_TREE : BCAST_ALGO_DIRECT;
  return ncclSuccess;
}

static size_t broadcastPipeSlices(size_t totalBytes, int maxDepth, size_t sliceEquivBytes) {
  if (maxDepth <= 1 || sliceEquivBytes == 0) return 1;
  double kOpt = std::sqrt((double)(maxDepth - 1) * (double)totalBytes / (double)sliceEquivBytes);
  size_t k = (size_t)std::llround(kOpt);
  if (k < 1) k = 1;
  if (k > 128) k = 128;
  return k;
}

static ncclResult_t broadcastRunTreePlan(ncclComm_t comm, struct ncclCeCollArgs* args, const struct treePlan* plan,
                                          size_t numSlices, hggcStream_t stream) {
  const size_t totalBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  const int rootRank = args->rootRank;
  const bool outOfPlace = (mySendBuff != myRecvBuff);
  // Schedule planned root writeback unconditionally when supported, because
  // non-root ranks may alias sendBuff == recvBuff even when root is out-of-place.
  const bool useRxWriteback = plan->hasRootWriteback;

  // Pre-resolve peer receive buffer base pointers.
  uint8_t* peerRecvBases[maxTreeRanks] = {};
  const size_t recvBaseOffset = myRecvBuff - (uint8_t*)args->recvWin->userPtr;
  for (int i = 0; i < plan->numMyEdges; i++) {
    int dst = plan->myEdges[i].dstRank;
    if (peerRecvBases[dst] == nullptr) {
      void* ptr = nullptr;
      NCCLCHECK(ncclDevrGetLsaRankPtr(comm, args->recvWin, recvBaseOffset, dst, &ptr));
      peerRecvBases[dst] = (uint8_t*)ptr;
    }
  }
  if (useRxWriteback && plan->numMyRootWbEdges > 0 && peerRecvBases[rootRank] == nullptr) {
    void* ptr = nullptr;
    NCCLCHECK(ncclDevrGetLsaRankPtr(comm, args->recvWin, recvBaseOffset, rootRank, &ptr));
    peerRecvBases[rootRank] = (uint8_t*)ptr;
  }

  // Stack-backed batch descriptor arrays (zero per-call heap allocations).
  static constexpr size_t maxBatchOps = maxTreeEdges + maxTrees + 2;
  void* srcs[maxBatchOps];
  void* dsts[maxBatchOps];
  size_t sizes[maxBatchOps];
  int32_t targets[maxBatchOps];
  struct ncclCeBatchOpsParams batchOpsParams = {};
  batchOpsParams.srcs = srcs;
  batchOpsParams.dsts = dsts;
  batchOpsParams.sizes = sizes;
  batchOpsParams.targets = targets;

  const size_t numTrees = (size_t)plan->numTrees;
  const size_t totalSubChunks = numSlices * numTrees;
  const bool align512 = (totalBytes >= totalSubChunks * 1024);
  const size_t totalSteps = numSlices + (size_t)plan->maxDepth - 1;

  // Return the byte offset of cut point `idx` when partitioning [0, totalBytes) into `totalSubChunks` contiguous chunks: 
  // chunk `idx` spans [subChunkBoundary(idx), subChunkBoundary(idx + 1)).
  auto subChunkBoundary = [&](size_t idx) -> size_t {
    if (idx == 0) return 0;
    if (idx >= totalSubChunks) return totalBytes;
    size_t q = totalBytes / totalSubChunks;
    size_t r = totalBytes % totalSubChunks;
    size_t pos = idx * q + (idx * r) / totalSubChunks;
    if (align512) {
      pos = (pos + 255) & ~(size_t)511;
      if (pos > totalBytes) pos = totalBytes;
    }
    return pos;
  };

  // Enqueue a DMA copy op into batchOpsParams, coalescing it with the previous op
  // when targeting the same rank with contiguous src/dst ranges (e.g., adjacent
  // sub-chunks sharing an ICN2 link) to reduce launch overhead and enlarge transfers.
  auto appendOpCoalesced = [&](int32_t target, void* src, void* dst, size_t size) {
    if (size == 0) return;
    if (batchOpsParams.numOps > 0) {
      size_t last = batchOpsParams.numOps - 1;
      if (batchOpsParams.targets[last] == target &&
          (uint8_t*)batchOpsParams.srcs[last] + batchOpsParams.sizes[last] == (uint8_t*)src &&
          (uint8_t*)batchOpsParams.dsts[last] + batchOpsParams.sizes[last] == (uint8_t*)dst) {
        batchOpsParams.sizes[last] += size;
        return;
      }
    }
    batchOpsParams.targets[batchOpsParams.numOps] = target;
    batchOpsParams.srcs[batchOpsParams.numOps] = src;
    batchOpsParams.dsts[batchOpsParams.numOps] = dst;
    batchOpsParams.sizes[batchOpsParams.numOps] = size;
    batchOpsParams.numOps++;
  };

  auto appendTreeSubChunk = [&](size_t s, uint8_t treeIdx, int32_t dstRank, uint8_t* srcBase) {
    size_t idx = s * numTrees + (size_t)treeIdx;
    size_t chunkStart = subChunkBoundary(idx);
    size_t chunkEnd = subChunkBoundary(idx + 1);
    size_t chunkBytes = chunkEnd - chunkStart;
    if (chunkBytes == 0) return;
    appendOpCoalesced(dstRank, (void*)(srcBase + chunkStart), (void*)(peerRecvBases[dstRank] + chunkStart), chunkBytes);
  };

  for (size_t step = 0; step < totalSteps; step++) {
    batchOpsParams.numOps = 0;

    // Fallback local D2D copy on root when reverse incoming links are unavailable for writeback.
    if (comm->rank == rootRank && outOfPlace && !useRxWriteback && step < numSlices) {
      size_t sliceStart = subChunkBoundary(step * numTrees);
      size_t sliceEnd = subChunkBoundary((step + 1) * numTrees);
      appendOpCoalesced(rootRank, (void*)(mySendBuff + sliceStart), (void*)(myRecvBuff + sliceStart), sliceEnd - sliceStart);
    }

    for (int i = 0; i < plan->numMyEdges; i++) {
      const struct treeEdge& edge = plan->myEdges[i];
      if (step + 1 < (size_t)edge.depth) continue;
      size_t s = step + 1 - (size_t)edge.depth;
      if (s >= numSlices) continue;
      appendTreeSubChunk(s, edge.treeIdx, edge.dstRank, comm->rank == rootRank ? mySendBuff : myRecvBuff);
    }

    // Out-of-place root copy via idle incoming ICN links at depth 2 (zero extra steps).
    if (useRxWriteback && plan->numMyRootWbEdges > 0 && step >= 1 && (step - 1) < numSlices) {
      size_t s = step - 1;
      for (int i = 0; i < plan->numMyRootWbEdges; i++) {
        appendTreeSubChunk(s, plan->myRootWbEdges[i].treeIdx, rootRank, myRecvBuff);
      }
    }

    if (batchOpsParams.numOps > 0) {
      NCCLCHECK(pcclCeLaunchBatchOpsMultiStream(comm, args, &batchOpsParams, stream));
    }
    NCCLCHECK(ncclMemOpSync(comm, args, stream));
  }

  return ncclSuccess;
}

ncclResult_t pcclCeDirectBroadcast(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  const size_t totalBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  const int rootRank = args->rootRank;
  struct rootPlans* rp = broadcastGetRootPlans(comm, rootRank);
  enum broadcastAlgo algo = BCAST_ALGO_DIRECT;
  NCCLCHECK(broadcastSelectAlgo(comm, rp, totalBytes, &algo));

  INFO(NCCL_TUNING, "CE Direct Broadcast rank %d ppuType %d root %d bytes %zu algo %d graph %d",
       comm->rank, (int)comm->ppuType, rootRank, totalBytes, (int)algo,
       (int)ncclCudaGraphValid(comm->planner.capturingGraph));

  // Ensure all ranks are ready before starting transfers
  NCCLCHECK(ncclMemOpSync(comm, args, stream));

  if (totalBytes == 0) {
    return ncclMemOpSync(comm, args, stream);
  }

  if (algo == BCAST_ALGO_SINGLE_TREE && rp && rp->singleTree.valid) {
    return broadcastRunTreePlan(comm, args, &rp->singleTree, 1, stream);
  }

  if (algo == BCAST_ALGO_MULTI_TREE && rp && rp->multiTree.valid) {
    const struct broadcastConfig* cfg = broadcastGetConfig(comm->ppuType, comm->nRanks);
    size_t equivBytes = cfg ? cfg->sliceEquivBytes : 2_MB;
    size_t numSlices = broadcastPipeSlices(totalBytes, rp->multiTree.maxDepth, equivBytes);
    return broadcastRunTreePlan(comm, args, &rp->multiTree, numSlices, stream);
  }

  if (comm->rank == rootRank) {
    ncclResult_t ret = ncclSuccess;
    void* stackSrcs[maxTreeRanks];
    void* stackDsts[maxTreeRanks];
    size_t stackSizes[maxTreeRanks];
    int32_t stackTargets[maxTreeRanks];
    const bool useStack = (comm->nRanks <= maxTreeRanks);
    struct ncclCeBatchOpsParams batchOpsParams = {};
    const size_t offset = myRecvBuff - (uint8_t*)args->recvWin->userPtr;
    if (useStack) {
      batchOpsParams.srcs = stackSrcs;
      batchOpsParams.dsts = stackDsts;
      batchOpsParams.sizes = stackSizes;
      batchOpsParams.targets = stackTargets;
    } else {
      NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);
    }

    if (mySendBuff != myRecvBuff) {
      batchOpsParams.targets[batchOpsParams.numOps] = rootRank;
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)myRecvBuff;
      batchOpsParams.sizes[batchOpsParams.numOps] = totalBytes;
      batchOpsParams.numOps++;
    }
    for (int r = 1; r < comm->nRanks; r++) {
      int dstRank = (rootRank + r) % comm->nRanks;
      void* peerDstPtr = nullptr;
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, dstRank, &peerDstPtr), ret, fail);
      batchOpsParams.targets[batchOpsParams.numOps] = dstRank;
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = peerDstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = totalBytes;
      batchOpsParams.numOps++;
    }
    NCCLCHECKGOTO(pcclCeLaunchBatchOpsMultiStream(comm, args, &batchOpsParams, stream), ret, fail);

  fail:
    if (!useStack) ncclCeFreeBatchOpsParams(&batchOpsParams);
    if (ret != ncclSuccess) return ret;
  }
  return ncclMemOpSync(comm, args, stream);
}

ncclResult_t pcclCeDirectAllGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  // Calculate the size of each rank's data chunk
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff + comm->rank * chunkBytes;
  void* peerRecvBuff;
  size_t offset;
  struct pcclCeDirectCollConfig* config = (struct pcclCeDirectCollConfig*)comm->ceCollConfigs;
  struct pcclCeAllGatherStrategy* strategy;
  // for unmatched topo OneStageStrategy and TwoStageStrategy are exactly the same.
  if (comm->nRanks != 8 || chunkBytes <= pcclParamCeAg2StageMinSize()) {
    strategy = config->agOneStageStrategy;
  } else {
    strategy = config->agTwoStageStrategy;
  }
  int* icnConnectedPeers = strategy->icnConnectedPeers;
  int peerNumStage1 = strategy->peerNumStage1;
  int peerNumStage2 = strategy->peerNumStage2;

  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);

  // Copy own data to receive buffer if operation is out-of-place
  if (myRecvBuff != mySendBuff) {
    batchOpsParams.targets[batchOpsParams.numOps] = comm->rank;
    batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
    batchOpsParams.dsts[batchOpsParams.numOps] = (void*)myRecvBuff;
    batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
    batchOpsParams.numOps++;
  }

  // Copy data to other ranks
  offset = myRecvBuff - (uint8_t*)args->recvWin->userPtr;

  for (int r = 0; r < peerNumStage1; r++) {
    int targetRank = icnConnectedPeers[r];
    NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, targetRank, &peerRecvBuff), ret, fail);
    batchOpsParams.targets[batchOpsParams.numOps] = targetRank;
    batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
    batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
    batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
    batchOpsParams.numOps++;
  }

  NCCLCHECKGOTO(pcclCeLaunchBatchOpsMultiStream(comm, args, &batchOpsParams, stream), ret, fail);
  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);

  if (peerNumStage2 > 0) {
    batchOpsParams.numOps = 0;
    int stage2Source = icnConnectedPeers[0];
    size_t firstPartBytes = chunkBytes;
    if (chunkBytes > pcclParamCeAg2StageOptMinSize()) firstPartBytes = (firstPartBytes * 3 / 4);
    offset = (uint8_t*)args->recvBuff + stage2Source * chunkBytes - (uint8_t*)args->recvWin->userPtr;
    for (int r = 0; r < peerNumStage2; r++) {
      int targetRank = icnConnectedPeers[r + 1];
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, targetRank, &peerRecvBuff), ret, fail);
      batchOpsParams.targets[batchOpsParams.numOps] = targetRank;
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)((uintptr_t)args->recvBuff + chunkBytes * stage2Source);
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
      batchOpsParams.sizes[batchOpsParams.numOps] = firstPartBytes;
      batchOpsParams.numOps++;
    }

    size_t secondPartBytes = chunkBytes - firstPartBytes;
    if (secondPartBytes > 0) {
      int targetRank = icnConnectedPeers[0];
      for (int r = 0; r < peerNumStage2; r++) {
        int srcRank = icnConnectedPeers[r + 1];
        offset = (uint8_t*)args->recvBuff + srcRank * chunkBytes - (uint8_t*)args->recvWin->userPtr;
        NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, targetRank, &peerRecvBuff), ret, fail);
        batchOpsParams.targets[batchOpsParams.numOps] = targetRank;
        batchOpsParams.srcs[batchOpsParams.numOps] = (void*)((uintptr_t)args->recvBuff + chunkBytes * srcRank + firstPartBytes);
        batchOpsParams.dsts[batchOpsParams.numOps] = (void*)((uintptr_t)peerRecvBuff + firstPartBytes);
        batchOpsParams.sizes[batchOpsParams.numOps] = secondPartBytes;
        batchOpsParams.numOps++;
      }
    }

    NCCLCHECKGOTO(pcclCeLaunchBatchOpsMultiStream(comm, args, &batchOpsParams, stream), ret, fail);
    NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);
  }

exit:
  NCCLCHECK(ncclCeFreeBatchOpsParams(&batchOpsParams));
  return ret;
fail:
  goto exit;
}

ncclResult_t pcclCeDirectAlltoAll(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  // Calculate the size of data each rank sends to every other rank
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  void* peerRecvBuff;
  size_t offset;

  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, (size_t)comm->nRanks * comm->nRanks), ret, fail);

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);

  // Copy data to other ranks: send data chunk for each destination rank
  for (int r = 0; r < comm->nRanks; r++) {
    int dstRank = (comm->rank + r) % comm->nRanks;
    uint8_t* srcPtr = mySendBuff + dstRank * chunkBytes;
    uint8_t* dstPtr = myRecvBuff + comm->rank * chunkBytes;

    if (dstRank == comm->rank) {
      // Local copy for own data
      batchOpsParams.targets[batchOpsParams.numOps] = dstRank;
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    } else {
      // Remote copy to other ranks: send to rank dstRank's receive buffer at position comm->rank
      offset = dstPtr - (uint8_t*)args->recvWin->userPtr;
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, dstRank, &peerRecvBuff), ret, fail);
      batchOpsParams.targets[batchOpsParams.numOps] = dstRank;
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  }

  // Launch the batch operations
  NCCLCHECKGOTO(pcclCeLaunchBatchOpsMultiStream(comm, args, &batchOpsParams, stream), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

ncclResult_t pcclCeDirectScatter(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  // Calculate the size of data root sends to each rank
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  int rootRank = args->rootRank;
  void* peerDstPtr;
  size_t offset;

  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);

  if (comm->rank == rootRank) {
    // Check if this is an in-place scatter operation
    bool isInPlace = (myRecvBuff == mySendBuff + comm->rank * chunkBytes);

    // Copy root's own data first if not in-place
    if (!isInPlace) {
      uint8_t* srcPtr = mySendBuff + comm->rank * chunkBytes;
      uint8_t* dstPtr = myRecvBuff;
      batchOpsParams.targets[batchOpsParams.numOps] = comm->rank;
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }

    // Root rank distributes data to other ranks
    for (int r = 1; r < comm->nRanks; r++) {
      int dstRank = (comm->rank + r) % comm->nRanks;
      uint8_t* srcPtr = mySendBuff + dstRank * chunkBytes;
      uint8_t* dstPtr = isInPlace ? srcPtr : myRecvBuff;

      offset = dstPtr - (uint8_t*)args->recvWin->userPtr;
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, dstRank, &peerDstPtr), ret, fail);
      batchOpsParams.targets[batchOpsParams.numOps] = dstRank;
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerDstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  }
  // Non-root ranks don't need to perform any copy operations

  // Launch the batch operations
  NCCLCHECKGOTO(pcclCeLaunchBatchOpsMultiStream(comm, args, &batchOpsParams, stream), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

ncclResult_t pcclCeDirectGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  // Calculate the size of data each rank sends to root
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  int rootRank = args->rootRank;
  void* peerRecvBuff;
  size_t offset;

  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, 1), ret, fail);

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);

  if (comm->rank == rootRank) {
    // Root rank copies its own data to the correct position in receive buffer
    uint8_t* dstPtr = myRecvBuff + comm->rank * chunkBytes;
    if (mySendBuff != dstPtr) {
      batchOpsParams.targets[batchOpsParams.numOps] = comm->rank;
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  } else {
    // Non-root ranks send their data to root's receive buffer
    uint8_t* rootRecvPtr = (uint8_t*)args->recvBuff + comm->rank * chunkBytes;
    offset = rootRecvPtr - (uint8_t*)args->recvWin->userPtr;
    NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, rootRank, &peerRecvBuff), ret, fail);
    batchOpsParams.targets[batchOpsParams.numOps] = rootRank;
    batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
    batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
    batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
    batchOpsParams.numOps++;
  }

  // Launch the batch operations
  NCCLCHECKGOTO(pcclCeLaunchBatchOpsMultiStream(comm, args, &batchOpsParams, stream), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}
