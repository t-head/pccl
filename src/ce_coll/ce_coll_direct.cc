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
#include <algorithm>

PCCL_PARAM(CeAg2StageMinSize, "CE_AG_2STAGE_MIN_SIZE", 0);
PCCL_PARAM(CeAg2StageOptMinSize, "CE_AG_2STAGE_OPT_MIN_SIZE", 0);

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
  int* topoArray = nullptr;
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
  if (comm->topo->nodes[NVS].count == 0 && isCeAllGatherTwoStageSupported(comm->ppuType)) {
    NCCLCHECKGOTO(ncclCalloc(&topoArray, (size_t)comm->nRanks * comm->nRanks), ret, fail);
    NCCLCHECKGOTO(pcclFillPPUTopoArray(topoArray, comm), ret, fail);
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
    NCCLCHECKGOTO(ncclFree(topoArray), ret, fail);
  }

  return ret;
fail:
  NCCLCHECKIGNORE(ncclFree(topoArray), ret);
  if (config != nullptr) {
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
  NCCLCHECK(ncclFree(config->agTwoStageStrategy));
  NCCLCHECK(ncclFree(config->agOneStageStrategy));
  NCCLCHECK(ncclFree(config));
  comm->ceCollConfigs = nullptr;
  return ncclSuccess;
}

// CE broadcast algorithm selection table for direct-connect platforms.
static const struct pcclCeBroadcastConfig ceDirectBroadcastConfigs[] = {
// ppuType,     nRanks, scatterAgMinBytes
  { _ZW_M890L,   4,     4_MB },
  { _ZW_M890L,   8,     8_MB },
  { _PPU_ZW810E, 4,     1_MB },
  { _PPU_ZW810E, 8,     2_MB },
};
static const int ceDirectBroadcastConfigsCount = sizeof(ceDirectBroadcastConfigs) / sizeof(ceDirectBroadcastConfigs[0]);

static enum pcclCeBroadcastAlgo pcclCeDirectBroadcastSelectAlgo(PPU_TYPE ppuType, int nRanks, size_t totalBytes) {
  if (totalBytes == 0 || nRanks <= 2) return PCCL_CE_BCAST_ALGO_DIRECT;
  int64_t overrideAlgo = pcclParamCeBroadcastAlgo();
  if (overrideAlgo == PCCL_CE_BCAST_ALGO_DIRECT) return PCCL_CE_BCAST_ALGO_DIRECT;
  if (overrideAlgo == PCCL_CE_BCAST_ALGO_SCATTER_ALLGATHER) return PCCL_CE_BCAST_ALGO_SCATTER_ALLGATHER;

  int64_t overrideMinSize = pcclParamCeBroadcastScatterAgMinSize();
  if (overrideMinSize >= 0) {
    return (totalBytes >= static_cast<size_t>(overrideMinSize))
        ? PCCL_CE_BCAST_ALGO_SCATTER_ALLGATHER : PCCL_CE_BCAST_ALGO_DIRECT;
  }

  for (int i = 0; i < ceDirectBroadcastConfigsCount; i++) {
    if (ceDirectBroadcastConfigs[i].ppuType == ppuType && ceDirectBroadcastConfigs[i].nRanks == nRanks) {
      return (totalBytes >= ceDirectBroadcastConfigs[i].scatterAgMinBytes)
          ? PCCL_CE_BCAST_ALGO_SCATTER_ALLGATHER : PCCL_CE_BCAST_ALGO_DIRECT;
    }
  }
  return PCCL_CE_BCAST_ALGO_DIRECT;
}

ncclResult_t pcclCeDirectBroadcast(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  const size_t totalBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  int rootRank = args->rootRank;
  void* peerDstPtr;
  size_t offset;
  enum pcclCeBroadcastAlgo algo = pcclCeDirectBroadcastSelectAlgo(comm->ppuType, comm->nRanks, totalBytes);

  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);

  INFO(NCCL_TUNING, "CE Direct Broadcast rank %d ppuType %d root %d bytes %zu algo %d graph %d",
       comm->rank, (int)comm->ppuType, rootRank, totalBytes, (int)algo,
       (int)ncclCudaGraphValid(comm->planner.capturingGraph));

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);

  if (totalBytes != 0 && algo == PCCL_CE_BCAST_ALGO_DIRECT) {
    if (comm->rank == rootRank) {
      if (mySendBuff != myRecvBuff) {
        batchOpsParams.targets[batchOpsParams.numOps] = rootRank;
        batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
        batchOpsParams.dsts[batchOpsParams.numOps] = (void*)myRecvBuff;
        batchOpsParams.sizes[batchOpsParams.numOps] = totalBytes;
        batchOpsParams.numOps++;
      }

      offset = myRecvBuff - (uint8_t*)args->recvWin->userPtr;
      for (int r = 1; r < comm->nRanks; r++) {
        int dstRank = (rootRank + r) % comm->nRanks;
        NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, dstRank, &peerDstPtr), ret, fail);
        batchOpsParams.targets[batchOpsParams.numOps] = dstRank;
        batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
        batchOpsParams.dsts[batchOpsParams.numOps] = peerDstPtr;
        batchOpsParams.sizes[batchOpsParams.numOps] = totalBytes;
        batchOpsParams.numOps++;
      }
      NCCLCHECKGOTO(pcclCeLaunchBatchOpsMultiStream(comm, args, &batchOpsParams, stream), ret, fail);
    }
  } else if (totalBytes != 0) {
    size_t chunkStride = totalBytes >= (size_t)comm->nRanks * 512
        ? ROUNDUP(DIVUP(totalBytes, (size_t)comm->nRanks), 512)
        : DIVUP(totalBytes, (size_t)comm->nRanks);

    // Stage 1: Scatter root's buffer into 1/N chunks across all ranks
    if (comm->rank == rootRank) {
      for (int r = 0; r < comm->nRanks; r++) {
        int dstRank = (rootRank + r) % comm->nRanks;
        size_t chunkStart = std::min((size_t)dstRank * chunkStride, totalBytes);
        size_t chunkEnd = std::min(chunkStart + chunkStride, totalBytes);
        size_t chunkBytes = chunkEnd - chunkStart;
        if (chunkBytes == 0) continue;

        if (dstRank == rootRank) {
          if (mySendBuff != myRecvBuff) {
            batchOpsParams.targets[batchOpsParams.numOps] = rootRank;
            batchOpsParams.srcs[batchOpsParams.numOps] = (void*)(mySendBuff + chunkStart);
            batchOpsParams.dsts[batchOpsParams.numOps] = (void*)(myRecvBuff + chunkStart);
            batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
            batchOpsParams.numOps++;
          }
        } else {
          offset = (myRecvBuff + chunkStart) - (uint8_t*)args->recvWin->userPtr;
          NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, dstRank, &peerDstPtr), ret, fail);
          batchOpsParams.targets[batchOpsParams.numOps] = dstRank;
          batchOpsParams.srcs[batchOpsParams.numOps] = (void*)(mySendBuff + chunkStart);
          batchOpsParams.dsts[batchOpsParams.numOps] = peerDstPtr;
          batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
          batchOpsParams.numOps++;
        }
      }
      if (batchOpsParams.numOps > 0) {
        NCCLCHECKGOTO(pcclCeLaunchBatchOpsMultiStream(comm, args, &batchOpsParams, stream), ret, fail);
      }
    }

    // Ensure Stage 1 Scatter completes before Stage 2 AllGather
    NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);

    // Stage 2: AllGather each rank's 1/N chunk to all other ranks
    size_t myStart = std::min((size_t)comm->rank * chunkStride, totalBytes);
    size_t myEnd = std::min(myStart + chunkStride, totalBytes);
    size_t myChunkBytes = myEnd - myStart;
    if (myChunkBytes != 0) {
      batchOpsParams.numOps = 0;
      uint8_t* srcPtr = myRecvBuff + myStart;
      offset = srcPtr - (uint8_t*)args->recvWin->userPtr;
      for (int r = 1; r < comm->nRanks; r++) {
        int dstRank = (comm->rank + r) % comm->nRanks;
        NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, dstRank, &peerDstPtr), ret, fail);
        batchOpsParams.targets[batchOpsParams.numOps] = dstRank;
        batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
        batchOpsParams.dsts[batchOpsParams.numOps] = peerDstPtr;
        batchOpsParams.sizes[batchOpsParams.numOps] = myChunkBytes;
        batchOpsParams.numOps++;
      }
      NCCLCHECKGOTO(pcclCeLaunchBatchOpsMultiStream(comm, args, &batchOpsParams, stream), ret, fail);
    }
  }

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, args, stream), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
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
