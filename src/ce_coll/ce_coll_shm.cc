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
#include "ce_coll.h"
#include "alloc.h"
#include "symmetric.h"
#include "utils.h"
#include "dev_runtime.h"
#include "cudawrap.h"
#include <algorithm>

PCCL_PARAM(CeShmMemOp, "CE_SHM_MEM_OP", 0);

// Exchange the exact mode in the existing init AllGather. The two
// non-kernel modes use different signal widths and cannot interoperate.
pcclCeShmMode pcclCeShmRequestedMode(ncclComm_t comm) {
  if (comm->icnRmtType != PCCL_ICNLINK_SWITCH || comm->ppuType != _ZW_M890P ||
      comm->nRanks < 2 || comm->nRanks > NCCL_MAX_LOCAL_RANKS) return ceShmKernel;
  switch (pcclParamCeShmMemOp()) {
    case ceShmWrite64: return ceShmWrite64;
    case ceShmMemcpy: return ceShmMemcpy;
    default: return ceShmKernel;
  }
}

// Copy the sequence number to each peer and wait on local slots.
// Captured graphs use a fixed signal value on every replay.
static ncclResult_t ceShmMemcpySync(ncclComm_t comm, hggcStream_t stream, pcclCeShmPhase phase) {
  auto& ce = comm->ceColl;
  const int n = comm->nRanks, self = comm->devrState.lsaSelf;
  const bool graph = ncclCudaGraphValid(comm->planner.capturingGraph);
  const size_t offset = ce.ceSyncSize + phase * n * sizeof(uint32_t);
  auto* slots = (uint32_t*)(ce.ceSyncBase + offset);
  auto* src = (uint32_t*)(ce.ceSyncBase + ce.ceSyncSize) + ceShmPhaseCount * n;
  uint32_t value = ceShmGraphValue;
  if (!graph) {
    // Keep 0 (empty) and 1 (graph) reserved across wrap. A separate
    // sequence per phase also covers infrequent forwarding barriers.
    auto& seq = ce.shmSeq[phase];
    if (++seq <= ceShmGraphValue) seq = ceShmGraphValue + 1;
    value = seq;
    HGCHECK(hgStreamWriteValue32(stream, (HGdeviceptr)src, value, HG_STREAM_WRITE_VALUE_DEFAULT));
  }
  for (int i = 1; i < n; ++i) {
    const int r = (self + i) % n;
    void* peer;
    NCCLCHECK(ncclDevrGetLsaRankPtr(comm, ce.ceSyncWin, offset + self * sizeof(uint32_t), r, &peer));
    HGGCCHECK(hggcMemcpyAsync(peer, src + graph, sizeof(uint32_t), hggcMemcpyDeviceToDevice, stream));
  }
  HGstreamBatchMemOpParams ops[2 * (NCCL_MAX_LOCAL_RANKS - 1)];
  int count = 0;
  for (int r = 0; r < n; ++r) {
    if (r == self) continue;
    auto& op = ops[count++].waitValue;
    op = {};
    op.operation = HG_STREAM_MEM_OP_WAIT_VALUE_32;
    op.address = (HGdeviceptr)&slots[r];
    op.value = value;
    op.flags = HG_STREAM_WAIT_VALUE_EQ;
  }
  if (graph) {
    for (int r = 0; r < n; ++r) {
      if (r == self) continue;
      auto& op = ops[count++].writeValue;
      op = {};
      op.operation = HG_STREAM_MEM_OP_WRITE_VALUE_32;
      op.address = (HGdeviceptr)&slots[r];
      op.value = 0;
      op.flags = HG_STREAM_WRITE_VALUE_DEFAULT;
    }
  }
  HGCHECK(hgStreamBatchMemOp(stream, count, ops, 0));
  return ncclSuccess;
}

static ncclResult_t ceShmWrite64Sync(ncclComm_t comm, hggcStream_t stream, pcclCeShmPhase phase) {
  const int n = comm->nRanks, self = comm->devrState.lsaSelf;
  const size_t offset = comm->ceColl.ceSyncSize + phase * n * sizeof(uint64_t);
  auto* slots = (uint64_t*)(comm->ceColl.ceSyncBase + offset);
  HGstreamBatchMemOpParams ops[3 * (NCCL_MAX_LOCAL_RANKS - 1)];
  int count = 0;
  // Publish after all preceding CE streams have joined this stream.
  // Each sender owns one 64-bit word on every other rank.
  for (int i = 1; i < n; ++i) {
    const int r = (self + i) % n;
    void* peer;
    NCCLCHECK(ncclDevrGetLsaRankPtr(comm, comm->ceColl.ceSyncWin, offset + self * sizeof(uint64_t), r, &peer));
    auto& op = ops[count++].writeValue;
    op = {};
    op.operation = HG_STREAM_MEM_OP_WRITE_VALUE_64;
    op.address = (HGdeviceptr)peer;
    op.value64 = 1;
    op.flags = HG_STREAM_WRITE_VALUE_DEFAULT;
  }
  const int writes = count;
  for (int r = 0; r < n; ++r) {
    if (r == self) continue;
    auto& op = ops[count++].waitValue;
    op = {};
    op.operation = HG_STREAM_MEM_OP_WAIT_VALUE_64;
    op.address = (HGdeviceptr)&slots[r];
    op.value64 = 1;
    op.flags = HG_STREAM_WAIT_VALUE_EQ;
  }
  for (int r = 0; r < n; ++r) {
    if (r == self) continue;
    auto& op = ops[count++].writeValue;
    op = {};
    op.operation = HG_STREAM_MEM_OP_WRITE_VALUE_64;
    op.address = (HGdeviceptr)&slots[r];
    op.value64 = 0;
    op.flags = HG_STREAM_WRITE_VALUE_DEFAULT;
  }
  // Submit remote writes separately from local waits and resets.
  // A single batch in the 32-bit prototype left stale data on graph replay.
  HGCHECK(hgStreamBatchMemOp(stream, writes, ops, 0));
  HGCHECK(hgStreamBatchMemOp(stream, count - writes, ops + writes, 0));
  return ncclSuccess;
}

// Fixed ready/complete slots and a dedicated Broadcast forwarding slot
// keep graph replay independent of host parity. The intervening barrier
// acknowledges each consumer's previous wait/reset before reuse.
static ncclResult_t ceShmSync(ncclComm_t comm, ncclCeCollArgs* args, hggcStream_t stream, pcclCeShmPhase phase) {
  if (comm->ceColl.shmMode == ceShmKernel) return ncclMemOpSync(comm, args, stream);
  void* handle = nullptr;
  NCCLCHECK(ncclProfilerStartCeSyncEvent(comm, args, stream, &handle));
  // Never switch protocols after submission, even on a driver error.
  ncclResult_t ret = comm->ceColl.shmMode == ceShmMemcpy ? ceShmMemcpySync(comm, stream, phase)
                                                       : ceShmWrite64Sync(comm, stream, phase);
  ncclProfilerStopCeSyncEvent(comm, handle, stream);
  return ret;
}

ncclResult_t pcclCeShmInitConfigs(ncclComm_t comm) {
  comm->ceCollConfigs = nullptr;
  return ncclSuccess;
}

ncclResult_t pcclCeShmFreeConfigs(ncclComm_t comm) {
  comm->ceCollConfigs = nullptr;
  return ncclSuccess;
}

// CE broadcast algorithm selection table for SHM platforms.
static const struct pcclCeBroadcastConfig ceShmBroadcastConfigs[] = {
// ppuType,     nRanks, scatterAgMinBytes
  { _ZW_M890P,   4,     4_MB },
  { _ZW_M890P,   8,     8_MB },
};

static const int ceShmBroadcastConfigsCount = sizeof(ceShmBroadcastConfigs) / sizeof(ceShmBroadcastConfigs[0]);

static enum pcclCeBroadcastAlgo pcclCeShmBroadcastSelectAlgo(PPU_TYPE ppuType, int nRanks, size_t totalBytes) {
  if (totalBytes == 0 || nRanks <= 2) return PCCL_CE_BCAST_ALGO_DIRECT;
  int64_t overrideAlgo = pcclParamCeBroadcastAlgo();
  if (overrideAlgo == PCCL_CE_BCAST_ALGO_DIRECT) return PCCL_CE_BCAST_ALGO_DIRECT;
  if (overrideAlgo == PCCL_CE_BCAST_ALGO_SCATTER_ALLGATHER) return PCCL_CE_BCAST_ALGO_SCATTER_ALLGATHER;

  int64_t overrideMinSize = pcclParamCeBroadcastScatterAgMinSize();
  if (overrideMinSize >= 0) {
    return (totalBytes >= static_cast<size_t>(overrideMinSize))
        ? PCCL_CE_BCAST_ALGO_SCATTER_ALLGATHER : PCCL_CE_BCAST_ALGO_DIRECT;
  }

  for (int i = 0; i < ceShmBroadcastConfigsCount; i++) {
    if (ceShmBroadcastConfigs[i].ppuType == ppuType && ceShmBroadcastConfigs[i].nRanks == nRanks) {
      return (totalBytes >= ceShmBroadcastConfigs[i].scatterAgMinBytes)
          ? PCCL_CE_BCAST_ALGO_SCATTER_ALLGATHER : PCCL_CE_BCAST_ALGO_DIRECT;
    }
  }
  return PCCL_CE_BCAST_ALGO_DIRECT;
}

ncclResult_t pcclCeShmBroadcast(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  const size_t totalBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  int rootRank = args->rootRank;
  void* peerDstPtr;
  size_t offset;
  enum pcclCeBroadcastAlgo algo = pcclCeShmBroadcastSelectAlgo(comm->ppuType, comm->nRanks, totalBytes);

  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);

  INFO(NCCL_TUNING, "CE SHM Broadcast rank %d ppuType %d root %d bytes %zu algo %d graph %d",
       comm->rank, (int)comm->ppuType, rootRank, totalBytes, (int)algo,
       (int)ncclCudaGraphValid(comm->planner.capturingGraph));

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ceShmSync(comm, args, stream, ceShmReady), ret, fail);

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
      NCCLCHECKGOTO(pcclCeLaunchBatchOpsImpl(comm, args, &batchOpsParams, stream), ret, fail);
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
        NCCLCHECKGOTO(pcclCeLaunchBatchOpsImpl(comm, args, &batchOpsParams, stream), ret, fail);
      }
    }

    // Ensure Stage 1 Scatter completes before Stage 2 AllGather
    NCCLCHECKGOTO(ceShmSync(comm, args, stream, ceShmForward), ret, fail);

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
      NCCLCHECKGOTO(pcclCeLaunchBatchOpsImpl(comm, args, &batchOpsParams, stream), ret, fail);
    }
  }

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ceShmSync(comm, args, stream, ceShmComplete), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

ncclResult_t pcclCeShmAllGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  // Calculate the size of each rank's data chunk
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff + comm->rank * chunkBytes;
  void* peerRecvBuff;
  size_t offset;

  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ceShmSync(comm, args, stream, ceShmReady), ret, fail);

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
  for (int r = 1; r < comm->nRanks; r++) {
    int targetRank = (comm->rank + r) % comm->nRanks;
    NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, targetRank, &peerRecvBuff), ret, fail);
    batchOpsParams.targets[batchOpsParams.numOps] = targetRank;
    batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
    batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
    batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
    batchOpsParams.numOps++;
  }

  NCCLCHECKGOTO(pcclCeLaunchBatchOpsImpl(comm, args, &batchOpsParams, stream), ret, fail);
  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ceShmSync(comm, args, stream, ceShmComplete), ret, fail);

exit:
  NCCLCHECK(ncclCeFreeBatchOpsParams(&batchOpsParams));
  return ret;
fail:
  goto exit;
}

ncclResult_t pcclCeShmAlltoAll(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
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
  NCCLCHECKGOTO(ceShmSync(comm, args, stream, ceShmReady), ret, fail);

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
  NCCLCHECKGOTO(pcclCeLaunchBatchOpsImpl(comm, args, &batchOpsParams, stream), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ceShmSync(comm, args, stream, ceShmComplete), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

ncclResult_t pcclCeShmScatter(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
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
  NCCLCHECKGOTO(ceShmSync(comm, args, stream, ceShmReady), ret, fail);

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
  NCCLCHECKGOTO(pcclCeLaunchBatchOpsImpl(comm, args, &batchOpsParams, stream), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ceShmSync(comm, args, stream, ceShmComplete), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

ncclResult_t pcclCeShmGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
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
  NCCLCHECKGOTO(ceShmSync(comm, args, stream, ceShmReady), ret, fail);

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
  NCCLCHECKGOTO(pcclCeLaunchBatchOpsImpl(comm, args, &batchOpsParams, stream), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ceShmSync(comm, args, stream, ceShmComplete), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}
