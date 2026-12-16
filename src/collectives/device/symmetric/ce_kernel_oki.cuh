/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef __CE_KERNEL_OKI_CUH_
#define __CE_KERNEL_OKI_CUH_

#include "symmetric.h"
#include "devcomm.h"
#include "symmetric/kernel.cuh"
#include "ce_coll.h"
#include "utils.h"
#include "lt_oki.h"
#include "lt_oki_device.cuh"
#include "ce_coll_oki.h"
#include "symmetric/oki_utils.cuh"

// Group 0 is local D2D; remote ops share ICN groups, with peers encoded in destination addresses.
static __device__ __inline__ int okiOpToQpGroup(int opId, int numQpGroups) {
  if (opId == 0) return 0;
  int numRemoteGroups = numQpGroups - 1;
  return 1 + (opId - 1) % numRemoteGroups;
}

// Clamp slices to nElts, matching the host partition without overrunning partial ranks.
struct okiReduceSlice {
  int64_t offsetElts;
  int64_t elts;
};

static __device__ __inline__ okiReduceSlice okiReduceSliceOf(uint64_t nElts, int64_t chunkElts, int rank) {
  int64_t total = (int64_t)nElts;
  int64_t off = (int64_t)rank * chunkElts;
  if (off > total) off = total;
  int64_t elts = total - off;
  if (elts > chunkElts) elts = chunkElts;
  if (elts < 0) elts = 0;
  okiReduceSlice s;
  s.offsetElts = off;
  s.elts = elts;
  return s;
}

// Kernel-side fence wait, used by the AR cmd path instead of a wait-fence WQE: a WQE that
// polls occupies the DMA ring for as long as it waits, so nothing else queued behind it can
// run. Every address waited on lives in this rank's own memory -- the peers' reduce blocks
// remote-write the tail slots -- so this is a local load loop.
static __device__ __inline__ void okiWaitFence(volatile uint64_t* addr, uint64_t value) {
  const uint32_t pauseClocks = 100;  // ~125ns, keeps the poll off the memory pipe
  // Use a signed delta for wraparound-safe fence comparison.
  while ((int64_t)(volatileLoadU64(addr) - value) < 0) {
    asm volatile("ppu.nanosleep.u32 %0;" :: "r"(pauseClocks));
  }
}

// Match the copy writer's per-die payload and optional ICN fence count.
template<int DIE_NUM>
static __device__ __inline__ uint32_t okiChunkCopyWqeCount(size_t size, int die, bool local, bool withIcnFence) {
  if (size == 0) return 0;
  ssize_t bytes = okiLaneBytes<DIE_NUM>(size, die);
  if (bytes <= 0) return 0;
  return calcDmaSegmentCount(bytes) + ((!local && withIcnFence) ? 1u : 0u);
}

// Queue owners publish their WQEs before lane 0 rings the posted queues.
static __device__ __inline__ void okiReduceRingDoorbells(
    ltOkiQP_t* qps, int laneId, uint32_t owners, uint32_t posted) {
  __syncwarp(owners);
  if (laneId == 0) {
    while (posted != 0) {
      int lane = __ffs(posted) - 1;
      ltOkiRingDB(qps[lane]);
      posted &= posted - 1;
    }
  }
  __syncwarp(owners);
}

// Only queue owners enter the DMA loop; CTA barriers belong to the caller.
template<int DIE_NUM, int NRANKS>
static __device__ __inline__ void okiReduceDmaCmd(const struct pcclCeOkiReduceArgs& args) {
  static_assert(pcclCeReduceMaxThreads / WARP_SIZE * pcclCeOkiQueuesPerWarp >= NRANKS * DIE_NUM,
                "The command CTA needs one lane per queue");
  ltOkiQP_t* qps = args.qps;
  void* sendBuff = args.sendBuff;
  uint8_t* myRecvBuff = args.myRecvBuff;
  uint8_t* rank0RecvBuff = args.rank0RecvBuff;
  uint8_t* rank0StaBuff = args.rank0StaBuff;
  int myRank = (int)args.myRank;
  uint64_t nElts = args.nElts;
  int eltSize = args.eltSize;
  int loopCnt = (int)args.loopCnt;
  uint64_t* rank0RemoteFenceAddrs = args.rank0RemoteFenceAddrs;
  auto* sync = (struct ncclCeGridSyncMem*)args.gridSyncPtr;
  uint64_t okiBaseStep = sync->okiStep + 1;
  uint64_t* tailPtr = args.tailPtr;
  uint64_t* headPtr = args.headPtr;
  uint64_t ceReduceStepBase = sync->reduceStep;
  int stride4G = (int)args.stride4G;
  bool broadcast = args.broadcast != 0;

  int tid = threadIdx.x;
  int wid = tid / WARP_SIZE;
  int laneId = tid % WARP_SIZE;

  // One lane per (rank, die). The first DIE_NUM queues are local D2D.
  int firstQid = wid * pcclCeOkiQueuesPerWarp;
  int qid = firstQid + laneId;
  bool owner = laneId < pcclCeOkiQueuesPerWarp && qid < NRANKS * DIE_NUM;
  uint32_t owners = __ballot_sync(~0u, owner);
  if (!owner) return;

  int targetRank = (myRank + qid / DIE_NUM) % NRANKS;
  int die = qid % DIE_NUM;
  bool local = qid < DIE_NUM;

  int64_t chunkElts = args.chunkElts;
  okiReduceSlice target = okiReduceSliceOf(nElts, chunkElts, targetRank);
  int64_t targetRankElts = target.elts;
  int64_t rankOffset = target.offsetElts * eltSize;

  ltOkiQP_t qp = qps[qid];
  volatile uint64_t* cqAddr = ltOkiQPGetCQ(qp);

  uint64_t waitValue = ceReduceStepBase + 1 - pcclCeReduceMaxSect;
  uint64_t postValue = ceReduceStepBase + 1;
  int64_t splitElts = pcclCeReduceChunkSize / eltSize;
  bool waitAllTails = loopCnt > pcclCeOkiWaitAllTailsInterval;

  // Advance DMA completion, slot consumption and slot publication epochs together.

  for (int iter=0; iter < loopCnt; iter++) {
    uint32_t sect = iter % 2;
    int64_t remainingElts = targetRankElts - iter * splitElts;
    int64_t perChunkSize = 0;

    if (remainingElts > splitElts) perChunkSize = pcclCeReduceChunkSize;
    else perChunkSize = remainingElts * eltSize;

    uint8_t* mySendBuff = (uint8_t*)sendBuff + rankOffset + iter * splitElts * eltSize;

    uint8_t* peerStaBuff = (uint8_t*)add4G((uint8_t*)rank0StaBuff, targetRank * stride4G);
    uint8_t* peerStaDst = peerStaBuff + myRank * pcclSymMidBufferPerRank + sect * splitElts * eltSize;

    size_t size = perChunkSize > 0 ? perChunkSize : 0;

    // Publish the head fence even when this die has no payload.
    uint64_t* headSlot = headPtr + targetRank * PCCL_CE_MAX_DIE_NUM + die;
    uint64_t* remoteFenceAddr = (uint64_t*)add4G((uint8_t*)rank0RemoteFenceAddrs, targetRank * stride4G) + myRank * PCCL_CE_MAX_DIE_NUM + die;

    uint32_t wqeNeeded = okiChunkCopyWqeCount<DIE_NUM>(size, die, local, /*withIcnFence=*/true) + 1;
    uint32_t skip;
    uint32_t wqeBase = ltOkiReserveWqeSlots(qp, wqeNeeded, skip);
    okiWriteCopyWqe<DIE_NUM>(die, qp, size, mySendBuff, peerStaDst, local, /*withIcnFence=*/true, remoteFenceAddr, okiBaseStep);
    ltOkiQPWriteFenceWqe(qp, (uint64_t)headSlot, postValue, die, true);

    // Periodically wait for every peer to limit pipeline drift.
    bool fullSync = waitAllTails && (iter % pcclCeOkiWaitAllTailsInterval) == 0;

    if (fullSync) {
      for (int peer = 0; peer < NRANKS; peer++) {
        okiWaitFence((volatile uint64_t*)(tailPtr + peer * PCCL_CE_MAX_DIE_NUM + die), waitValue);
      }
    } else {
      okiWaitFence((volatile uint64_t*)(tailPtr + targetRank * PCCL_CE_MAX_DIE_NUM + die), waitValue);
    }

    ltOkiPostSend(qp, wqeBase, wqeNeeded);
    okiReduceRingDoorbells(qps + firstQid, laneId, owners, owners);

    okiBaseStep += 1;
    waitValue++;
    postValue++;
  }

  {
    // AllReduce broadcasts the reduced slice; both collectives close the CQ at base + loopCnt + 1.
    uint64_t expectedTail = ceReduceStepBase + loopCnt;
    uint32_t preCount = 1;
    int64_t preElts = (broadcast && loopCnt > 1) ? preCount * pcclCeReduceChunkSize / eltSize : 0;
    int64_t myRankElts = okiReduceSliceOf(nElts, chunkElts, myRank).elts;
    if (preElts > myRankElts) preElts = myRankElts;
    int64_t restElts = myRankElts - preElts;
    int64_t preBytes = preElts * eltSize;

    if (broadcast && loopCnt > 1) {
      // Pre-launch one segment before waiting on the final tail, so it overlaps the last
      // reduce chunk.
      okiWaitFence((volatile uint64_t*)(tailPtr + myRank * PCCL_CE_MAX_DIE_NUM + die), expectedTail - 1);

      size_t size = (!local && preElts > 0) ? preElts * eltSize : 0;
      uint32_t wqeNeeded = okiChunkCopyWqeCount<DIE_NUM>(size, die, local, /*withIcnFence=*/false);
      uint32_t posted = __ballot_sync(owners, wqeNeeded != 0);
      if (wqeNeeded != 0) {
        uint8_t* peerDst = (uint8_t*)add4G((uint8_t*)rank0RecvBuff, targetRank * stride4G);
        uint32_t skip;
        uint32_t wqeBase = ltOkiReserveWqeSlots(qp, wqeNeeded, skip);
        okiWriteCopyWqe<DIE_NUM>(die, qp, size, myRecvBuff, peerDst, local, /*withIcnFence=*/false);
        ltOkiPostSend(qp, wqeBase, wqeNeeded);
      }
      okiReduceRingDoorbells(qps + firstQid, laneId, owners, posted);
    }

    {
      okiWaitFence((volatile uint64_t*)(tailPtr + myRank * PCCL_CE_MAX_DIE_NUM + die), expectedTail);

      uint64_t* remoteFenceAddr = (uint64_t*)add4G((uint8_t*)rank0RemoteFenceAddrs, targetRank * stride4G) + myRank * PCCL_CE_MAX_DIE_NUM + die;
      uint8_t* peerDst = (uint8_t*)add4G((uint8_t*)rank0RecvBuff, targetRank * stride4G) + preBytes;
      uint8_t* src = myRecvBuff + preBytes;

      size_t size = (broadcast && !local && restElts > 0) ? restElts * eltSize : 0;
      uint32_t wqeNeeded = okiChunkCopyWqeCount<DIE_NUM>(size, die, local, /*withIcnFence=*/true) + 1;  // + closing CQ fence
      uint32_t skip;
      uint32_t wqeBase = ltOkiReserveWqeSlots(qp, wqeNeeded, skip);
      okiWriteCopyWqe<DIE_NUM>(die, qp, size, src, peerDst, local, /*withIcnFence=*/true, remoteFenceAddr, okiBaseStep);
      ltOkiQPWriteFenceWqe(qp, (uint64_t)cqAddr, okiBaseStep, die, true);

      ltOkiPostSend(qp, wqeBase, wqeNeeded);
      okiReduceRingDoorbells(qps + firstQid, laneId, owners, owners);
    }

    // The closing CQ fence covers every earlier WQE.
    ltOkiPollCQ((uint64_t*)cqAddr, okiBaseStep);
  }
}

// okiMemcpyBatchAsync: submits batched DMA after the caller-stream entry barrier.
//
// Parallel decomposition: one warp per QP group, one lane per die within the group.
// A warp owns its queues exclusively and walks every op assigned to its group, so
// ltOkiReserveWqeSlots is never contended and the trailing CQ fence is genuinely the
// last WQE on the ring. Sharing a ring between warps would break both properties.
//
// Each queue receives its copies and optional ICN fences followed by one CQ fence.
// The next kernel polls that fence before advancing the shared device epoch.
template<int DIE_NUM>
__global__ void okiMemcpyBatchAsync(
    struct ncclCeCollKernelLaunchArgs args, // use struct to prevent compiler opt array to pointer.
    ltOkiQP_t* qps,
    uint64_t* stepDev,
    int myRank,
    int stride4G,
    int numQpGroups
) {
  assert(gridDim.x == 1);
  int tid = threadIdx.x;
  int group = tid / WARP_SIZE;     // warp index = QP group
  int laneId = tid % WARP_SIZE;    // lane index within warp = die index (0 to DIE_NUM-1)
  bool worker = (group < numQpGroups) && (laneId < DIE_NUM);

  if (worker) {
    int qid = okiQpGroupToQid(group, laneId, DIE_NUM);
    ltOkiQP_t qp = qps[qid];
    volatile uint64_t* cqAddr = ltOkiQPGetCQ(qp);  // completion queue address
    uint64_t finalStep = *stepDev + 1;

    uint32_t wqeNeeded = 0;
    int myOpCount = 0;
    for (int opId = 0; opId < args.nOps; opId++) {
      if (okiOpToQpGroup(opId, numQpGroups) != group) continue;
      if (args.sizes[opId] == 0) continue;
      wqeNeeded += okiChunkCopyWqeCount<DIE_NUM>(
          args.sizes[opId], laneId, args.targets[opId] == myRank, /*withIcnFence=*/true);
      myOpCount++;
    }

    if (myOpCount > 0) {
      wqeNeeded += 1;  // tail CQ fence, including a die with no payload
      uint32_t skip;
      uint32_t wqeBase = ltOkiReserveWqeSlots(qp, wqeNeeded, skip);

      // Issue every op assigned to this group, in a deterministic order.
      for (int opId = 0; opId < args.nOps; opId++) {
        if (okiOpToQpGroup(opId, numQpGroups) != group) continue;
        size_t size = args.sizes[opId];
        if (size == 0) continue;
        int targetRank = args.targets[opId];
        // Fence slots are per (target rank, source rank, die), independent of QP folding.
        uint64_t* remoteFenceAddr = (uint64_t*)add4G((uint8_t*)args.rank0RemoteFenceAddrs, targetRank * stride4G) + myRank * PCCL_CE_MAX_DIE_NUM + laneId;
        okiWriteCopyWqe<DIE_NUM>(laneId, qp, size, (uint8_t*)args.srcs[opId], (uint8_t*)args.dsts[opId], /*local=*/targetRank == myRank, /*withIcnFence=*/true, remoteFenceAddr, finalStep);
      }

      ltOkiQPWriteFenceWqe(qp, (uint64_t)cqAddr, finalStep, laneId, true);

      ltOkiPostSend(qp, wqeBase, wqeNeeded);
    }
  }

  __syncthreads();
  // Ring the doorbell once per queue in this group (one thread per group).
  if (group < numQpGroups && laneId == 0) {
    bool hasWork = false;
    for (int opId = 0; opId < args.nOps; opId++) {
      if (okiOpToQpGroup(opId, numQpGroups) == group && args.sizes[opId] > 0) { hasWork = true; break; }
    }
    if (hasWork) {
      #pragma unroll
      for (int ii = 0; ii < DIE_NUM; ii++) {
        ltOkiQP_t qp = qps[okiQpGroupToQid(group, ii, DIE_NUM)];
        ltOkiRingDB(qp);  // ring doorbell to kick off the DMA engine
      }
    }
  }
  // Ring all doorbells before any CQ wait; idle threads must participate.
  __syncthreads();
}

// okiBatchSynchronize: polls completion queue to ensure all DMA operations have finished.
// Called after okiMemcpyBatchAsync to guarantee all prior transfers are complete.
//
// Mirrors the submit kernel's decomposition: one warp per QP group, one lane per die.
// Because the submit kernel writes exactly one CQ fence at the tail of each queue, a
// single poll per queue covers every op multiplexed onto it.
template<int DIE_NUM>
__global__ void okiBatchSynchronize(
    struct ncclCeCollKernelLaunchArgs args, // use struct to prevent compiler opt array to pointer.
    ltOkiQP_t* qps,
    int myRank,
    uint64_t* stepDev,
    int numQpGroups
) {
  uint64_t pollValue = *stepDev + 1;
  int tid = threadIdx.x;
  int group = tid / WARP_SIZE;
  int laneId = tid % WARP_SIZE;
  if (group < numQpGroups && laneId < DIE_NUM) {
    // Match submission: even a die with no payload receives the group's CQ fence.
    bool hasWork = false;
    for (int opId = 0; opId < args.nOps; opId++) {
      if (okiOpToQpGroup(opId, numQpGroups) == group && args.sizes[opId] > 0) {
        hasWork = true;
        break;
      }
    }
    if (hasWork) {
      ltOkiQP_t qp = qps[okiQpGroupToQid(group, laneId, DIE_NUM)];
      ltOkiPollCQ(ltOkiQPGetCQ(qp), pollValue);
    }
  }
  // Idle lanes must join: no old-epoch reader or pending CQ may outlive advancement.
  __syncthreads();
  if (tid == 0) *stepDev = pollValue;
}

template
__global__ void okiMemcpyBatchAsync<1>(
    struct ncclCeCollKernelLaunchArgs args,
    ltOkiQP_t* qps,
    uint64_t* stepDev,
    int myRank,
    int stride4G,
    int numQpGroups
);
template
__global__ void okiMemcpyBatchAsync<2>(
    struct ncclCeCollKernelLaunchArgs args,
    ltOkiQP_t* qps,
    uint64_t* stepDev,
    int myRank,
    int stride4G,
    int numQpGroups
);

template
__global__ void okiBatchSynchronize<1>(
    struct ncclCeCollKernelLaunchArgs args, // use struct to prevent compiler opt array to pointer.
    ltOkiQP_t* qps,
    int myRank,
    uint64_t* stepDev,
    int numQpGroups
);

template
__global__ void okiBatchSynchronize<2>(
    struct ncclCeCollKernelLaunchArgs args, // use struct to prevent compiler opt array to pointer.
    ltOkiQP_t* qps,
    int myRank,
    uint64_t* stepDev,
    int numQpGroups
);

#endif
