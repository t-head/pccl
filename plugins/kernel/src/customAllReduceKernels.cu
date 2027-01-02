//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#include <algorithm>
#include <cstdio>
#include "pccl/ext_kernel_utils.h"
#include "pccl/ext_kernel_launch.h"
#include "customAllReduceKernels.h"
#include "customKernels.h"
#include "customDeviceUtils.h"
#include "customDeviceUtils.cuh"

/*#define DEBUG_CUSTOM_ALL_REDUCE 1*/

template<typename T, int NRANKS, int DIRECT_OUT>
__inline__ __device__ void reduce(volatile T* myBuff, volatile T* dstPtr, int32_t myRank, int32_t eltsPerRank, int32_t Npack, int32_t warpGroupSize, int32_t exElts, int32_t w, int32_t laneId) {
  static constexpr int PACKED_ELTS_PER_THREAD = PACKED_ELEMS_SIZE / sizeof(T);
  static constexpr int PACKED_ELTS_PER_WARP = PACKED_ELTS_PER_THREAD * WARP_SIZE;
  using PackedStruct = typename PackedOn16Bytes<T>::Type;
  const int32_t eltsPerGroup = warpGroupSize * PACKED_ELTS_PER_WARP;

  constexpr int kWin = (NRANKS <= kExtTwoShotFullRanks) ? NRANKS : kExtTwoShotWin;

  PackedStruct vals[kWin];
  PackedStruct sum;
  volatile T* buff = myBuff + w * PACKED_ELTS_PER_WARP;
  int32_t myRankBase = myRank * eltsPerRank;

  volatile T* dst = NULL;
  if (DIRECT_OUT) dst = dstPtr + w * PACKED_ELTS_PER_WARP;
  else dst = buff + myRankBase;

  while (w < Npack) {
    EXT_TWOSHOT_OUTER_UNROLL_PRAGMA
    // Ex:
    // Set NRANKS = 16, kWin = 4.
    // r0 = 0: read rank 0, 1, 2, 3 --> sum += vals[0...3];
    // r1 = 4: read rank 4, 5, 6, 7 --> sum += vals[0...3];
    // r2 = 8: read rank 8, 9, 10, 11 --> sum += vals[0...3];
    // r3 = 12: read rank 12, 13, 14, 15 --> sum += vals[0...3].
    for (int r0 = 0; r0 < NRANKS; r0 += kWin) {
      #pragma unroll
      for (int ii = 0; ii < kWin; ++ii) {
        if (r0 + ii < NRANKS) {
          BulkLoad128(vals[ii].upacked, (const uint4*)(buff + (r0 + ii) * eltsPerRank));
        }
      }
      if (r0 == 0) {
        sum.upacked = vals[0].upacked;
        #pragma unroll
        for (int ii = 1; ii < kWin; ++ii) {
          if (ii < NRANKS) sum.packed = add128b(sum, vals[ii]);
        }
      } else {
        #pragma unroll
        for (int ii = 0; ii < kWin; ++ii) {
          if (r0 + ii < NRANKS) sum.packed = add128b(sum, vals[ii]);
        }
      }
    }

    BulkStore128(sum.upacked, (uint4*)(dst));

    buff += eltsPerGroup;
    dst += eltsPerGroup;
    w += warpGroupSize;
  }

  if (exElts > 0 && w == Npack) {
    int32_t offset = laneId * PACKED_ELTS_PER_THREAD;
    if (offset < exElts)  {
      buff += offset;
      dst += offset;
      EXT_TWOSHOT_OUTER_UNROLL_PRAGMA
      for (int r0 = 0; r0 < NRANKS; r0 += kWin) {
        #pragma unroll
        for (int ii = 0; ii < kWin; ++ii) {
          if (r0 + ii < NRANKS) {
            Load128(vals[ii].upacked, (const uint4*)(buff + (r0 + ii) * eltsPerRank));
          }
        }
        if (r0 == 0) {
          sum.upacked = vals[0].upacked;
          #pragma unroll
          for (int ii = 1; ii < kWin; ++ii) {
            if (ii < NRANKS) sum.packed = add128b(sum, vals[ii]);
          }
        } else {
          #pragma unroll
          for (int ii = 0; ii < kWin; ++ii) {
            if (r0 + ii < NRANKS) sum.packed = add128b(sum, vals[ii]);
          }
        }
      }
      Store128(sum.upacked, (uint4*)(dst));
    }
  }
}

template <typename T, int NRANKS, int INPUT_ALIGN, int OUTPUT_ALIGN>
static __device__ __forceinline__ void oneShotAllReduceBody(const struct oneShotDevParams& params, int32_t bidx, int32_t tidx,
                                                            int32_t wid, int32_t nWarps, int32_t laneId, int32_t buffEltsOffset,
                                                            int32_t eltsOffset, CachePtrsTag<true>) {
  static constexpr int PACKED_ELTS_PER_THREAD = PACKED_ELEMS_SIZE / sizeof(T);
  static constexpr int PACKED_ELTS_PER_WARP = PACKED_ELTS_PER_THREAD * WARP_SIZE;

  constexpr bool useNextPeerFirst = (NRANKS <= 16);
  const int firstRank = useNextPeerFirst ? ((params.myRank + 1) % NRANKS) : 0;
  volatile T* srcPtrs[NRANKS];
  #pragma unroll
  for (int i = 0; i < NRANKS; ++i) {
    const int rank = useNextPeerFirst ? ((firstRank + i) % NRANKS) : i;
    srcPtrs[i] = (T*)params.peerBuffers[rank] + buffEltsOffset;
  }

  volatile T* sendbuff = (T*)params.sendbuff + eltsOffset;
  volatile T* recvbuff = (T*)params.recvbuff + eltsOffset;

  int32_t eltsPerBlock = params.eltsTotal - eltsOffset;
  if (eltsPerBlock <= 0) return;
  eltsPerBlock = min(eltsPerBlock, (int32_t)params.eltsPerBlock);
  int32_t exElts = eltsPerBlock % (PACKED_ELTS_PER_WARP);
  int32_t Npack = eltsPerBlock / PACKED_ELTS_PER_WARP;

  volatile T* localBuffer = useNextPeerFirst
      ? srcPtrs[NRANKS - 1]
      : ((T*)params.peerBuffers[params.myRank] + buffEltsOffset);
  if (INPUT_ALIGN) memcpyPackWise<T, 1, 1>(localBuffer, sendbuff, Npack, exElts, nWarps, wid, laneId);
  else memcpyElementWise<T, 1, 1>(localBuffer, sendbuff, eltsPerBlock, nWarps, wid, laneId);

  uint32_t barrierFlag = getBarrierFlag<NRANKS>(params.peerBarrierIn, params.myRank, tidx, bidx) + 1;

  __syncthreads();
  blockBarrier<NRANKS>(params.peerBarrierIn, barrierFlag, params.myRank, tidx, bidx, params.abortFlag);

  if (OUTPUT_ALIGN) {
    reduceFromMultiSource<T, NRANKS, 1, 0, useNextPeerFirst>(
        srcPtrs, &recvbuff, Npack, exElts, nWarps, wid, laneId, firstRank, params.myRank);
  } else {
    reduceFromMultiSourceElemWise<T, NRANKS, 1, useNextPeerFirst>(
        srcPtrs, &recvbuff, eltsPerBlock, nWarps, wid, laneId, firstRank);
  }

  __syncthreads();
  blockBarrier<NRANKS>(params.peerBarrierOut, barrierFlag, params.myRank, tidx, bidx, params.abortFlag);
}

template <typename T, int NRANKS, int INPUT_ALIGN, int OUTPUT_ALIGN>
static __device__ __forceinline__ void oneShotAllReduceBody(const struct oneShotDevParams& params, int32_t bidx, int32_t tidx,
                                                            int32_t wid, int32_t nWarps, int32_t laneId, int32_t buffEltsOffset,
                                                            int32_t eltsOffset, CachePtrsTag<false>) {
  static constexpr int PACKED_ELTS_PER_THREAD = PACKED_ELEMS_SIZE / sizeof(T);
  static constexpr int PACKED_ELTS_PER_WARP = PACKED_ELTS_PER_THREAD * WARP_SIZE;

  volatile T* sendbuff = (T*)params.sendbuff + eltsOffset;
  volatile T* recvbuff = (T*)params.recvbuff + eltsOffset;

  int32_t eltsPerBlock = params.eltsTotal - eltsOffset;
  if (eltsPerBlock <= 0) return;
  eltsPerBlock = min(eltsPerBlock, (int32_t)params.eltsPerBlock);
  int32_t exElts = eltsPerBlock % (PACKED_ELTS_PER_WARP);
  int32_t Npack = eltsPerBlock / PACKED_ELTS_PER_WARP;

  volatile T* localBuffer = (T*)params.peerBuffers[params.myRank] + buffEltsOffset;
  if (INPUT_ALIGN) memcpyPackWise<T, 1, 1>(localBuffer, sendbuff, Npack, exElts, nWarps, wid, laneId);
  else memcpyElementWise<T, 1, 1>(localBuffer, sendbuff, eltsPerBlock, nWarps, wid, laneId);

  uint32_t barrierFlag = getBarrierFlag<NRANKS>(params.peerBarrierIn, params.myRank, tidx, bidx) + 1;

  __syncthreads();
  blockBarrier<NRANKS>(params.peerBarrierIn, barrierFlag, params.myRank, tidx, bidx, params.abortFlag);

  if (OUTPUT_ALIGN) {
    reduceFromMultiSourceUncached<T, NRANKS, 0>(params.peerBuffers, buffEltsOffset, recvbuff, Npack, exElts,
                                                nWarps, wid, laneId, 0, params.myRank);
  } else {
    reduceFromMultiSourceElemWiseUncached<T, NRANKS>(params.peerBuffers, buffEltsOffset, recvbuff, eltsPerBlock,
                                                     nWarps, wid, laneId, 0);
  }

  __syncthreads();
  blockBarrier<NRANKS>(params.peerBarrierOut, barrierFlag, params.myRank, tidx, bidx, params.abortFlag);
}

template <typename T, int NRANKS, int INPUT_ALIGN, int OUTPUT_ALIGN>
__global__ void PCCL_EXT_KERNEL_LAUNCH_BOUNDS pcclKernel_oneShotAllReduceKernel(struct oneShotDevParams params) {
  const int32_t bidx = blockIdx.x;
  const int32_t tidx = threadIdx.x;
  const int32_t wid = tidx / WARP_SIZE;
  const int32_t nWarps = blockDim.x / WARP_SIZE;
  const int32_t laneId = getLaneId();

  const int32_t buffEltsOffset = params.buffEltsPerBlock * bidx;
  const int32_t eltsOffset = params.eltsPerBlock * bidx;
  oneShotAllReduceBody<T, NRANKS, INPUT_ALIGN, OUTPUT_ALIGN>(params, bidx, tidx, wid, nWarps, laneId, buffEltsOffset,
                                                             eltsOffset, CachePtrsTag<(NRANKS <= kExtMaxCachedRanks)>());
}

template <typename T, int NRANKS, int USE_DOUBLE_BUFFER, int INPUT_ALIGN, int OUTPUT_ALIGN>
__global__ void pcclKernel_twoShotAllReduceKernel(struct twoShotDevParams params) {
  // The number of elements packed into one for comms
  static constexpr int PACKED_ELTS_PER_THREAD = PACKED_ELEMS_SIZE / sizeof(T);
  static constexpr int PACKED_ELTS_PER_WARP = PACKED_ELTS_PER_THREAD * WARP_SIZE;

  const int32_t bidx = blockIdx.x;
  const int32_t tidx = threadIdx.x;
  const int32_t laneId = getLaneId();
  const int32_t nWarps = blockDim.x / WARP_SIZE;
  const int32_t wid = tidx / WARP_SIZE;
  const int32_t warpGroupSize = nWarps / NRANKS;   // warpGroupSize: warp number for one peer.
  const int32_t peerRank = wid / warpGroupSize;
  const int32_t widInGroup = wid % warpGroupSize;  // warp offset in group
  const int32_t myRank = params.myRank;

  volatile T* myBuf = (T*)params.peerBuffers[myRank] + params.buffEltsPerBlock * bidx;
  volatile T* peerBuf = (T*)params.peerBuffers[peerRank] + params.buffEltsPerBlock * bidx;
  const int32_t buffEltsPerRank = params.buffEltsPerBlock / NRANKS;
  T* myBufD = NULL;
  T* peerBufD = NULL;
  if (USE_DOUBLE_BUFFER) myBufD = (T*)params.peerBuffersD[myRank] + params.buffEltsPerBlock * bidx;
  if (USE_DOUBLE_BUFFER) peerBufD = (T*)params.peerBuffersD[peerRank] + params.buffEltsPerBlock * bidx;

  volatile T* sendbuff = (T*)params.sendbuff + params.eltsPerBlock * bidx;
  volatile T* recvbuff = (T*)params.recvbuff + params.eltsPerBlock * bidx;

  // calculate element number that should be handle by this block.
  int32_t eltsPerBlock = params.eltsTotal - params.eltsPerBlock * bidx;
  if (eltsPerBlock <= 0) return;
  eltsPerBlock = min(eltsPerBlock, (int32_t)params.eltsPerBlock);

  int32_t eltsPerRank = divUp(eltsPerBlock, NRANKS);
  // split point for ranks must be aligned to 512B as we want every rank can do bulk ld/st first.
  eltsPerRank = ROUNDUP(eltsPerRank, PACKED_ELTS_PER_WARP);

  int32_t peerRankElts = eltsPerBlock - eltsPerRank * peerRank;
  peerRankElts = min(peerRankElts, eltsPerRank);

  int32_t peerRankExElts = peerRankElts % (PACKED_ELTS_PER_WARP);
  int32_t peerRankNpack = peerRankElts / PACKED_ELTS_PER_WARP;

  int32_t peerRankOffset = peerRank * eltsPerRank;
  int32_t peerBuffOffset = peerRank * buffEltsPerRank;
  int32_t myRankOffset = myRank * eltsPerRank;
  int32_t myBuffOffset = myRank * buffEltsPerRank;
  uint32_t barrierFlag = getBarrierFlag<NRANKS>(params.peerBarrierIn, params.myRank, tidx, bidx) + 1;

  __syncthreads();
  blockBarrier<NRANKS>(params.peerBarrierIn, barrierFlag, myRank, tidx, bidx, params.abortFlag);

#ifdef DEBUG_CUSTOM_ALL_REDUCE
  if (laneId == 0) printf("SC:rank:%2d, <%4d, %4d>, peer:%2d, offset:%4d, eltsTotal:%4d, eltsPerRank:%4d, exElts:%4d, Npack:%4d, warpGroupSize:%4d\n", myRank, bidx, tidx, peerRank, peerRankOffset, peerRankElts, eltsPerRank, peerRankExElts, peerRankNpack, warpGroupSize);
#endif

  volatile T* src = sendbuff + peerRankOffset;
  volatile T* dst = peerBuf + myBuffOffset;

  if (INPUT_ALIGN) {
    if (peerRank == myRank) memcpyPackWise<T, 1, 1>(dst, src, peerRankNpack, peerRankExElts, warpGroupSize, widInGroup, laneId);
    else memcpyPackWise<T, 1, 0>(dst, src, peerRankNpack, peerRankExElts, warpGroupSize, widInGroup, laneId);
  } else {
    if (peerRank == myRank) memcpyElementWise<T, 1, 1>(dst, src, peerRankElts, warpGroupSize, widInGroup, laneId);
    else memcpyElementWise<T, 1, 0>(dst, src, peerRankElts, warpGroupSize, widInGroup, laneId);
  }

  __syncthreads();
  blockBarrier<NRANKS>(params.peerBarrierPre, barrierFlag, myRank, tidx, bidx, params.abortFlag);

  int32_t myRankElts = eltsPerBlock - myRank * eltsPerRank;
  myRankElts = min(myRankElts, eltsPerRank);

  int32_t myRankExElts = myRankElts % (PACKED_ELTS_PER_WARP);
  int32_t myRankNpack = myRankElts / PACKED_ELTS_PER_WARP;

  reduce<T, NRANKS, 0>(myBuf, NULL, myRank, buffEltsPerRank, myRankNpack, nWarps, myRankExElts, wid, laneId);
  if (USE_DOUBLE_BUFFER) {
    __syncthreads();  // wait pre reduce done.

#ifdef DEBUG_CUSTOM_ALL_REDUCE
    if (laneId == 0) printf("R1:rank:%2d, <%4d, %4d>, peer:%2d, offset:%4d, eltsTotal:%4d, eltsPerRank:%4d, exElts:%4d, Npack:%4d, warpGroupSize:%4d\n", myRank, bidx, tidx, peerRank, myRankOffset, myRankElts, eltsPerRank, myRankExElts, myRankNpack, nWarps);
#endif

    // every warpGroup read the same data but send to different peer;
    volatile T* src = myBuf + myBuffOffset;
    volatile T* dst = NULL;
    if (peerRank == myRank) {
      dst = recvbuff + myRankOffset;
      if (OUTPUT_ALIGN) memcpyPackWise<T, 1, 1>(dst, src, myRankNpack, myRankExElts, warpGroupSize, widInGroup, laneId);
      else memcpyElementWise<T, 1, 1>(dst, src, myRankElts, warpGroupSize, widInGroup, laneId);
    } else {
      dst = peerBufD + myBuffOffset;
      memcpyPackWise<T, 1, 0>(dst, src, myRankNpack, myRankExElts, warpGroupSize, widInGroup, laneId);
    }
    // sync threads to make sure all block threads have the sums
    // keep this sync as we must ensure all threads complete the calculation when previous several thread write flag out(we need copy remote to local later)
    __syncthreads();
    blockBarrier<NRANKS>(params.peerBarrierReduce, barrierFlag, myRank, tidx, bidx, params.abortFlag);
    #ifdef DEBUG_CUSTOM_ALL_REDUCE
      if (laneId == 0) printf("FI:rank:%2d, <%3d, %3d>, peer:%2d, offset:%5d, eltsTotal:%4d, eltsPerRank:%4d, exElts:%3d, Npack:%2d, warpGroupSize:%d\n", myRank, bidx, tidx, peerRank, peerRankOffset, peerRankElts, eltsPerRank, peerRankExElts, peerRankNpack, warpGroupSize);
    #endif

    dst = recvbuff + peerRankOffset;
    src = myBufD + peerBuffOffset;
    if (peerRank != myRank) {
      if (OUTPUT_ALIGN) memcpyPackWise<T, 1, 1>(dst, src, peerRankNpack, peerRankExElts, warpGroupSize, widInGroup, laneId);
      else memcpyElementWise<T, 1, 1>(dst, src, peerRankElts, warpGroupSize, widInGroup, laneId);
    }
  } else {
    __syncthreads();  // wait pre reduce done.
    blockBarrier<NRANKS>(params.peerBarrierReduce, barrierFlag, myRank, tidx, bidx, params.abortFlag);
    // every warpGroup read the same data but send to different peer;
    volatile T* src = myBuf + myBuffOffset;

    volatile T* dst = NULL;
    if (peerRank == myRank) {
      dst = recvbuff + myRankOffset;
      if (OUTPUT_ALIGN) memcpyPackWise<T, 1, 1>(dst, src, myRankNpack, myRankExElts, warpGroupSize, widInGroup, laneId);
      else memcpyElementWise<T, 1, 1>(dst, src, myRankElts, warpGroupSize, widInGroup, laneId);
    } else {
      dst = peerBuf + myBuffOffset;
      memcpyPackWise<T, 1, 0>(dst, src, myRankNpack, myRankExElts, warpGroupSize, widInGroup, laneId);
    }
    __syncthreads();
    blockBarrier<NRANKS>(params.peerBarrierPost, barrierFlag, myRank, tidx, bidx, params.abortFlag);
    #ifdef DEBUG_CUSTOM_ALL_REDUCE
      if (laneId == 0) printf("FI:rank:%2d, <%3d, %3d>, peer:%2d, offset:%5d, eltsTotal:%4d, eltsPerRank:%4d, exElts:%3d, Npack:%2d, warpGroupSize:%d\n", myRank, bidx, tidx, peerRank, peerRankOffset, peerRankElts, eltsPerRank, peerRankExElts, peerRankNpack, warpGroupSize);
    #endif

    src = myBuf + peerBuffOffset;
    dst = recvbuff + peerRankOffset;
    if (peerRank != myRank) {
      if (OUTPUT_ALIGN) memcpyPackWise<T, 1, 1>(dst, src, peerRankNpack, peerRankExElts, warpGroupSize, widInGroup, laneId);
      else memcpyElementWise<T, 1, 1>(dst, src, peerRankElts, warpGroupSize, widInGroup, laneId);
    }
  }
}

template <typename T, int NRANKS, int INPUT_ALIGN, int OUTPUT_ALIGN>
__global__ void PCCL_EXT_KERNEL_LAUNCH_BOUNDS pcclKernel_twoShotRegAllReduceKernel(struct twoShotRegDevParams params) {
  // The number of elements packed into one for comms
  static constexpr int PACKED_ELTS_PER_THREAD = PACKED_ELEMS_SIZE / sizeof(T);
  static constexpr int PACKED_ELTS_PER_WARP = PACKED_ELTS_PER_THREAD * WARP_SIZE;

  const int32_t bidx = blockIdx.x;
  const int32_t tidx = threadIdx.x;
  const int32_t laneId = getLaneId();
  const int32_t nWarps = blockDim.x / WARP_SIZE;
  const int32_t wid = tidx / WARP_SIZE;
  const int32_t warpGroupSize = nWarps / NRANKS;   // warpGroupSize: warp number for one peer.
  const int32_t peerRank = wid / warpGroupSize;
  const int32_t widInGroup = wid % warpGroupSize;  // warp offset in group
  const int32_t myRank = params.myRank;

  volatile T* myBuf = (T*)params.peerBuffers[myRank] + params.buffEltsPerBlock * bidx;
  volatile T* peerBuf = (T*)params.peerBuffers[peerRank] + params.buffEltsPerBlock * bidx;
  const int32_t buffEltsPerRank = params.buffEltsPerBlock / NRANKS;

  volatile T* sendbuff = (T*)params.sendbuff + params.eltsPerBlock * bidx;
  volatile T* recvbuff = (T*)params.recvbuff + params.eltsPerBlock * bidx;

  // calculate element number that should be handled by this block.
  int32_t eltsPerBlock = params.eltsTotal - params.eltsPerBlock * bidx;
  if (eltsPerBlock <= 0) return;
  eltsPerBlock = min(eltsPerBlock, (int32_t)params.eltsPerBlock);

  int32_t eltsPerRank = divUp(eltsPerBlock, NRANKS);
  // split point for ranks must be aligned to 512B as we want every rank can do bulk ld/st first.
  eltsPerRank = ROUNDUP(eltsPerRank, PACKED_ELTS_PER_WARP);

  int32_t peerRankElts = eltsPerBlock - eltsPerRank * peerRank;
  peerRankElts = min(peerRankElts, eltsPerRank);

  int32_t peerRankExElts = peerRankElts % (PACKED_ELTS_PER_WARP);
  int32_t peerRankNpack = peerRankElts / PACKED_ELTS_PER_WARP;

  int32_t peerRankOffset = peerRank * eltsPerRank;
  int32_t peerBuffOffset = peerRank * buffEltsPerRank;
  int32_t myRankOffset = myRank * eltsPerRank;
  int32_t myBuffOffset = myRank * buffEltsPerRank;
  __shared__ int sAbortVote;
  if (tidx == 0) sAbortVote = 0;
  uint32_t barrierFlag = getBarrierFlag<NRANKS>(params.peerBarrierIn, params.myRank, tidx, bidx) + 1;
  exchangePtrs<NRANKS>(params.peerRmtAddrs, params.sendbuffOffset, params.recvbuffOffset, params.sendbuffRmtAddrs, params.recvbuffRmtAddrs, myRank, tidx, bidx);

  __syncthreads();
  if (!blockBarrier<NRANKS>(params.peerBarrierIn, barrierFlag, myRank, tidx, bidx,
                           params.abortFlag, &sAbortVote)) return;

#ifdef DEBUG_CUSTOM_ALL_REDUCE
  if (laneId == 0) printf("SC:rank:%2d, <%4d, %4d>, peer:%2d, offset:%4d, eltsTotal:%4d, eltsPerRank:%4d, exElts:%4d, Npack:%4d, warpGroupSize:%4d\n", myRank, bidx, tidx, peerRank, peerRankOffset, peerRankElts, eltsPerRank, peerRankExElts, peerRankNpack, warpGroupSize);
#endif

  volatile T* src = sendbuff + peerRankOffset;
  volatile T* dst = peerBuf + myBuffOffset;

  if (INPUT_ALIGN) {
    if (peerRank == myRank) memcpyPackWise<T, 1, 1>(dst, src, peerRankNpack, peerRankExElts, warpGroupSize, widInGroup, laneId);
    else memcpyPackWise<T, 1, 0>(dst, src, peerRankNpack, peerRankExElts, warpGroupSize, widInGroup, laneId);
  } else {
    if (peerRank == myRank) memcpyElementWise<T, 1, 1>(dst, src, peerRankElts, warpGroupSize, widInGroup, laneId);
    else memcpyElementWise<T, 1, 0>(dst, src, peerRankElts, warpGroupSize, widInGroup, laneId);
  }

  __syncthreads();
  if (!blockBarrier<NRANKS>(params.peerBarrierPre, barrierFlag, myRank, tidx, bidx,
                           params.abortFlag, &sAbortVote)) return;

  int32_t myRankElts = eltsPerBlock - myRank * eltsPerRank;
  myRankElts = min(myRankElts, eltsPerRank);

  int32_t myRankExElts = myRankElts % (PACKED_ELTS_PER_WARP);
  int32_t myRankNpack = myRankElts / PACKED_ELTS_PER_WARP;

  reduce<T, NRANKS, 0>(myBuf, NULL, myRank, buffEltsPerRank, myRankNpack, nWarps, myRankExElts, wid, laneId);
  __syncthreads();  // wait pre reduce done.

  // every warpGroup read the same data but send to different peer;
  src = myBuf + myBuffOffset;
  dst = NULL;
  uint32_t blockOffset = bidx * NRANKS;
  if (peerRank == myRank) {
    dst = recvbuff + myRankOffset;
    if (OUTPUT_ALIGN) memcpyPackWise<T, 1, 1>(dst, src, myRankNpack, myRankExElts, warpGroupSize, widInGroup, laneId);
    else memcpyElementWise<T, 1, 1>(dst, src, myRankElts, warpGroupSize, widInGroup, laneId);
  } else {
    void* peerAddr = (void*)((uintptr_t)params.peerRmtAddrs[myRank] + (blockOffset + peerRank) * 2 * sizeof(uintptr_t));
    PackedUintptr_t peerRmtPtrs;
    peerRmtPtrs.upacked = __ppu_global_load_volatile_b32x4(peerAddr);
    // only recvbuff was registered for now, register sendbuff when necessary.
    dst = (T*)peerRmtPtrs.unpacked[1] + myRankOffset + params.eltsPerBlock * bidx;
    memcpyPackWise<T, 1, 0>(dst, src, myRankNpack, myRankExElts, warpGroupSize, widInGroup, laneId);
  }
  __syncthreads();
  blockBarrier<NRANKS>(params.peerBarrierOut, barrierFlag, myRank, tidx, bidx, params.abortFlag);
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// oneShotLL AllReduce Kernel: barrier-free low-latency protocol using epoch-based LL slots
////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T, int NRANKS, int INPUT_ALIGN, int OUTPUT_ALIGN>
__global__ void pcclKernel_oneShotLLAllReduceKernel(struct oneShotLLDevParams params) {
  constexpr int LL_PACK_SIZE = EXT_KERNEL_LL_PACK_SIZE;
  constexpr int EltPerPack = LL_PACK_SIZE / sizeof(T);
  using LLPack = typename PackedLLOn8Bytes<T>::Type;

  const int32_t bidx = blockIdx.x;
  const int32_t tidx = threadIdx.x;
  const int32_t nThreads = blockDim.x;
  const int32_t myRank = params.myRank;

  void** peerLLBufs = params.peerLLBufferPtrs;

  // Load persistent epoch (gap of 2 from last used epoch)
  uint32_t llEpoch = params.llEpochs[bidx] + 2;

  // Per-block work range
  const int32_t eltsOffset = params.eltsPerBlock * bidx;
  int32_t eltsPerBlock = params.eltsTotal - eltsOffset;
  if (eltsPerBlock <= 0) return;
  eltsPerBlock = min(eltsPerBlock, (int32_t)params.eltsPerBlock);

  int nPacks = (eltsPerBlock + EltPerPack - 1) / EltPerPack;
  T* input = (T*)params.sendbuff + eltsOffset;
  T* output = (T*)params.recvbuff + eltsOffset;

  // On abort ride out the loop instead of returning early: every thread must
  // reach the trailing __syncthreads().
  bool aborted = false;
  #pragma unroll 1
  while (nPacks > 0) {
    int nIterPacks = min(nPacks, nThreads);

    if (tidx < nIterPacks && !aborted) {
      LLPack inp;
      llLoadPack<T, INPUT_ALIGN, EltPerPack>(inp, input, tidx, eltsPerBlock);

      // ---- bcastLL: write to ALL peers' LL buffers ----
      int slot = nIterPacks * myRank + tidx;
      #pragma unroll
      for (int r = 0; r < NRANKS; r++) {
        uint4* buf = extGetLLBuf<NRANKS>(peerLLBufs, r, bidx, llEpoch);
        LLStore(buf + slot, inp.u32[0], inp.u32[1], llEpoch);
      }

      // ---- recvReduceLL: read from own LL buffer and reduce ----
      uint4* myBuf = extGetLLBuf<NRANKS>(peerLLBufs, myRank, bidx, llEpoch);
      LLPack acc;
      #pragma unroll
      for (int r = 0; r < NRANKS; r++) {
        int readSlot = r * nIterPacks + tidx;
        uint4 tmp;
        // Spin until epoch flags match (both .y and .w must equal llEpoch)
        uint32_t spins = 0;
        while (true) {
          LLLoad(tmp, myBuf + readSlot);
          if (tmp.y == llEpoch && tmp.w == llEpoch) break;
          if (++spins == pcclExtSpinsBeforeAbortCheck) {
            spins = 0;
            if (extAborted(params.abortFlag)) { aborted = true; break; }
          }
        }
        if (aborted) break;
        LLPack val;
        val.u32[0] = tmp.x;
        val.u32[1] = tmp.z;
        if (r == 0) {
          acc.packed = val.packed;
        } else {
          addLLPack(acc, val);
        }
      }

      // ---- Store 8 bytes result to recvbuff ----
      if (OUTPUT_ALIGN) {
        // Pack into lower 8 bytes of a uint4 for Store128
        // For LL we only have 8 bytes, write directly
        *(uint2*)(output + tidx * EltPerPack) = acc.packed;
      } else {
        // Safe element-wise store for unaligned case
        T* dst = output + tidx * EltPerPack;
        T elts[EltPerPack];
        __builtin_memcpy(elts, &acc, sizeof(LLPack));
        #pragma unroll
        for (int e = 0; e < EltPerPack; e++) {
          if (tidx * EltPerPack + e < eltsPerBlock)
            dst[e] = elts[e];
        }
      }
    }

    // ---- endLL: handle rare epoch overflow (every ~4 billion iterations) ----
    if (__builtin_expect(llEpoch >= 0xFFFFFFFEu, false)) {
      __syncthreads();
      uint4* buf = extGetLLBuf<NRANKS>(peerLLBufs, myRank, bidx, llEpoch);
      int epochSize = devExtKernelLLEpochSize<NRANKS>();
      #pragma unroll 4
      for (int i = tidx; i * 16 < epochSize; i += nThreads) {
        uint4 zero = make_uint4(0, 0, 0, 0);
        Store128(zero, buf + i);
      }
    }
    __syncthreads();
    llEpoch += (llEpoch == 0xFFFFFFFFu) ? 3 : 1;

    input += nThreads * EltPerPack;
    output += nThreads * EltPerPack;
    nPacks -= nThreads;
    eltsPerBlock -= nThreads * EltPerPack;
  }

  // Store epoch back (only thread 0 per block)
  if (tidx == 0) {
    params.llEpochs[bidx] = llEpoch - 2;
  }
}

static __device__ __forceinline__ void pushStoreVec(uint4* ptr, const uint4& v) {
  asm volatile("ppu.st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

static __device__ __forceinline__ uint4 pushLoadVec(const uint4* ptr) {
  uint4 v;
  asm volatile("ppu.ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
  return v;
}

// Peer stores can become visible word by word. Each nonzero word is ready.
static __device__ __forceinline__ bool pushVecReady(const uint4& v) {
  return v.x != 0 && v.y != 0 && v.z != 0 && v.w != 0;
}

union PushPackedWords {
  uint4 vector;
  uint32_t words[4];
};

template <typename T>
static __device__ __forceinline__ PushPackedWords pushLoadAndEscapePayload(const T* input, int vec, bool inputAligned) {
  constexpr int eltsPerVec = sizeof(uint4) / sizeof(T);
  // Each marker is a quiet NaN in FP32 and a pair of quiet NaNs in FP16 and BF16.
  constexpr uint32_t zeroWord = 0x7fc07fc0u;
  constexpr uint32_t nanWord = 0x7fff7fffu;
  PushPackedWords payload;
  if (inputAligned) {
    payload.vector = __ppu_global_load_b32x4(input + vec * eltsPerVec);
  } else {
    T elts[eltsPerVec];
    #pragma unroll
    for (int e = 0; e < eltsPerVec; ++e) {
      elts[e] = input[vec * eltsPerVec + e];
    }
    __builtin_memcpy(&payload.vector, elts, sizeof(uint4));
  }
  // Reserve the all-zero word for polling. Escape a payload equal to zeroWord
  // as another NaN so it still propagates through Sum. Preserve signed zeros.
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t word = payload.words[w];
    payload.words[w] = word == 0 ? zeroWord : (word == zeroWord ? nanWord : word);
  }
  return payload;
}

template <typename T>
static __device__ __forceinline__ void pushDecodeAndAccumulate(PushPackedWords& received, float (&acc)[sizeof(uint4) / sizeof(T)], bool first) {
  constexpr int eltsPerVec = sizeof(uint4) / sizeof(T);
  constexpr uint32_t zeroWord = 0x7fc07fc0u;
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    if (received.words[w] == zeroWord) received.words[w] = 0;
  }
  T elts[eltsPerVec];
  __builtin_memcpy(elts, &received.vector, sizeof(uint4));
  #pragma unroll
  for (int e = 0; e < eltsPerVec; ++e) {
    const float value = static_cast<float>(elts[e]);
    acc[e] = first ? value : acc[e] + value;
  }
}

template <typename T>
static __device__ __forceinline__ void pushStoreResult(T* output, int vec, const float (&acc)[sizeof(uint4) / sizeof(T)], bool outputAligned) {
  constexpr int eltsPerVec = sizeof(uint4) / sizeof(T);
  T result[eltsPerVec];
  #pragma unroll
  for (int e = 0; e < eltsPerVec; ++e) result[e] = static_cast<T>(acc[e]);
  if (outputAligned) {
    uint4 vector;
    __builtin_memcpy(&vector, result, sizeof(vector));
    __ppu_global_store_b32x4(output + vec * eltsPerVec, vector);
  } else {
    #pragma unroll
    for (int e = 0; e < eltsPerVec; ++e) {
      output[vec * eltsPerVec + e] = result[e];
    }
  }
}

template <typename T, int NRANKS>
static __device__ __forceinline__ bool pushAndReduce(const struct oneShotPushDevParams& params, size_t strideVecs,
                                                     int globalThread, int gridStride, int nVecs, const T* input, T* output,
                                                     bool inputAligned, bool outputAligned, uint32_t& phaseOut,
                                                     FullUnrollTag<true>) {
  constexpr int eltsPerVec = sizeof(uint4) / sizeof(T);
  // Overlap peer pointer loads with pushPhases so the latency-critical start does not serialize.
  uint4* peerBases[NRANKS];
  #pragma unroll
  for (int r = 0; r < NRANKS; ++r) {
    peerBases[r] = (uint4*)params.peerBuffers[r];
  }
  uint4* const myPeerBase = (uint4*)params.peerBuffers[params.myRank];
  const uint32_t phase = params.pushPhases[blockIdx.x] & 1;
  asm volatile("ppu.sched.bound;" ::: "memory");
  phaseOut = phase;
  const size_t phaseOffset = phase * NRANKS * strideVecs;
  uint4* destinations[NRANKS];
  uint4* sources[NRANKS];
  #pragma unroll
  for (int r = 0; r < NRANKS; ++r) {
    destinations[r] = peerBases[r] + phaseOffset + params.myRank * strideVecs;
    sources[r] = myPeerBase + phaseOffset + r * strideVecs;
  }

  // A single thread owns each vector and reads it before writing the result, including in-place calls.
  for (int vec = globalThread; vec < nVecs; vec += gridStride) {
    const PushPackedWords payload = pushLoadAndEscapePayload(input, vec, inputAligned);
    #pragma unroll
    for (int r = 0; r < NRANKS; ++r) pushStoreVec(destinations[r] + vec, payload.vector);
  }

  bool aborted = false;
  const uint4 zeroVec = make_uint4(0u, 0u, 0u, 0u);
  for (int vec = globalThread; vec < nVecs; vec += gridStride) {
    PushPackedWords received[NRANKS];
    uint32_t spins = 0;
    while (true) {
      #pragma unroll
      for (int r = 0; r < NRANKS; ++r) received[r].vector = pushLoadVec(sources[r] + vec);
      bool ready = true;
      #pragma unroll
      for (int r = 0; r < NRANKS; ++r) ready &= pushVecReady(received[r].vector);
      if (ready) break;
      if (++spins == pcclExtSpinsBeforeAbortCheck) {
        spins = 0;
        if (extAborted(params.abortFlag)) {
          aborted = true;
          break;
        }
      }
    }
    if (aborted) break;

    // Accumulate in FP32 starting at rank 0 to retain -0 for all-negative-zero input.
    float acc[eltsPerVec];
    #pragma unroll
    for (int r = 0; r < NRANKS; ++r) {
      pushDecodeAndAccumulate<T>(received[r], acc, r == 0);
    }
    pushStoreResult(output, vec, acc, outputAligned);
    // Kernel completion orders local clears before this rank's next push. Peers must observe
    // that next push before they can reuse this phase on the same ordered communicator.
    #pragma unroll
    for (int r = 0; r < NRANKS; ++r) __ppu_global_store_b32x4((void*)(sources[r] + vec), zeroVec);
  }
  return aborted;
}

template <typename T, int NRANKS>
static __device__ __forceinline__ uint4* pushSendAndGetRecvBase(const struct oneShotPushDevParams& params, size_t strideVecs,
                                                                int globalThread, int gridStride, int nVecs, const T* input,
                                                                bool inputAligned, uint32_t& phaseOut, CachePtrsTag<true>) {
  // Overlap peer pointer loads with pushPhases so the latency-critical start does not serialize.
  uint4* peerBases[NRANKS];
  #pragma unroll
  for (int r = 0; r < NRANKS; ++r) {
    peerBases[r] = (uint4*)params.peerBuffers[r];
  }
  uint4* const myPeerBase = (uint4*)params.peerBuffers[params.myRank];
  const uint32_t phase = params.pushPhases[blockIdx.x] & 1;
  asm volatile("ppu.sched.bound;" ::: "memory");
  phaseOut = phase;
  const size_t phaseOffset = phase * NRANKS * strideVecs;
  const size_t dstOffset = phaseOffset + (size_t)params.myRank * strideVecs;
  uint4* const myRecvBase = myPeerBase + phaseOffset;

  // A single thread owns each vector and reads it before writing the result, including in-place calls.
  for (int vec = globalThread; vec < nVecs; vec += gridStride) {
    const PushPackedWords payload = pushLoadAndEscapePayload(input, vec, inputAligned);
    #pragma unroll
    for (int r = 0; r < NRANKS; ++r) {
      pushStoreVec(peerBases[r] + dstOffset + vec, payload.vector);
    }
  }
  return myRecvBase;
}

template <typename T, int NRANKS>
static __device__ __forceinline__ uint4* pushSendAndGetRecvBase(const struct oneShotPushDevParams& params, size_t strideVecs,
                                                                int globalThread, int gridStride, int nVecs, const T* input,
                                                                bool inputAligned, uint32_t& phaseOut, CachePtrsTag<false>) {
  // Keep O(1) SREG/VREG for large NRANKS (32/64+): only overlap phase and local base.
  uint4* const myPeerBase = (uint4*)params.peerBuffers[params.myRank];
  const uint32_t phase = params.pushPhases[blockIdx.x] & 1;
  asm volatile("ppu.sched.bound;" ::: "memory");
  phaseOut = phase;
  const size_t phaseOffset = phase * NRANKS * strideVecs;
  const size_t dstOffset = phaseOffset + (size_t)params.myRank * strideVecs;
  uint4* const myRecvBase = myPeerBase + phaseOffset;

  // A single thread owns each vector and reads it before writing the result, including in-place calls.
  for (int vec = globalThread; vec < nVecs; vec += gridStride) {
    const PushPackedWords payload = pushLoadAndEscapePayload(input, vec, inputAligned);
    #pragma unroll 4
    for (int r = 0; r < NRANKS; ++r) {
      uint4* const dst = (uint4*)params.peerBuffers[r] + dstOffset;
      pushStoreVec(dst + vec, payload.vector);
    }
  }
  return myRecvBase;
}

template <typename T, int NRANKS>
static __device__ __forceinline__ bool pushAndReduce(const struct oneShotPushDevParams& params, size_t strideVecs,
                                                     int globalThread, int gridStride, int nVecs, const T* input, T* output,
                                                     bool inputAligned, bool outputAligned, uint32_t& phaseOut,
                                                     FullUnrollTag<false>) {
  constexpr int eltsPerVec = sizeof(uint4) / sizeof(T);
  uint4* const myRecvBase = pushSendAndGetRecvBase<T, NRANKS>(params, strideVecs, globalThread, gridStride, nVecs, input,
                                                              inputAligned, phaseOut, CachePtrsTag<(NRANKS <= kExtPushMaxCachedRanks)>());

  // Poll and accumulate in fixed batches to cap vector register pressure for large NRANKS.
  constexpr int kBatch = kExtPushPollBatch;
  static_assert(NRANKS % kBatch == 0, "NRANKS must be divisible by kBatch");
  bool aborted = false;
  const uint4 zeroVec = make_uint4(0u, 0u, 0u, 0u);
  for (int vec = globalThread; vec < nVecs; vec += gridStride) {
    float acc[eltsPerVec];
    #pragma unroll 1
    for (int r0 = 0; r0 < NRANKS; r0 += kBatch) {
      PushPackedWords batch[kBatch];
      uint4* const batchBase = myRecvBase + (size_t)r0 * strideVecs;
      uint32_t spins = 0;
      while (true) {
        #pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          batch[b].vector = pushLoadVec(batchBase + (size_t)b * strideVecs + vec);
        }
        bool ready = true;
        #pragma unroll
        for (int b = 0; b < kBatch; ++b) ready &= pushVecReady(batch[b].vector);
        if (ready) break;
        if (++spins == pcclExtSpinsBeforeAbortCheck) {
          spins = 0;
          if (extAborted(params.abortFlag)) {
            aborted = true;
            break;
          }
        }
      }
      if (aborted) break;

      // Accumulate in FP32 starting at rank 0 to retain -0 for all-negative-zero input.
      #pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        pushDecodeAndAccumulate<T>(batch[b], acc, r0 == 0 && b == 0);
      }
    }
    if (aborted) break;
    pushStoreResult(output, vec, acc, outputAligned);
    // Kernel completion orders local clears before this rank's next push. Peers must observe
    // that next push before they can reuse this phase on the same ordered communicator.
    #pragma unroll 4
    for (int r = 0; r < NRANKS; ++r) {
      __ppu_global_store_b32x4((void*)(myRecvBase + (size_t)r * strideVecs + vec), zeroVec);
    }
  }
  return aborted;
}

template <typename T, int NRANKS>
__global__ void pcclKernel_oneShotPushAllReduceKernel(struct oneShotPushDevParams params) {
  constexpr int eltsPerVec = sizeof(uint4) / sizeof(T);
  __shared__ int warpAbortVotes[EXT_KERNEL_PUSH_THREADS / WARP_SIZE];
  const int tid = threadIdx.x;
  const int globalThread = blockIdx.x * blockDim.x + tid;
  const int gridStride = blockDim.x * gridDim.x;
  const int nVecs = params.eltsTotal / eltsPerVec;
  const size_t strideVecs = params.strideVecs;

  const T* input = static_cast<const T*>(params.sendbuff);
  T* output = static_cast<T*>(params.recvbuff);
  // The initial Push kernel chooses vector or scalar access for each buffer at runtime
  // based on 16-byte alignment. Benchmark host-selected alignment variants as a follow-up.
  const bool inputAligned = reinterpret_cast<uintptr_t>(input) % sizeof(uint4) == 0;
  const bool outputAligned = reinterpret_cast<uintptr_t>(output) % sizeof(uint4) == 0;

  uint32_t phase = 0;
  const bool aborted = pushAndReduce<T, NRANKS>(params, strideVecs, globalThread, gridStride, nVecs, input, output,
                                                inputAligned, outputAligned, phase, FullUnrollTag<(NRANKS <= kExtPushFullRanks)>());

  // Each full warp writes its own vote before the block synchronizes to advance the phase.
  const bool warpAborted = __any_sync(0xffffffffu, aborted);
  if (tid % WARP_SIZE == 0) warpAbortVotes[tid / WARP_SIZE] = warpAborted;
  __syncthreads();
  if (tid < WARP_SIZE) {
    const bool blockAborted = __any_sync(0xffffffffu, tid < blockDim.x / WARP_SIZE && warpAbortVotes[tid]);
    // Advance slots for unlaunched blocks so different grid sizes use the same next phase.
    const int phaseIndex = blockIdx.x + tid * gridDim.x;
    if (phaseIndex < EXT_KERNEL_PUSH_BLOCKS && !blockAborted) params.pushPhases[phaseIndex] = phase ^ 1u;
  }
}

// Explicit template instantiations using nested macros like functions.cu
#define ONE_SHOT_FUNCS_IMPL_NAME(input_align, output_align, nRanks, dtype) \
  template __global__ void pcclKernel_oneShotAllReduceKernel<dtype, nRanks, input_align, output_align>(struct oneShotDevParams params);

#define ONE_SHOT_FUNCS_IMPL_ALIGN(input_align, output_align, nRanks, dtype) \
  ONE_SHOT_FUNCS_IMPL_NAME(input_align, output_align, nRanks, dtype)

#define ONE_SHOT_FUNCS_IMPL_RANK(nRanks, dtype) \
  ONE_SHOT_FUNCS_IMPL_ALIGN(0, 0, nRanks, dtype) \
  ONE_SHOT_FUNCS_IMPL_ALIGN(0, 1, nRanks, dtype) \
  ONE_SHOT_FUNCS_IMPL_ALIGN(1, 0, nRanks, dtype) \
  ONE_SHOT_FUNCS_IMPL_ALIGN(1, 1, nRanks, dtype)

#define ONE_SHOT_FUNCS_IMPL_DTYPE(dtype) \
  ONE_SHOT_FUNCS_IMPL_RANK(2, dtype) \
  ONE_SHOT_FUNCS_IMPL_RANK(4, dtype) \
  ONE_SHOT_FUNCS_IMPL_RANK(8, dtype) \
  ONE_SHOT_FUNCS_IMPL_RANK(16, dtype) \
  ONE_SHOT_FUNCS_IMPL_RANK(32, dtype)

// Generate all oneShot kernels
#define ONE_SHOT_FUNCS_IMPL() \
  ONE_SHOT_FUNCS_IMPL_DTYPE(half) \
  ONE_SHOT_FUNCS_IMPL_DTYPE(__ppu_bfloat16) \
  ONE_SHOT_FUNCS_IMPL_DTYPE(float)


#define TWO_SHOT_FUNCS_IMPL_NAME(db ,input_align, output_align, nRanks, dtype) \
  template __global__ void pcclKernel_twoShotAllReduceKernel<dtype, nRanks, db, input_align, output_align>(struct twoShotDevParams params);

#define TWO_SHOT_FUNCS_IMPL_DB(db ,input_align, output_align, nRanks, dtype) \
  TWO_SHOT_FUNCS_IMPL_NAME(db ,input_align, output_align, nRanks, dtype)

#define TWO_SHOT_FUNCS_IMPL_ALIGN(input_align, output_align, nRanks, dtype) \
  TWO_SHOT_FUNCS_IMPL_DB(0, input_align, output_align, nRanks, dtype) \
  TWO_SHOT_FUNCS_IMPL_DB(1, input_align, output_align, nRanks, dtype)

#define TWO_SHOT_FUNCS_IMPL_RANK(nRanks, dtype) \
  TWO_SHOT_FUNCS_IMPL_ALIGN(0, 0, nRanks, dtype) \
  TWO_SHOT_FUNCS_IMPL_ALIGN(0, 1, nRanks, dtype) \
  TWO_SHOT_FUNCS_IMPL_ALIGN(1, 0, nRanks, dtype) \
  TWO_SHOT_FUNCS_IMPL_ALIGN(1, 1, nRanks, dtype)

#define TWO_SHOT_FUNCS_IMPL_DTYPE(dtype) \
  TWO_SHOT_FUNCS_IMPL_RANK(2,  dtype) \
  TWO_SHOT_FUNCS_IMPL_RANK(4,  dtype) \
  TWO_SHOT_FUNCS_IMPL_RANK(8,  dtype) \
  TWO_SHOT_FUNCS_IMPL_RANK(16, dtype) \
  TWO_SHOT_FUNCS_IMPL_RANK(32, dtype)

// Generate all oneShot kernels
#define TWO_SHOT_FUNCS_IMPL() \
  TWO_SHOT_FUNCS_IMPL_DTYPE(half) \
  TWO_SHOT_FUNCS_IMPL_DTYPE(__ppu_bfloat16) \
  TWO_SHOT_FUNCS_IMPL_DTYPE(float)

#define TWO_SHOT_REG_FUNCS_IMPL_NAME(input_align, output_align, nRanks, dtype) \
  template __global__ void pcclKernel_twoShotRegAllReduceKernel<dtype, nRanks, input_align, output_align>(struct twoShotRegDevParams params);

#define TWO_SHOT_REG_FUNCS_IMPL_ALIGN(input_align, output_align, nRanks, dtype) \
  TWO_SHOT_REG_FUNCS_IMPL_NAME(input_align, output_align, nRanks, dtype)

#define TWO_SHOT_REG_FUNCS_IMPL_RANK(nRanks, dtype) \
  TWO_SHOT_REG_FUNCS_IMPL_ALIGN(0, 0, nRanks, dtype) \
  TWO_SHOT_REG_FUNCS_IMPL_ALIGN(0, 1, nRanks, dtype) \
  TWO_SHOT_REG_FUNCS_IMPL_ALIGN(1, 0, nRanks, dtype) \
  TWO_SHOT_REG_FUNCS_IMPL_ALIGN(1, 1, nRanks, dtype)

#define TWO_SHOT_REG_FUNCS_IMPL_DTYPE(dtype) \
  TWO_SHOT_REG_FUNCS_IMPL_RANK(2,  dtype) \
  TWO_SHOT_REG_FUNCS_IMPL_RANK(4,  dtype) \
  TWO_SHOT_REG_FUNCS_IMPL_RANK(8,  dtype) \
  TWO_SHOT_REG_FUNCS_IMPL_RANK(16, dtype) \
  TWO_SHOT_REG_FUNCS_IMPL_RANK(32, dtype)

// Generate all twoShotReg kernels
#define TWO_SHOT_REG_FUNCS_IMPL() \
  TWO_SHOT_REG_FUNCS_IMPL_DTYPE(half) \
  TWO_SHOT_REG_FUNCS_IMPL_DTYPE(__ppu_bfloat16) \
  TWO_SHOT_REG_FUNCS_IMPL_DTYPE(float)

#define ONESHOT_LL_FUNCS_IMPL_NAME(input_align, output_align, nRanks, dtype) \
  template __global__ void pcclKernel_oneShotLLAllReduceKernel<dtype, nRanks, input_align, output_align>(struct oneShotLLDevParams params);

#define ONESHOT_LL_FUNCS_IMPL_ALIGN(input_align, output_align, nRanks, dtype) \
  ONESHOT_LL_FUNCS_IMPL_NAME(input_align, output_align, nRanks, dtype)

#define ONESHOT_LL_FUNCS_IMPL_RANK(nRanks, dtype) \
  ONESHOT_LL_FUNCS_IMPL_ALIGN(0, 0, nRanks, dtype) \
  ONESHOT_LL_FUNCS_IMPL_ALIGN(0, 1, nRanks, dtype) \
  ONESHOT_LL_FUNCS_IMPL_ALIGN(1, 0, nRanks, dtype) \
  ONESHOT_LL_FUNCS_IMPL_ALIGN(1, 1, nRanks, dtype)

#define ONESHOT_LL_FUNCS_IMPL_DTYPE(dtype) \
  ONESHOT_LL_FUNCS_IMPL_RANK(2, dtype) \
  ONESHOT_LL_FUNCS_IMPL_RANK(4, dtype) \
  ONESHOT_LL_FUNCS_IMPL_RANK(8, dtype) \
  ONESHOT_LL_FUNCS_IMPL_RANK(16, dtype) \
  ONESHOT_LL_FUNCS_IMPL_RANK(32, dtype)

// Generate all oneShotLL kernels
#define ONESHOT_LL_FUNCS_IMPL() \
  ONESHOT_LL_FUNCS_IMPL_DTYPE(half) \
  ONESHOT_LL_FUNCS_IMPL_DTYPE(__ppu_bfloat16) \
  ONESHOT_LL_FUNCS_IMPL_DTYPE(float)

#define ONESHOT_PUSH_FUNCS_IMPL_RANK(nRanks, dtype) \
  template __global__ void pcclKernel_oneShotPushAllReduceKernel<dtype, nRanks>(struct oneShotPushDevParams params);

#define ONESHOT_PUSH_FUNCS_IMPL_DTYPE(dtype) \
  ONESHOT_PUSH_FUNCS_IMPL_RANK(2, dtype) \
  ONESHOT_PUSH_FUNCS_IMPL_RANK(4, dtype) \
  ONESHOT_PUSH_FUNCS_IMPL_RANK(8, dtype) \
  ONESHOT_PUSH_FUNCS_IMPL_RANK(16, dtype) \
  ONESHOT_PUSH_FUNCS_IMPL_RANK(32, dtype)

#define ONESHOT_PUSH_FUNCS_IMPL() \
  ONESHOT_PUSH_FUNCS_IMPL_DTYPE(half) \
  ONESHOT_PUSH_FUNCS_IMPL_DTYPE(__ppu_bfloat16) \
  ONESHOT_PUSH_FUNCS_IMPL_DTYPE(float)

TWO_SHOT_REG_FUNCS_IMPL()
TWO_SHOT_FUNCS_IMPL()
ONE_SHOT_FUNCS_IMPL()
ONESHOT_LL_FUNCS_IMPL()
ONESHOT_PUSH_FUNCS_IMPL()

////////////////////////////////////////////////////////////////////////////////////////////////////
static char* getExtFuncName(char* funcName, int maxLength, extKernelStrategyType strategy, pcclDataType_t dtype, int nRanks) {
  int offset = 0;
  if (strategy == ONESHOT || strategy == ONESHOT_REG) {
    offset += snprintf(funcName, maxLength-offset, "pcclKernel_oneShotAllReduceKernel");
  } else if (strategy == TWOSHOT || strategy == TWOSHOT_REG) {
    offset += snprintf(funcName, maxLength-offset, "pcclKernel_twoShotAllReduceKernel");
  } else if (strategy == ONESHOT_LL) {
    offset += snprintf(funcName, maxLength-offset, "pcclKernel_oneShotLLAllReduceKernel");
  } else if (strategy == ONESHOT_PUSH) {
    offset += snprintf(funcName, maxLength-offset, "pcclKernel_oneShotPushAllReduceKernel");
  }
  offset += snprintf(funcName+offset, maxLength-offset, "_%d", nRanks);
  if (dtype == pcclFloat32) {
    offset += snprintf(funcName+offset, maxLength-offset, "_Float32");
  } else if (dtype == pcclFloat16) {
    offset += snprintf(funcName+offset, maxLength-offset, "_Float16");
  } else if (dtype == pcclBfloat16) {
    offset += snprintf(funcName+offset, maxLength-offset, "_Bfloat16");
  }
  return funcName;
}


ncclResult_t dispatchAllReduceKernels(extKernelHostParams& hostParams, extKernelDevParams& devParams, int blocksPerGrid,
                                      int threadsPerBlock, hggcStream_t stream) {
  char funcName[128];
  void* func = NULL;
  // TODO: use the branch code to choose the template function, late add a more elegant way.
  int inputAlign = ((uintptr_t)(devParams.sendbuff) % 4 == 0 ? 1 : 0);
  int outputAlign = ((uintptr_t)(devParams.recvbuff) % 4 == 0 ? 1 : 0);
  int localIndex = extKernelGetFuncIndex(hostParams.strategy, hostParams.dtype, hostParams.nRanks, inputAlign, outputAlign, hostParams.doubleBuffer);
  if (localIndex < 0 || localIndex >= AR_EXT_FUNCS_NUM) {
    ERROR("[EXT] Unknown funcIndex: %d, legal range[%d, %d)", localIndex, 0, AR_EXT_FUNCS_NUM);
    return ncclInternalError;
  }
  hostParams.funcIndex = EXT_FUNC_AR_BASE + localIndex;
  func = customKernels[hostParams.funcIndex];

  if (func != NULL) {
    NCCLCHECK(extKernelSetDispatchStrategy((const void*)(func), getExtFuncName(funcName, 128, hostParams.strategy, hostParams.dtype, hostParams.nRanks), hostParams, blocksPerGrid, ncclFuncAllReduce));
    dim3 gridDim = blocksPerGrid;
    dim3 blockDim = threadsPerBlock;
    switch (hostParams.strategy) {
      case ONESHOT:
      case ONESHOT_REG: {
        struct oneShotDevParams arg(devParams);
        void* args[] = {&arg};
        LAUNCH_KERNEL(func, gridDim, blockDim, args, 0, stream, 0, hostParams.funcStrategy[hostParams.funcIndex].launchConfig);
        break;
      }
      case TWOSHOT: {
        struct twoShotDevParams arg(devParams);
        void* args[] = {&arg};
        // TODO: analyze the performance drop reason after enable sub dispatch
        LAUNCH_KERNEL(func, gridDim, blockDim, args, 0, stream, 0, hostParams.funcStrategy[hostParams.funcIndex].launchConfig);
        break;
      }
      case TWOSHOT_REG: {
        struct twoShotRegDevParams arg(devParams);
        void* args[] = {&arg};
        LAUNCH_KERNEL(func, gridDim, blockDim, args, 0, stream, 0, hostParams.funcStrategy[hostParams.funcIndex].launchConfig);
        break;
      }
      case ONESHOT_PUSH: {
        struct oneShotPushDevParams arg(devParams, hostParams.pushStrideVecs);
        void* args[] = {&arg};
        LAUNCH_KERNEL(func, gridDim, blockDim, args, 0, stream, 0, hostParams.funcStrategy[hostParams.funcIndex].launchConfig);
        break;
      }
      case ONESHOT_LL: {
        struct oneShotLLDevParams arg(devParams);
        void* args[] = {&arg};
        LAUNCH_KERNEL(func, gridDim, blockDim, args, 0, stream, 0, hostParams.funcStrategy[hostParams.funcIndex].launchConfig);
        break;
      }
      default: {
        ERROR("[EXT]: invalid func");
        return ncclInvalidUsage;
      }
    }
  }

  return ncclSuccess;
}

ncclResult_t customAllReduceImpl(struct extKernelDevParams& devParams, struct extKernelHostParams& hostParams, hggcStream_t stream) {
  size_t eltsPerThread = PACKED_ELEMS_SIZE / hostParams.dtypeSize;
  int blocksPerGrid = 1;
  int threadsPerBlock = WARP_SIZE;
  NCCLCHECK(kernelLaunchConfig(devParams, hostParams, eltsPerThread, &blocksPerGrid, &threadsPerBlock));
  NCCLCHECK(dispatchAllReduceKernels(hostParams, devParams, blocksPerGrid, threadsPerBlock, stream));
  return ncclSuccess;
}
