/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_DEVICE_HIERARCHICAL_H_
#define PCCL_DEVICE_HIERARCHICAL_H_

#include "primitives.h"

namespace {

////////////////////////////////////////////////////////////////////////////////
// 1. Shared 2D context, slice geometry, step semantics, and wave schedule
////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct Hier2DContext {
  const T* input;
  T* output;
  const int* rankTable;
  int N;
  int node;
  int L;
  int nranks;
  int nChannels;
  int bid;
  ssize_t workCount;
  ssize_t chunkLimit;
  ssize_t loopSize;
  bool inPlace;
  int nGrids;
};

template<ncclFunc_t Func, typename T>
__device__ __forceinline__ Hier2DContext<T> hier2dMakeContext(
    const struct ncclDevWorkColl* work, const struct ncclKernelComm* comm,
    const struct ncclHier2D* hier, const struct ncclShmemData* shmem) {
  const bool isAG = (Func == ncclFuncAllGather);
  const bool isAR = (Func == ncclFuncAllReduce);
  const int nranks = comm->nRanks;
  const int nChannels = work->nChannels;
  const int channel = shmem->channelId;
  const int bid = (channel + work->commNChannels - work->startChannelId) % work->commNChannels;
  const ssize_t chunkLimit = work->lastChunkSize;
  const ssize_t workCount = work->count;
  const T* input = (const T*)work->sendbuff;
  T* output = (T*)work->recvbuff;
  const bool inPlace = isAR || (isAG && input == output + comm->rank * workCount);
  const ssize_t loopSize = isAR ? ((ssize_t)nChannels * nranks * chunkLimit) : (chunkLimit * nChannels);
  const Hier2DContext<T> ctx = {
      input, output, hier->devRankTable,
      hier->nNodes, hier->node, hier->localRanks,
      nranks, nChannels, bid,
      workCount, chunkLimit, loopSize, inPlace,
      (int)DIVUP(workCount, loopSize)
  };
  return ctx;
}

template<bool IsAR, bool DoGather, typename T>
__device__ __forceinline__ void hier2dComputeSlice(
    const Hier2DContext<T>& ctx, int g, int rIdx,
    const T*& srcPtr, T*& dstPtr, int& count, int& slotOff) {
  const ssize_t gridOffset = (ssize_t)g * ctx.loopSize;
  const ssize_t rem = ctx.workCount - gridOffset;
  const size_t alignBytes = 16;
  slotOff = 0;
  if (IsAR) {
    ssize_t chunk = ctx.chunkLimit;
    if (rem < ctx.loopSize) {
      chunk = minval(ctx.chunkLimit, DIVUP(rem, (ssize_t)ctx.nranks * ctx.nChannels));
      ALIGN_SIZE(chunk, alignBytes / sizeof(T));
    }
    const ssize_t offset = gridOffset + (ssize_t)ctx.bid * ctx.nranks * chunk + (ssize_t)rIdx * chunk;
    count = (offset < ctx.workCount) ? (int)minval(chunk, ctx.workCount - offset) : 0;
    dstPtr = (count > 0) ? (ctx.output + offset) : ctx.output;
    srcPtr = DoGather ? dstPtr : ((count > 0) ? (ctx.input + offset) : ctx.input);
  } else {
    ssize_t chunk = ctx.chunkLimit;
    if (rem < ctx.loopSize) {
      chunk = minval(ctx.chunkLimit, DIVUP(rem, (ssize_t)ctx.nChannels));
      ALIGN_SIZE(chunk, alignBytes / sizeof(T));
    }
    const ssize_t offset = minval(gridOffset + (ssize_t)ctx.bid * chunk, ctx.workCount);
    count = (int)minval(chunk, ctx.workCount - offset);
    if (DoGather) {
      srcPtr = ctx.input + offset;
      dstPtr = ctx.output + offset + (ssize_t)rIdx * ctx.workCount;
    } else {
      srcPtr = ctx.input + offset + (ssize_t)rIdx * ctx.workCount;
      dstPtr = ctx.output + offset;
    }
    if (sizeof(T) < 4) {
      slotOff = (int)(((size_t)rIdx * (size_t)ctx.workCount * sizeof(T)) & 3u);
    }
  }
}

// Single source of truth for AG (DoGather=true) and RS (DoGather=false) per-(g, k, j)
// step semantics, shared across SimpleBulk and SimpleBulkAR.
template<bool DoGather>
struct Hier2DStep {
  template<bool IsAR, typename T, class Prims>
  static __device__ __forceinline__ void run(
      Prims& prims, const Hier2DContext<T>& ctx, int g, int k, int j);
};

// AllGather step (g, k, j): wave k brings node m = (node - k) mod N along the rail
// at j = 0 (k = 0 originates local data to rail + intra; 0 < k < N-1 forwards rail + intra;
// k = N-1 exits rail to intra), then j = 1..L-1 relays around the intra-node ICN ring.
template<>
struct Hier2DStep<true> {
  template<bool IsAR, typename T, class Prims>
  static __device__ __forceinline__ void run(
      Prims& prims, const Hier2DContext<T>& ctx, int g, int k, int j) {
    int m = ctx.node - k;
    if (m < 0) m += ctx.N;
    const int* row = ctx.rankTable + m * ctx.L;
    const int rIdx = (j == 0) ? row[0] : ((j < ctx.L - 1) ? row[ctx.L - j] : row[1]);

    const T* srcPtr;
    T* dstPtr;
    int count;
    int slotOff;
    hier2dComputeSlice<IsAR, true, T>(ctx, g, rIdx, srcPtr, dstPtr, count, slotOff);

    if (j == 0) {
      if (k == 0) {
        if (IsAR || ctx.inPlace) {
          prims.template stepOp<false, false, true, true, true, false>(srcPtr, nullptr, count, false, false, slotOff);
        } else {
          prims.template stepOp<false, false, true, true, true, true>(srcPtr, dstPtr, count, false, false, slotOff);
        }
      } else if (k < ctx.N - 1) {
        prims.template stepOp<false, true, true, true, false, true>(nullptr, dstPtr, count, false, false, slotOff);
      } else {
        prims.template stepOp<false, true, true, false, false, true>(nullptr, dstPtr, count, false, false, slotOff);
      }
    } else if (j < ctx.L - 1) {
      prims.template stepOp<true, false, true, false, false, true>(nullptr, dstPtr, count, false, false, slotOff);
    } else {
      prims.template stepOp<true, false, false, false, false, true>(nullptr, dstPtr, count, false, false, slotOff);
    }
  }
};

// ReduceScatter step (g, k, j): reduces node m = (node - 1 - k) mod N around the
// intra-node ICN ring during j = 0..L-2, then exchanges the node-reduced chunk along
// the inter-node rail at j = L-1 (k = N-1 writes the final reduced slice to dstPtr).
template<>
struct Hier2DStep<false> {
  template<bool IsAR, typename T, class Prims>
  static __device__ __forceinline__ void run(
      Prims& prims, const Hier2DContext<T>& ctx, int g, int k, int j) {
    int m = ctx.node - 1 - k;
    if (m < 0) m += ctx.N;
    const int* row = ctx.rankTable + m * ctx.L;
    const int rIdx = (j < ctx.L - 1) ? row[ctx.L - 1 - j] : row[0];

    const T* srcPtr;
    T* dstPtr;
    int count;
    int slotOff;
    hier2dComputeSlice<IsAR, false, T>(ctx, g, rIdx, srcPtr, dstPtr, count, slotOff);

    if (j == 0) {
      prims.template stepOp<false, false, true, false, true, false>(srcPtr, nullptr, count, false, /*preOp=*/true, slotOff);
    } else if (j < ctx.L - 1) {
      prims.template stepOp<true, false, true, false, true, false>(srcPtr, nullptr, count, false, /*preOp=*/true, slotOff);
    } else {
      if (k == 0) {
        prims.template stepOp<true, false, false, true, true, false>(srcPtr, nullptr, count, false, /*preOp=*/true, slotOff);
      } else if (k < ctx.N - 1) {
        prims.template stepOp<true, true, false, true, true, false>(srcPtr, nullptr, count, false, /*preOp=*/true, slotOff);
      } else {
        prims.template stepOp<true, true, false, false, true, true, /*FENCE_LOCAL=*/IsAR>(
            srcPtr, dstPtr, count, /*postOp=*/true, /*preOp=*/true, slotOff);
      }
    }
  }
};

// 2D rail-aligned wave schedule over grid g in [0..nGrids), inter-node wave k in [0..N),
// and intra-node ICN hop j in [0..L). Each rank sends/receives (N-1) rail chunks per grid
// (L*(N-1) aggregate inter-node chunks per node), cutting inter-node traffic to
// L*(N-1)/(N*L-1) of a flat 1D ring.
template<bool DoGather, bool IsAR, typename T, class Prims>
__device__ __forceinline__ void hier2dRunPhase(
    Prims& prims, const Hier2DContext<T>& ctx) {
  const int maxBatch = NCCL_STEPS - 2;
  const int stride = ctx.L / ctx.N;
  const int totalTicks = ctx.nGrids + (ctx.N - 1);
  if (ctx.N <= maxBatch && stride >= 1) {
    // Phase-stagger each inter-node wave k by stride = L / N sub-steps:
    // spreads the N - 1 inter-node net ops evenly across the L intra sub-steps
    // instead of bursting them back-to-back, extends RDMA flight time from
    // 1.00 to (1 + stride / L) ticks, and keeps >= 2 chunks in flight on the NIC.
    #pragma unroll 1
    for (int t = 0; t <= totalTicks; t++) {
      #pragma unroll 1
      for (int s = 0; s < ctx.L; s++) {
        #pragma unroll 1
        for (int k = 0; k < ctx.N; k++) {
          int j = s - k * stride;
          int g = t - k;
          if (j < 0) { j += ctx.L; g -= 1; }
          if (g < 0 || g >= ctx.nGrids) continue;
          Hier2DStep<DoGather>::template run<IsAR>(prims, ctx, g, k, j);
        }
      }
    }
  } else {
    #pragma unroll 1
    for (int t = 0; t < totalTicks; t++) {
      #pragma unroll 1
      for (int kHi = ctx.N - 1; kHi >= 0; kHi -= maxBatch) {
        const int kLo = (kHi - maxBatch + 1 > 0) ? (kHi - maxBatch + 1) : 0;
        #pragma unroll 1
        for (int j = 0; j < ctx.L; j++) {
          #pragma unroll 1
          for (int k = kHi; k >= kLo; k--) {
            const int g = t - k;
            if (g < 0 || g >= ctx.nGrids) continue;
            Hier2DStep<DoGather>::template run<IsAR>(prims, ctx, g, k, j);
          }
        }
      }
    }
  }
}

template<ncclFunc_t Func>
struct Hier2DSchedule {
  template<typename T, class Prims>
  static __device__ __forceinline__ void run(
      Prims& prims, const Hier2DContext<T>& ctx) {
    hier2dRunPhase<(Func == ncclFuncAllGather), false>(prims, ctx);
  }
};

template<>
struct Hier2DSchedule<ncclFuncAllReduce> {
  template<typename T, class Prims>
  static __device__ __forceinline__ void run(
      Prims& prims, const Hier2DContext<T>& ctx) {
    const int stride = ctx.L / (2 * ctx.N);
    // Combined RS+AG wave interleaving requires that a send never waits for a
    // (NCCL_STEPS + 1)-th intra credit before an intervening receive can release a slot.
    // This holds for 2*N < NCCL_STEPS and for the 4-node x 8-device geometry
    // (2*N == NCCL_STEPS && L == NCCL_STEPS, where the 8th slot is immediately drained
    // by RS j=L-1 at the next sub-step); larger L at 4 nodes runs separate RS/AG phases.
    const bool combinedOk = (ctx.N <= (NCCL_STEPS - 2)) && (stride >= 1) &&
        ((2 * ctx.N < NCCL_STEPS) || (2 * ctx.N == NCCL_STEPS && ctx.L == NCCL_STEPS));
    if (combinedOk) {
      // Phase-stagger RS waves k=0..N-1 at shift = k*stride and AG waves a=0..N-1
      // at shift = (N+a)*stride - 1 so RS (j=L-1) and AG (j=0) net ops land on
      // disjoint, evenly spaced sub-steps while preserving strict RS(g) -> AG(g)
      // in-place completion order.
      const int totalTicks = ctx.nGrids + (2 * ctx.N - 1);
      #pragma unroll 1
      for (int t = 0; t <= totalTicks; t++) {
        #pragma unroll 1
        for (int s = 0; s < ctx.L; s++) {
          #pragma unroll 1
          for (int k = 0; k < ctx.N; k++) {
            int j = s - k * stride;
            int gRs = t - k;
            if (j < 0) { j += ctx.L; gRs -= 1; }
            if (gRs < 0 || gRs >= ctx.nGrids) continue;
            Hier2DStep<false>::template run<true>(prims, ctx, gRs, k, j);
          }
          #pragma unroll 1
          for (int a = 0; a < ctx.N; a++) {
            int j = s - ((ctx.N + a) * stride - 1);
            int gAg = t - (ctx.N + a);
            if (j < 0) { j += ctx.L; gAg -= 1; }
            if (gAg < 0 || gAg >= ctx.nGrids) continue;
            Hier2DStep<true>::template run<true>(prims, ctx, gAg, a, j);
          }
        }
      }
    } else {
      hier2dRunPhase<false, true>(prims, ctx);
      hier2dRunPhase<true, true>(prims, ctx);
    }
  }
};

////////////////////////////////////////////////////////////////////////////////
// 2. 512B bulk copy/reduce and SimpleBulk / SimpleBulkAR primitive
////////////////////////////////////////////////////////////////////////////////

// 512B bulk reduce/copy inner loop using cache-global bulk loads and stores
// (BulkFetch128<BULK_LOAD_CP_CG> / BulkStore128<BULK_STORE_CP_CG>, matching
// native common_kernel.h). Remote ICN stores are issued before local stores
// so peer transfers start draining while local memory writes complete.
template<class FUNC, typename T, int UNROLL, int NSRCS, int NDSTS,
  bool HAS_DST, bool SEND_NET, bool SEND_INTRA, int RTMD>
__device__ __forceinline__ void hier2dReduceCopy512B(int w, const int nw,
    FUNC fn, bool preOpSrc0, bool postOp, const T** s, T** d, const int elemOffset, const int Npack) {
  const int V4_ELEMS = RMT_BULK_V4_ELEMS;
  const int netSendIdx = HAS_DST ? 1 : 0;
  const int intraSendIdx = (HAS_DST ? 1 : 0) + (SEND_NET ? 1 : 0);
  if (w >= Npack) return;
  const int inc = nw * UNROLL * V4_ELEMS;
  int offset = w * UNROLL * V4_ELEMS;
  int nMainLoops = Npack - nw;
  int nOptLoops = (nMainLoops > 0) ? (nMainLoops / (2 * nw) * (2 * nw)) : 0;

  const T* srcs[NSRCS];
  #pragma unroll
  for (int i = 0; i < NSRCS; i++) srcs[i] = s[i] + elemOffset + offset;
  T* dsts[NDSTS];
  #pragma unroll
  for (int i = 0; i < NDSTS; i++) dsts[i] = d[i] + elemOffset + offset;

  Pack128 vals[2][NSRCS][UNROLL];
  #pragma unroll
  for (int u = 0; u < UNROLL; ++u) {
    #pragma unroll
    for (int i = 0; i < NSRCS; i++) {
      BulkFetch128<BULK_LOAD_CP_CG>(vals[0][i][u], srcs[i] + u * V4_ELEMS);
    }
  }
  if (preOpSrc0) {
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) BULK_MULTI128<FUNC, T>().preOp(fn, vals[0][0][u]);
  }

  while (w < nOptLoops) {
    #pragma unroll
    for (int phase0 = 0; phase0 < 2; ++phase0) {
      int phase1 = (phase0 + 1) & 1;
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        #pragma unroll
        for (int i = 0; i < NSRCS; i++) {
          BulkFetch128<BULK_LOAD_CP_CG>(vals[phase1][i][u], srcs[i] + inc + u * V4_ELEMS);
        }
      }
      if (preOpSrc0) {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) BULK_MULTI128<FUNC, T>().preOp(fn, vals[phase1][0][u]);
      }
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        #pragma unroll
        for (int i = 1; i < NSRCS; i++) {
          BULK_MULTI128<FUNC, T>()(fn, vals[phase0][0][u], vals[phase0][i][u]);
        }
      }
      if (postOp) {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) BULK_MULTI128<FUNC, T>().postOp(fn, vals[phase0][0][u]);
      }
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        if (SEND_INTRA) {
          RemoteBulkStore128<RMT_BULK_CP_C, RTMD>(dsts[intraSendIdx] + u * V4_ELEMS, vals[phase0][0][u]);
        }
        if (SEND_NET) {
          BulkStore128<BULK_STORE_CP_CG>(dsts[netSendIdx] + u * V4_ELEMS, vals[phase0][0][u]);
        }
        if (HAS_DST) {
          BulkStore128<BULK_STORE_CP_CG>(dsts[0] + u * V4_ELEMS, vals[phase0][0][u]);
        }
      }
      #pragma unroll
      for (int i = 0; i < NSRCS; i++) srcs[i] += inc;
      #pragma unroll
      for (int i = 0; i < NDSTS; i++) dsts[i] += inc;
      w += nw;
    }
  }

  while (w < Npack) {
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      #pragma unroll
      for (int i = 1; i < NSRCS; i++) {
        BULK_MULTI128<FUNC, T>()(fn, vals[0][0][u], vals[0][i][u]);
      }
    }
    if (postOp) {
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) BULK_MULTI128<FUNC, T>().postOp(fn, vals[0][0][u]);
    }
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      if (SEND_INTRA) {
        RemoteBulkStore128<RMT_BULK_CP_C, RTMD>(dsts[intraSendIdx] + u * V4_ELEMS, vals[0][0][u]);
      }
      if (SEND_NET) {
        BulkStore128<BULK_STORE_CP_CG>(dsts[netSendIdx] + u * V4_ELEMS, vals[0][0][u]);
      }
      if (HAS_DST) {
        BulkStore128<BULK_STORE_CP_CG>(dsts[0] + u * V4_ELEMS, vals[0][0][u]);
      }
    }
    w += nw;
    if (w < Npack) {
      #pragma unroll
      for (int i = 0; i < NSRCS; i++) srcs[i] += inc;
      #pragma unroll
      for (int i = 0; i < NDSTS; i++) dsts[i] += inc;
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        #pragma unroll
        for (int i = 0; i < NSRCS; i++) {
          BulkFetch128<BULK_LOAD_CP_CG>(vals[0][i][u], srcs[i] + u * V4_ELEMS);
        }
      }
      if (preOpSrc0) {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) BULK_MULTI128<FUNC, T>().preOp(fn, vals[0][0][u]);
      }
    }
  }
}

// Cold out-of-line helper for the 1/P mismatched-alignment step of odd-stride
// narrow-type (int8/uint8/half/bf16) AG/RS (e.g. 3N 2^k half). Kept __noinline__
// to keep the aligned 512B hot path compact and avoid unnecessary register pressure.
template<class FUNC, typename T, int NSRCS, int NDSTS>
__device__ __noinline__ void hier2dReduceOrCopyUnalignedSlow(
    const int tid, const int nworkers, const int w, const int nw, const int t,
    FUNC fn, bool preOpSrc0, bool postOp, const T** srcs, T** dsts, int Nrem, int baseAlign) {
  int offset = 0;
  if (sizeof(T) <= 2 && NSRCS == 1) {
    // AG k=0, j=0 odd-stride step (int8/uint8/half/bf16): src0 is 4B-aligned,
    // all dsts share dAlign in {1,2,3} with (4 - dAlign) divisible by sizeof(T).
    const int dAlign = ptrAlign4B(dsts[0]);
    const int peelBytes = (4 - dAlign) & 3;
    bool dstsSame = (baseAlign == 0) && (dAlign != 0) && (peelBytes % (int)sizeof(T) == 0) &&
        !preOpSrc0 && !postOp;
    #pragma unroll
    for (int i = 1; i < NDSTS; i++) dstsSame &= (ptrAlign4B(dsts[i]) == dAlign);
    const int Nbytes = Nrem * (int)sizeof(T);
    if (dstsSame && Nbytes >= 8) {
      const int peel = peelBytes / (int)sizeof(T);
      if (tid < peel) {
        T v = vFetch(srcs[0] + tid);
        #pragma unroll
        for (int i = 0; i < NDSTS; i++) vStore(dsts[i] + tid, v);
      }
      const int shift = peelBytes * 8;
      const int rshift = 32 - shift;
      const int nWords = (Nbytes - 4) / 4; // Guarantees s32[idx+1] stays strictly in-bounds.
      const uint32_t* s32 = reinterpret_cast<const uint32_t*>(srcs[0]);
      uint32_t* d32[NDSTS];
      #pragma unroll
      for (int i = 0; i < NDSTS; i++) d32[i] = reinterpret_cast<uint32_t*>(dsts[i] + peel);
      for (int idx = tid; idx < nWords; idx += nworkers) {
        const uint32_t lo = __ppu_global_load_volatile_b32(s32 + idx);
        const uint32_t hi = __ppu_global_load_volatile_b32(s32 + idx + 1);
        const uint32_t val = (lo >> shift) | (hi << rshift);
        #pragma unroll
        for (int i = 0; i < NDSTS; i++) {
          __ppu_global_store_volatile_b32(d32[i] + idx, val);
        }
      }
      const int done = (peelBytes + nWords * 4) / (int)sizeof(T);
      offset = done;
      Nrem -= done;
      if (Nrem == 0) return;
      ReduceCopyMulti<FUNC, T, 1, NSRCS, NSRCS, NDSTS, NDSTS>(
          w, nw, t, fn, preOpSrc0, postOp, NSRCS, srcs, NDSTS, dsts, offset, Nrem);
      return;
    }
  } else if (sizeof(T) == 2 && NDSTS == 1) {
    // RS k=N-1, j=L-1 odd-stride step: all srcs are 2 mod 4, dst0 is 4B-aligned.
    bool srcs2 = (baseAlign == 2) && (ptrAlign4B(dsts[0]) == 0);
    #pragma unroll
    for (int i = 1; i < NSRCS; i++) srcs2 &= (ptrAlign4B(srcs[i]) == 2);
    if (srcs2 && Nrem >= 8) {
      // Peel 2 elements (4B) so (srcs[i] + 1) is 4B-aligned and strictly in-bounds.
      if (tid < 2) {
        T v = vFetch(srcs[0] + tid);
        if (preOpSrc0) v = FuncTraits<FUNC>().preOp(fn, v);
        #pragma unroll
        for (int i = 1; i < NSRCS; i++) v = fn(v, vFetch(srcs[i] + tid));
        if (postOp) v = FuncTraits<FUNC>().postOp(fn, v);
        vStore(dsts[0] + tid, v);
      }
      const uint32_t* s32[NSRCS];
      #pragma unroll
      for (int i = 0; i < NSRCS; i++) s32[i] = reinterpret_cast<const uint32_t*>(srcs[i] + 1);
      uint32_t* d32 = reinterpret_cast<uint32_t*>(dsts[0] + 2);
      const int nPacks = (Nrem - 4) / 4; // 4 T (8B) per pack; max read index <= N-1.
      for (int p = tid; p < nPacks; p += nworkers) {
        PackType acc;
        {
          const uint32_t w0 = __ppu_global_load_volatile_b32(s32[0] + 2 * p);
          const uint32_t w1 = __ppu_global_load_volatile_b32(s32[0] + 2 * p + 1);
          const uint32_t w2 = __ppu_global_load_volatile_b32(s32[0] + 2 * p + 2);
          const uint32_t lo = (w0 >> 16) | (w1 << 16);
          const uint32_t hi = (w1 >> 16) | (w2 << 16);
          acc = ((PackType)hi << 32) | (PackType)lo;
          if (preOpSrc0) acc = MULTI<FUNC, T>().preOp(fn, acc);
        }
        #pragma unroll
        for (int i = 1; i < NSRCS; i++) {
          const uint32_t w0 = __ppu_global_load_volatile_b32(s32[i] + 2 * p);
          const uint32_t w1 = __ppu_global_load_volatile_b32(s32[i] + 2 * p + 1);
          const uint32_t w2 = __ppu_global_load_volatile_b32(s32[i] + 2 * p + 2);
          const uint32_t lo = (w0 >> 16) | (w1 << 16);
          const uint32_t hi = (w1 >> 16) | (w2 << 16);
          const PackType cur = ((PackType)hi << 32) | (PackType)lo;
          acc = MULTI<FUNC, T>()(fn, acc, cur);
        }
        if (postOp) acc = MULTI<FUNC, T>().postOp(fn, acc);
        __ppu_global_store_volatile_b32(d32 + 2 * p, (uint32_t)(acc & 0xffffffffu));
        __ppu_global_store_volatile_b32(d32 + 2 * p + 1, (uint32_t)(acc >> 32));
      }
      const int done = 2 + nPacks * 4;
      offset = done;
      Nrem -= done;
      if (Nrem == 0) return;
      ReduceCopyMulti<FUNC, T, 1, NSRCS, NSRCS, NDSTS, NDSTS>(
          w, nw, t, fn, preOpSrc0, postOp, NSRCS, srcs, NDSTS, dsts, offset, Nrem);
      return;
    }
  }
  ReduceCopyMulti<FUNC, T, 1, NSRCS, NSRCS, NDSTS, NDSTS>(
      w, nw, t, fn, preOpSrc0, postOp, NSRCS, srcs, NDSTS, dsts, offset, Nrem);
}

// Fast aligned/peeled/shifted reduce-or-copy using cache-global 512B bulk ops:
// 1. All pointers 4B-aligned: warp-balanced 512B bulk main loop + 512B tail.
// 2. All pointers share the same non-zero (addr & 3) [e.g. odd-stride narrow-type
//    AG/RS]: peel <= 3 leading bytes so pointers become 4B-aligned, then run 512B bulk.
// 3. Mismatched (addr & 3) between user buffer and FIFO: dispatch to the out-of-line
//    shifted 32b/64b copy/reduce helper.
template<int UNROLL, class FUNC, typename T, int NSRCS, int NDSTS,
  bool HAS_DST, bool SEND_NET, bool SEND_INTRA, int RTMD>
__device__ __forceinline__ void hier2dReduceOrCopy(const int tid, const int nworkers,
    FUNC fn, bool preOpSrc0, bool postOp, const T** srcs, T** dsts, int N) {
  int Nrem = N;
  if (Nrem <= 0) return;

  const int w = tid / WARP_SIZE;
  const int nw = nworkers / WARP_SIZE;
  const int t = tid % WARP_SIZE;
  int offset = 0;

  int align4B = 0;
  #pragma unroll
  for (int i = 0; i < NSRCS; i++) align4B |= ptrAlign4B(srcs[i]);
  #pragma unroll
  for (int i = 0; i < NDSTS; i++) align4B |= ptrAlign4B(dsts[i]);

  if (sizeof(T) < 4) {
    if (align4B != 0) {
      const int baseAlign = ptrAlign4B(srcs[0]);
      bool allSame = (baseAlign != 0);
      #pragma unroll
      for (int i = 1; i < NSRCS; i++) allSame &= (ptrAlign4B(srcs[i]) == baseAlign);
      #pragma unroll
      for (int i = 0; i < NDSTS; i++) allSame &= (ptrAlign4B(dsts[i]) == baseAlign);

      const int peelBytes = (4 - baseAlign) & 3;
      if (allSame && (peelBytes % (int)sizeof(T) == 0)) {
        const int peel = peelBytes / (int)sizeof(T);
        if (Nrem > peel) {
          if (tid < peel) {
            T v = vFetch(srcs[0] + tid);
            if (preOpSrc0) v = FuncTraits<FUNC>().preOp(fn, v);
            #pragma unroll
            for (int i = 1; i < NSRCS; i++) v = fn(v, vFetch(srcs[i] + tid));
            if (postOp) v = FuncTraits<FUNC>().postOp(fn, v);
            #pragma unroll
            for (int i = 0; i < NDSTS; i++) vStore(dsts[i] + tid, v);
          }
          offset = peel;
          Nrem -= peel;
          align4B = 0;
        }
      }
      if (align4B != 0) {
        hier2dReduceOrCopyUnalignedSlow<FUNC, T, NSRCS, NDSTS>(
            tid, nworkers, w, nw, t, fn, preOpSrc0, postOp, srcs, dsts, Nrem, baseAlign);
        return;
      }
    }
  }

  if (align4B == 0) {
    // Round Npack down to a multiple of nw so no single warp executes an unbalanced
    // UNROLL-sized straggler iteration; the UNROLL=1 pass finishes the tail in parallel.
    int Npack = (Nrem / (nw * RMT_BULK_V4_ELEMS * UNROLL)) * nw;
    int Nelem = Npack * (RMT_BULK_V4_ELEMS * UNROLL);
    if (Npack > 0) {
      hier2dReduceCopy512B<FUNC, T, UNROLL, NSRCS, NDSTS, HAS_DST, SEND_NET, SEND_INTRA, RTMD>(
          w, nw, fn, preOpSrc0, postOp, srcs, dsts, offset, Npack);
      Nrem -= Nelem;
      if (Nrem == 0) return;
      offset += Nelem;
    }

    Npack = Nrem / RMT_BULK_V4_ELEMS;
    Nelem = Npack * RMT_BULK_V4_ELEMS;
    if (Npack > 0) {
      hier2dReduceCopy512B<FUNC, T, 1, NSRCS, NDSTS, HAS_DST, SEND_NET, SEND_INTRA, RTMD>(
          w, nw, fn, preOpSrc0, postOp, srcs, dsts, offset, Npack);
      Nrem -= Nelem;
      if (Nrem == 0) return;
      offset += Nelem;
    }
  }

  const int uScal = (UNROLL > 4 ? 4 : UNROLL) * PACKELEMS / 2;
  int Nelem = (Nrem / (uScal * WARP_SIZE)) * (uScal * WARP_SIZE);
  if (Nelem > 0) {
    ReduceCopyMulti<FUNC, T, uScal, NSRCS, NSRCS, NDSTS, NDSTS>(
        w, nw, t, fn, preOpSrc0, postOp, NSRCS, srcs, NDSTS, dsts, offset, Nelem);
    Nrem -= Nelem;
    if (Nrem == 0) return;
    offset += Nelem;
  }
  ReduceCopyMulti<FUNC, T, 1, NSRCS, NSRCS, NDSTS, NDSTS>(
      w, nw, t, fn, preOpSrc0, postOp, NSRCS, srcs, NDSTS, dsts, offset, Nrem);
}

// Persistent 2D ring primitive holding both intra-node ICN connectors and
// direct local-affinity inter-node rail connectors across all grids without
// per-grid teardown or buffer slimming.
template<typename T, typename RedOp, int UNROLL, int RTMD>
class Hier2DPrims {
  // Lane assignments: warp 0 handles wait/pointer setup in parallel across
  // distinct threads, while the final warp (nthreads - WARP_SIZE .. nthreads - 1)
  // serves as the dedicated post warp overlapping fences with the next step.
  enum {
    TID_RECV_INTRA_WAIT = 0,
    TID_RECV_NET_WAIT   = 1,
    TID_SRC_PTR         = 2,
    TID_SEND_INTRA_WAIT = 8,
    TID_SEND_NET_WAIT   = 9,
    TID_DST_PTR         = 10,
    POST_RECV_INTRA_OFF = 16,
    POST_RECV_NET_OFF   = 15,
    POST_SEND_INTRA_OFF = 8,
    POST_SEND_NET_OFF   = 7
  };

  struct ncclConnInfo* conn = nullptr;
  volatile uint64_t* connHeadPtr = nullptr;
  volatile uint64_t* connTailPtr = nullptr;
  volatile int* connSizesFifoPtr = nullptr;
  uint64_t connHeadCache = 0;
  uint64_t connTailCache = 0;
  uint64_t step = 0;
  char* buff = nullptr;

  const int tid;
  const int nworkers;
  const int nthreads;
  int stepBytes;
  const T** srcs;
  T** dsts;
  struct ncclKernelComm* comm;
  RedOp redOp;

  uint32_t spins = 0;
  uint32_t hangSpins = 0;
  uint32_t abort = 0;

  __device__ __forceinline__ void barrier() {
    __ppu_barrier_sync(1, nthreads);
  }
  __device__ __forceinline__ void subBarrier() {
    __ppu_barrier_sync(2, nworkers);
  }

  __device__ __forceinline__ void loadRecvWait(struct ncclConnInfo* connInfo) {
    conn = connInfo;
    step = volatileLoadU64(reinterpret_cast<volatile uint64_t*>(&conn->step));
    buff = (char*)conn->buffs[NCCL_PROTO_SIMPLE];
    connTailPtr = conn->tail;
    connTailCache = volatileLoadU64(connTailPtr);
  }
  __device__ __forceinline__ void loadRecvPost(struct ncclConnInfo* connInfo) {
    conn = connInfo;
    step = volatileLoadU64(reinterpret_cast<volatile uint64_t*>(&conn->step));
    connHeadPtr = conn->head;
    volatileStoreU64(connHeadPtr, step);
  }
  __device__ __forceinline__ void loadSendWait(struct ncclConnInfo* connInfo) {
    conn = connInfo;
    step = volatileLoadU64(reinterpret_cast<volatile uint64_t*>(&conn->step));
    buff = (char*)conn->buffs[NCCL_PROTO_SIMPLE];
    connHeadPtr = conn->head;
    connHeadCache = volatileLoadU64(connHeadPtr);
    connSizesFifoPtr = conn->sizesFifo;
  }
  __device__ __forceinline__ void loadSendPost(struct ncclConnInfo* connInfo) {
    conn = connInfo;
    step = volatileLoadU64(reinterpret_cast<volatile uint64_t*>(&conn->step));
    connTailPtr = conn->tail;
  }

  template<int IDX>
  __device__ __forceinline__ void waitRecv(int slotByteOff) {
    hangSpins = spins = 0;
    while (connTailCache < step + 1) {
      connTailCache = volatileLoadU64(connTailPtr);
      if (checkAbort(comm, spins, abort, hangSpins)) break;
    }
    srcs[IDX] = reinterpret_cast<const T*>(buff + (step % NCCL_STEPS) * stepBytes + slotByteOff);
    step += 1;
  }

  template<int IDX>
  __device__ __forceinline__ void waitSend(int nbytes, int slotByteOff) {
    hangSpins = spins = 0;
    while (connHeadCache + NCCL_STEPS < step + 1) {
      connHeadCache = volatileLoadU64(connHeadPtr);
      if (checkAbort(comm, spins, abort, hangSpins)) break;
    }
    char* slotBase = buff + (step % NCCL_STEPS) * stepBytes;
    if (connSizesFifoPtr) {
      const int wireBytes = (nbytes > 0 && slotByteOff > 0) ? ((nbytes + slotByteOff + 3) & ~3) : nbytes;
      if (nbytes > 0 && slotByteOff > 0) {
        // Zero prefix and rounded-up trailing padding bytes so stale FIFO contents are never transmitted.
        for (int b = 0; b < slotByteOff; b++) slotBase[b] = 0;
        for (int b = slotByteOff + nbytes; b < wireBytes; b++) slotBase[b] = 0;
      }
      connSizesFifoPtr[step % NCCL_STEPS] = wireBytes;
    }
    dsts[IDX] = reinterpret_cast<T*>(slotBase + slotByteOff);
    step += 1;
  }

  __device__ __forceinline__ void postRecv() {
    step += 1;
    volatileStoreU64(connHeadPtr, step);
  }

  __device__ __forceinline__ void postSend() {
    step += 1;
    volatileStoreU64(connTailPtr, step);
  }

 public:
  __device__ __forceinline__ Hier2DPrims(
      int tid, int nworkers, int nthreads, const struct ncclHier2D* hier,
      struct ncclKernelComm* comm, uint64_t redOpArg, struct ncclShmemGroup* groups)
      : tid(tid),
        nworkers(nworkers),
        nthreads(nthreads),
        stepBytes(comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS),
        srcs((const T**)groups[0].srcs),
        dsts((T**)groups[0].dsts),
        comm(comm),
        redOp(redOpArg) {
    barrier();
    struct ncclDevChannelPeer** peers = getShmemPtr(comm)->channel.peers;
    const int netStep = (hier->netStepBytes > 0) ? hier->netStepBytes : stepBytes;
    if (tid == TID_RECV_INTRA_WAIT) loadRecvWait(&peers[hier->intraPrev]->recv[0]);
    else if (tid == TID_RECV_NET_WAIT) { stepBytes = netStep; loadRecvWait(hier->devRailConns + 0); }
    else if (tid == TID_SEND_INTRA_WAIT) loadSendWait(&peers[hier->intraNext]->send[0]);
    else if (tid == TID_SEND_NET_WAIT) { stepBytes = netStep; loadSendWait(hier->devRailConns + 1); }
    else if (tid == nthreads - POST_RECV_INTRA_OFF) loadRecvPost(&peers[hier->intraPrev]->recv[0]);
    else if (tid == nthreads - POST_RECV_NET_OFF) loadRecvPost(hier->devRailConns + 0);
    else if (tid == nthreads - POST_SEND_INTRA_OFF) loadSendPost(&peers[hier->intraNext]->send[0]);
    else if (tid == nthreads - POST_SEND_NET_OFF) loadSendPost(hier->devRailConns + 1);
  }

  __device__ __forceinline__ ~Hier2DPrims() {
    if (tid == nthreads - POST_RECV_INTRA_OFF || tid == nthreads - POST_RECV_NET_OFF ||
        tid == nthreads - POST_SEND_INTRA_OFF || tid == nthreads - POST_SEND_NET_OFF) {
      volatileStoreU64(reinterpret_cast<volatile uint64_t*>(&conn->step), step);
    }
    barrier();
  }

  template<bool RECV_INTRA, bool RECV_NET, bool SEND_INTRA, bool SEND_NET, bool HAS_SRC, bool HAS_DST,
           bool FENCE_LOCAL = false>
  __device__ __forceinline__ void stepOp(
      const T* srcPtr, T* dstPtr, int nelem, bool postOp, bool preOp = HAS_SRC, int slotByteOff = 0) {
    constexpr int nsrcs = (HAS_SRC ? 1 : 0) + (RECV_INTRA ? 1 : 0) + (RECV_NET ? 1 : 0);
    constexpr int ndsts = (HAS_DST ? 1 : 0) + (SEND_NET ? 1 : 0) + (SEND_INTRA ? 1 : 0);
    constexpr int intraRecvIdx = HAS_SRC ? 1 : 0;
    constexpr int netRecvIdx = (HAS_SRC ? 1 : 0) + (RECV_INTRA ? 1 : 0);
    constexpr int effUnroll = (nsrcs == 1 && sizeof(T) < 8) ? 4 : ((nsrcs >= 3 && UNROLL > 2) ? 2 : UNROLL);
    const int off = (sizeof(T) < 4) ? slotByteOff : 0;

    if (tid < nworkers) {
      if (HAS_SRC && tid == TID_SRC_PTR) srcs[0] = srcPtr;
      if (RECV_INTRA && tid == TID_RECV_INTRA_WAIT) waitRecv<intraRecvIdx>(off);
      if (RECV_NET && tid == TID_RECV_NET_WAIT) waitRecv<netRecvIdx>(off);
      if (HAS_DST && tid == TID_DST_PTR) dsts[0] = dstPtr;
      if (SEND_INTRA && tid == TID_SEND_INTRA_WAIT) waitSend<(HAS_DST ? 1 : 0) + (SEND_NET ? 1 : 0)>(nelem * (int)sizeof(T), off);
      if (SEND_NET && tid == TID_SEND_NET_WAIT) waitSend<(HAS_DST ? 1 : 0)>(nelem * (int)sizeof(T), off);
      if (nelem > 0) {
        subBarrier();
        hier2dReduceOrCopy<effUnroll, RedOp, T, nsrcs, ndsts, HAS_DST, SEND_NET, SEND_INTRA, RTMD>(
            tid, nworkers, redOp, preOp, postOp, srcs, dsts, nelem);
        if (FENCE_LOCAL) __threadfence();
      }
    }
    barrier();
    // Dedicated post warp runs receive-credit release before the system uncacheable
    // fence and send-tail publication, overlapping fence latency with the next step's
    // worker warps while preserving FIFO ordering on both ICN and GDRDMA paths.
    if (tid >= nworkers) {
      if (RECV_INTRA && tid == nthreads - POST_RECV_INTRA_OFF) postRecv();
      if (RECV_NET && tid == nthreads - POST_RECV_NET_OFF) postRecv();
      if (SEND_INTRA || SEND_NET) {
        if (nelem > 0 && tid == nthreads - POST_SEND_INTRA_OFF) __ppu_threadfence_system_uncache();
        __syncwarp();
        if (SEND_INTRA && tid == nthreads - POST_SEND_INTRA_OFF) postSend();
        if (SEND_NET && tid == nthreads - POST_SEND_NET_OFF) postSend();
      }
    }
  }
};

////////////////////////////////////////////////////////////////////////////////
// 3. Collective entry point
////////////////////////////////////////////////////////////////////////////////

// Unified rail-aligned 2D hierarchical Ring for AllGather, ReduceScatter, and
// AllReduce across arbitrary N >= 2 nodes (up to NCCL_STEPS) and L local devices,
// reusing the exact same 4 persistent Hier2D connectors with zero scratch HBM.
template<ncclFunc_t Func, typename T, typename RedOp, int UNROLL, int RTMD>
__device__ __forceinline__ void runHier2DRing(struct ncclDevWorkColl* work) {
  const int tid = threadIdx.x;
  const int nthreads = work->nWarps * WARP_SIZE;
  const int nworkers = (work->nWarps - 1) * WARP_SIZE;

  struct ncclKernelComm* comm = getShmemComm(work);
  struct ncclShmemData* shmem = getShmemPtr(comm);
  const struct ncclHier2D* hier = &shmem->channel.hier2d;
  const Hier2DContext<T> ctx = hier2dMakeContext<Func, T>(work, comm, hier, shmem);

  Hier2DPrims<T, RedOp, UNROLL, RTMD> prims(
      tid, nworkers, nthreads, hier, comm, work->redOpArg, shmem->groups);

  Hier2DSchedule<Func>::run(prims, ctx);
}

} // namespace
#endif
