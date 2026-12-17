/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _PCCL_DEVICE_GIN_PROXY_H_
#define _PCCL_DEVICE_GIN_PROXY_H_

//#include <config.h>

#include <cstdint>
#include <hggc_runtime.h>
#include "pccl.h"
#if defined(PCCL_HAS_SDK_HEADER_REFACTOR)
#include <sail/cooperative_groups.h>
#else
#include <cooperative_groups.h>
#endif
#include "pccl_device/gin/gin_device_common.h"
#include "pccl_device/utility.h"
#include "../gin_device_host_common.h"
#include "gin_proxy_device_host_common.h"

struct pcclGinCpuProxyRequest {
  int peer;
  uint32_t nextGfdIdx;
  uint32_t issuedGets;
};
static_assert(sizeof(pcclGinCpuProxyRequest) <= sizeof(pcclGinRequest_t),
              "pcclGinCpuProxyRequest must fit in pcclGinRequest_t");

namespace pccl {
namespace gin {
namespace proxy {

// Chunk size for Gin Proxy GFD operations
static constexpr size_t DataChunkSize = 1ULL << 30;  // 1 GB

PCCL_DEVICE_INLINE uint32_t* queueIndex(pcclGinProxyGpuCtx_t* ctx, pcclGinProxyIndex kind, int peer) {
  return pccl::utility::loadConst(&ctx->pis) + kind * pccl::utility::loadConst(&ctx->nranks) + peer;
}

PCCL_DEVICE_INLINE uint64_t* signalMode(pcclGinProxyGpuCtx_t* ctx) {
  return reinterpret_cast<uint64_t*>(queueIndex(ctx, pcclGinProxyIndexCount, 0));
}

PCCL_DEVICE_INLINE uint64_t* signalOffsets(pcclGinProxyGpuCtx_t* ctx) {
  return signalMode(ctx) + 1;
}

template <bool Timed>
PCCL_DEVICE_INLINE pcclResult_t waitForGfdComplete(pcclGinProxyGpuCtx_t* proxyCtx, uint32_t pe,
                                                  uint32_t nextGfdIdx, hggc::memory_order ord, uint32_t* abortFlag,
                                                  uint64_t start, uint64_t timeoutCycles) {
  hggc::atomic_ref<uint32_t, hggc::thread_scope_system> ci(pccl::utility::loadConst(&proxyCtx->cis)[pe]);
  uint32_t steps = 0;
#pragma unroll 1
  while (!pccl::utility::rollingLessEq<uint32_t>(nextGfdIdx, ci.load(ord))) {
    if (Timed && clock64() - start >= timeoutCycles) return pcclTimeout;
    // Let the caller suppress follow-up flushes and visibility updates on abort.
    if (pccl::utility::testAbort(abortFlag, steps)) return pcclInProgress;
  }
  return pcclSuccess;
}

template <typename Coop, bool Timed = false>
PCCL_DEVICE_INLINE pcclResult_t postGfd(Coop coop, pcclGinProxyGpuCtx_t* proxyCtx, pcclGinProxyGfdShort_t* gfd,
                                       uint32_t pe, bool extended, uint32_t* flushIdx = nullptr, bool isGet = false,
                                       uint32_t* abortFlag = nullptr, uint64_t start = 0, uint64_t timeoutCycles = 0) {
  using pccl::utility::loadConst;
  hggc::atomic_ref<uint32_t, hggc::thread_scope_system> pi(loadConst(&proxyCtx->pis)[pe]);
  hggc::atomic_ref<uint32_t, hggc::thread_scope_system> ci(loadConst(&proxyCtx->cis)[pe]);
  pcclGinProxyGfd_t* q = &loadConst(&proxyCtx->queues)[pe * proxyCtx->queueSize];
  uint32_t queueSize = loadConst(&proxyCtx->queueSize);
  if (coop.thread_rank() == 0) {
    uint32_t idx;
    if (flushIdx) {
      // A flush issued by wait must be cancellable while the local queue is
      // full. Reserve only with a free slot, so timeout cannot leave a hole.
      uint32_t steps = 0;
      for (;;) {
        idx = pi.load(hggc::memory_order_relaxed);
        if (idx - ci.load(hggc::memory_order_acquire) < queueSize &&
            pi.compare_exchange_strong(idx, idx + 1, hggc::memory_order_relaxed, hggc::memory_order_relaxed)) break;
        if (Timed && clock64() - start >= timeoutCycles) return pcclTimeout;
        if (pccl::utility::testAbort(abortFlag, steps)) return pcclInProgress;
      }
      *flushIdx = idx;
    } else {
      idx = pi.fetch_add(1, hggc::memory_order_relaxed);
      if (extended) {
        hggc::atomic_ref<uint32_t, hggc::thread_scope_device> cachedCi(*queueIndex(proxyCtx, pcclGinProxyCachedCi, pe));
        uint32_t consumed = cachedCi.load(hggc::memory_order_acquire);
        if (queueSize <= idx - consumed) {
          do {
            consumed = ci.load(hggc::memory_order_acquire);
          } while (queueSize <= idx - consumed);
          cachedCi.store(consumed, hggc::memory_order_release);
        }
      } else {
        while (queueSize <= idx - ci.load(hggc::memory_order_acquire)) {}
      }
    }
    if (!extended) {
      gfd->qword[pcclGinProxyGfdHeader].header.version = 1;
      // Legacy progress threads wait for 16 valid qwords at the original stride.
      uint4 valid = {1, 0, 1, 0};
#pragma unroll
      for (int i = sizeof(*gfd) / sizeof(uint4); i < sizeof(*q) / sizeof(uint4); ++i) {
        __stwt((uint4*)&q[idx & (queueSize - 1)] + i, valid);
      }
    }
    idx &= queueSize - 1;
// 16 byte stores with the write-through cache hint
#pragma unroll
    for (uint8_t i = 0; i < sizeof(pcclGinProxyGfdShort_t) / sizeof(uint4); i++) {
      __stwt((uint4*)&q[idx] + i, ((uint4*)gfd)[i]);
    }
    if (isGet && extended) {
      hggc::atomic_ref<uint32_t, hggc::thread_scope_device> issued(*queueIndex(proxyCtx, pcclGinProxyIssuedGet, pe));
      issued.fetch_add(1, hggc::memory_order_release);
    }
  }
  return pcclSuccess;
}

template <typename T>
// Descriptor must be at least GWQ_GFD_SIZE bytes and it should be aligned
// Assumes little-endian, which is okay.
__device__ __forceinline__ void buildGfd(pcclGinProxyGfdShort_t* gfd, pcclGinProxyOp_t op, T srcVal,
                                         bool hasInline, size_t srcOff, pcclGinWindow_t srcHandle,
                                         size_t dstOff, pcclGinWindow_t dstHandle, size_t size,
                                         pcclGinCounter_t counterId, pcclGinSignal_t signalId,
                                         uint64_t signalVal, pcclGinWindow_t signalWindow,
                                         size_t signalOff) {

  for (int i = 0; i < pcclGinProxyGfdShortQwords; i++) {
    gfd->qword[i].raw = 1;
  }

  gfd->qword[pcclGinProxyGfdHeader].header.version = (uint64_t)PCCL_GIN_PROXY_GFD_VERSION;
  gfd->qword[pcclGinProxyGfdHeader].header.size = (uint64_t)size;
  gfd->qword[pcclGinProxyGfdHeaderExt].headerExt.op = (uint16_t)op;

  if (op & pcclGinProxyOpFlush) {
    return;
  }

  if (hasInline) {
    uint64_t srcValBits = 0;
    memcpy(&srcValBits, &srcVal, sizeof(T));
    gfd->qword[pcclGinProxyGfdInlineLow].inlineLow.inlineValLow = (uint32_t)srcValBits;
    if (sizeof(T) > 4)
      gfd->qword[pcclGinProxyGfdInlineLow].inlineLow.inlineValLow2 = (uint64_t)srcValBits >> 32;
    if (sizeof(T) > 6)
      gfd->qword[pcclGinProxyGfdInlineHigh].inlineHigh.inlineValHigh = (uint64_t)srcValBits >> 48;
  } else if (op & pcclGinProxyOpVASignal) {
    gfd->qword[pcclGinProxyGfdVASignalOff].vaSignalOff.vaSignalOff = (uint64_t)signalOff;
    gfd->qword[pcclGinProxyGfdVASignalHandle].vaSignalHandle.vaSignalHandle = (uint64_t)signalWindow;
  } else {
    gfd->qword[pcclGinProxyGfdSrcOff].srcOff.srcOff = (uint64_t)srcOff;
    gfd->qword[pcclGinProxyGfdSrcHandle].srcHandle.srcHandle = (uint64_t)srcHandle;
  }

  gfd->qword[pcclGinProxyGfdDstOff].dstOff.dstOff = (uint64_t)dstOff;
  gfd->qword[pcclGinProxyGfdDstHandle].dstHandle.dstHandle = (uint64_t)dstHandle;

  gfd->qword[pcclGinProxyGfdCompletion].completion.counterId = counterId;
  gfd->qword[pcclGinProxyGfdCompletion].completion.signalId = signalId;

  // The signal value is split between two qwords, as the signal value is a full 64 bits
  gfd->qword[pcclGinProxyGfdCompletion].completion.signalValLow = (uint16_t)signalVal;
  gfd->qword[pcclGinProxyGfdSignalVal].signalVal.signalValLow2 = (uint16_t)(signalVal >> 16);
  gfd->qword[pcclGinProxyGfdSignalVal].signalVal.signalValHigh = (uint32_t)(signalVal >> 32);
}

__device__ __forceinline__ void constructProxyOp(pcclGinProxyOp_t& op, bool isGet, bool isFlush, bool hasInline,
                                                 pcclGinSignalType signalType, pcclGinSignalOp_t signalOp,
                                                 bool hasCounter) {
  op = (pcclGinProxyOp_t)(0);
  if (isGet) {
    op = static_cast<pcclGinProxyOp_t>(static_cast<uint16_t>(op) | static_cast<uint16_t>(pcclGinProxyOpGet));
    return;
  }

  if (isFlush) {
    op = static_cast<pcclGinProxyOp_t>(static_cast<uint16_t>(op) | static_cast<uint16_t>(pcclGinProxyOpFlush));
    return;
  }

  if (signalType != PCCL_GIN_SIGNAL_TYPE_NONE) {
    switch (signalOp) {
      case pcclGinSignalInc:
        op = static_cast<pcclGinProxyOp_t>(static_cast<uint16_t>(op) | static_cast<uint16_t>(pcclGinProxyOpWithSignalInc));
        break;
      case pcclGinSignalAdd:
        op = static_cast<pcclGinProxyOp_t>(static_cast<uint16_t>(op) | static_cast<uint16_t>(pcclGinProxyOpWithSignalAdd));
        break;
      case pcclxGinSignalSet:
        op = static_cast<pcclGinProxyOp_t>(static_cast<uint16_t>(op) |
                                          static_cast<uint16_t>(pcclxGinProxyOpWithSignalSet));
        break;
      default:
        __builtin_unreachable();
    }
  }
  if (signalType == PCCL_GIN_SIGNAL_TYPE_VA) {
    op = static_cast<pcclGinProxyOp_t>(static_cast<uint16_t>(op) | static_cast<uint16_t>(pcclGinProxyOpVASignal));
    return;
  }
  op = static_cast<pcclGinProxyOp_t>(static_cast<uint16_t>(op) | static_cast<uint16_t>(pcclGinProxyOpPut));
  if (hasInline)
    op = static_cast<pcclGinProxyOp_t>(static_cast<uint16_t>(op) |
                                       static_cast<uint16_t>(pcclGinProxyOpWithInline));
  if (hasCounter)
    op = static_cast<pcclGinProxyOp_t>(static_cast<uint16_t>(op) |
                                       static_cast<uint16_t>(pcclGinProxyOpWithCounter));
}

template <typename Coop>
PCCL_DEVICE_INLINE void get(Coop coop, pcclGinProxyGpuCtx_t* proxyCtx, bool extended,
                            int peer, pcclGinWindow_t remoteWnd, size_t remoteOff,
                            pcclGinWindow_t localWnd, size_t localOff, size_t bytes,
                            pcclGinProxyGfdShort_t* desc) {
  using pccl::gin::proxy::DataChunkSize;
  while (bytes > 0) {
    size_t sendSize = min(bytes, DataChunkSize);
    pcclGinProxyOp_t op;
    constructProxyOp(op, /*isGet*/true, /*isFlush*/false, /*hasInline*/false, PCCL_GIN_SIGNAL_TYPE_NONE, pcclGinSignalInc, /*hasCounter*/false);
    pccl::gin::proxy::buildGfd(desc, op, /*srcVal*/0, /*hasInline*/false, remoteOff, remoteWnd,
                               localOff, localWnd, sendSize, /*counterId*/0, /*signalId*/0,
                               /*signalVal*/0, nullptr, 0);
    pccl::gin::proxy::postGfd<Coop>(coop, proxyCtx, desc, peer, extended, nullptr, true);
    bytes -= sendSize;
    remoteOff += sendSize;
    localOff += sendSize;
  }
}

template <typename Coop, typename T>
PCCL_DEVICE_INLINE void put(Coop coop, pcclGinProxyGfdShort_t* gfd, pcclGinProxyGpuCtx_t* proxyCtx, bool extended,
                            int peer, pcclGinWindow_t dstWnd, size_t dstOff, T srcVal,
                            bool hasInline, pcclGinWindow_t srcWnd, size_t srcOff, size_t bytes,
                            pcclGinSignalDescriptor signal, pcclGinSignalOp_t signalOp,
                            uint64_t signalVal, bool hasCounter, pcclGinCounter_t counterId,
                            hggc::thread_scope required, hggc::thread_scope given) {
  if ((int)given > (int)hggc::thread_scope_system) {
    hggc::atomic_thread_fence(hggc::memory_order_release, hggc::thread_scope_system);
  }

  using pccl::gin::proxy::DataChunkSize;
  while (bytes > DataChunkSize) {
    pcclGinProxyOp_t op;
    constructProxyOp(op, /*isGet*/false, /*isFlush*/false, /*hasInline*/false, PCCL_GIN_SIGNAL_TYPE_NONE, signalOp, /*hasCounter*/false);
    pccl::gin::proxy::buildGfd(gfd, op, /*srcVal*/0, /*hasInline*/false, srcOff, srcWnd,
                               dstOff, dstWnd, DataChunkSize, /*counterId*/0, /*signalId*/0,
                               /*signalVal*/0, nullptr, 0);
    pccl::gin::proxy::postGfd<Coop>(coop, proxyCtx, gfd, peer, extended);
    bytes -= DataChunkSize;
    srcOff += DataChunkSize;
    dstOff += DataChunkSize;
  }

  pcclGinSignalType putSignalType;
  uint64_t putSignalVal;
  pcclGinSignal_t putSignalId;
  switch (signal.type) {
    case PCCL_GIN_SIGNAL_TYPE_INDEXED:
      putSignalType = PCCL_GIN_SIGNAL_TYPE_INDEXED;
      putSignalVal = signalVal;
      putSignalId = signal.indexedSignal.signalId;
      break;
    case PCCL_GIN_SIGNAL_TYPE_VA: // VA signals must be in a separate GFD. Use no signal during first put.
    case PCCL_GIN_SIGNAL_TYPE_NONE:
      putSignalType = PCCL_GIN_SIGNAL_TYPE_NONE;
      putSignalVal = 0;
      putSignalId = 0;
      break;
    default:
      __builtin_unreachable();
  }
  if (hasInline || hasCounter || srcWnd != nullptr || putSignalType != PCCL_GIN_SIGNAL_TYPE_NONE) {
    pcclGinProxyOp_t op;
    constructProxyOp(op, /*isGet*/false, /*isFlush*/false, hasInline, putSignalType, signalOp, hasCounter);
    pccl::gin::proxy::buildGfd(gfd, op, srcVal, hasInline, srcOff, srcWnd, dstOff, dstWnd, bytes,
                              hasCounter ? counterId : 0, putSignalId, putSignalVal, nullptr, 0);
    pccl::gin::proxy::postGfd<Coop>(coop, proxyCtx, gfd, peer, extended);
  }

  // Handle additional GFD for VA signals.
  if (signal.type == PCCL_GIN_SIGNAL_TYPE_VA) {
    pcclGinProxyOp_t op;
    constructProxyOp(op, /*isGet*/false, /*isFlush*/false, /*hasInline*/false, PCCL_GIN_SIGNAL_TYPE_VA, signalOp, /*hasCounter*/false);
    pccl::gin::proxy::buildGfd(gfd, op, /*srcVal*/0, /*hasInline*/false, 0, nullptr,
                               0, nullptr, 0, 0, 0, signalVal, signal.vaSignal.signalWindow, signal.vaSignal.signalOffset);
    pccl::gin::proxy::postGfd<Coop>(coop, proxyCtx, gfd, peer, extended);
  }
}
}  // namespace proxy
}  // namespace gin
}  // namespace pccl

template <>
struct pcclGinApi_Get<PCCL_NET_DEVICE_GIN_PROXY> {
  template <typename Coop>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, int peer, pcclGinWindow_t remoteWin, size_t remoteOff,
                                      pcclGinWindow_t localWin, size_t localOff, size_t bytes,
                                      bool hasDescriptor, pcclGinDescriptorSmem* descriptor,
                                      uint32_t optFlags) {
    pcclGinProxyGfdShort_t tmpDesc;
    pcclGinProxyGfdShort_t* desc = hasDescriptor ? (pcclGinProxyGfdShort_t*)descriptor : &tmpDesc;
    pcclGinProxyGpuCtx_t* proxyCtx = &((pcclGinProxyGpuCtx_t*)ctx.handle)[ctx.contextId];
    pccl::gin::proxy::get<Coop>(coop, proxyCtx, ctx.ginExtendedContext, peer, remoteWin, remoteOff, localWin, localOff, bytes, desc);
  }
};

template<>
struct pcclGinApi_FlushAsync<PCCL_NET_DEVICE_GIN_PROXY> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, int peer, pcclGinRequest_t* outRequest, uint32_t optFlags) {
    using pccl::utility::loadConst;
    pcclGinCpuProxyRequest* req = reinterpret_cast<pcclGinCpuProxyRequest*>(outRequest);
    req->peer = peer;
    pcclGinProxyGpuCtx_t* proxyCtx = &((pcclGinProxyGpuCtx_t*)ctx.handle)[ctx.contextId];
    hggc::atomic_ref<uint32_t, hggc::thread_scope_system> pi(loadConst(&proxyCtx->pis)[peer]);
    // Snapshot the GET count before the producer frontier to include all
    // commands whose visibility we will claim on completion.
    if (ctx.ginExtendedContext) {
      hggc::atomic_ref<uint32_t, hggc::thread_scope_device> issued(
          *pccl::gin::proxy::queueIndex(proxyCtx, pcclGinProxyIssuedGet, peer));
      req->issuedGets = issued.load(hggc::memory_order_acquire);
    }
    req->nextGfdIdx = pi.load(hggc::memory_order_relaxed);
  }
};
template <>
struct pcclGinApi_Wait<PCCL_NET_DEVICE_GIN_PROXY> {
  template <bool Timed>
  PCCL_DEVICE_INLINE static pcclResult_t wait(pcclGinCtx ctx, pcclGinRequest_t& request, hggc::memory_order ord,
                                              uint32_t* abortFlag, uint64_t start, uint64_t timeoutCycles) {
    using namespace pccl::gin::proxy;
    auto& req = reinterpret_cast<pcclGinCpuProxyRequest&>(request);
    auto* proxyCtx = &static_cast<pcclGinProxyGpuCtx_t*>(ctx.handle)[ctx.contextId];
    pcclResult_t ret = waitForGfdComplete<Timed>(proxyCtx, req.peer, req.nextGfdIdx, ord, abortFlag, start, timeoutCycles);
    if (ret != pcclSuccess) return ret == pcclInProgress ? pcclSuccess : ret;
    using Index = hggc::atomic_ref<uint32_t, hggc::thread_scope_device>;
    uint32_t* visible = ctx.ginExtendedContext ? queueIndex(proxyCtx, pcclGinProxyVisibleGet, req.peer) : nullptr;
    if (!visible || pccl::utility::rollingLessThan<uint32_t>(Index(*visible).load(hggc::memory_order_acquire), req.issuedGets)) {
      pcclGinProxyGfdShort_t desc;
      uint32_t flushGfdIdx;
      buildGfd(&desc, pcclGinProxyOpFlush, 0, false, 0, nullptr, 0, nullptr, 0, 0, 0, 0, nullptr, 0);
      ret = postGfd<pcclCoopThread, Timed>(pcclCoopThread(), proxyCtx, &desc, ctx.rank, ctx.ginExtendedContext,
                                          &flushGfdIdx, false, abortFlag, start, timeoutCycles);
      if (ret != pcclSuccess) return ret == pcclInProgress ? pcclSuccess : ret;
      ret = waitForGfdComplete<Timed>(proxyCtx, ctx.rank, flushGfdIdx + 1, ord, abortFlag, start, timeoutCycles);
      if (visible && ret == pcclSuccess) Index(*visible).store(req.issuedGets, hggc::memory_order_release);
    }
    return ret == pcclInProgress ? pcclSuccess : ret;
  }

  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinRequest_t& request, bool,
                                      pcclGinDescriptorSmem*, hggc::memory_order ord, uint32_t* abortFlag) {
    (void)wait<false>(ctx, request, ord, abortFlag, 0, 0);
  }

  PCCL_DEVICE_INLINE static pcclResult_t call(pcclGinCtx ctx, pcclGinRequest_t& request, bool,
                                              pcclGinDescriptorSmem*, hggc::memory_order ord,
                                              uint32_t* abortFlag, uint64_t timeoutCycles) {
    return wait<true>(ctx, request, ord, abortFlag, clock64(), timeoutCycles);
  }
};

template <>
struct pcclGinApi_GetCounterPtr<PCCL_NET_DEVICE_GIN_PROXY> {
  PCCL_DEVICE_INLINE static uint64_t* call(pcclGinCtx ctx, pcclGinCounter_t counterId) {
    pcclGinProxyGpuCtx_t* proxyCtx = &((pcclGinProxyGpuCtx_t*)ctx.handle)[ctx.contextId];
    uint64_t* counter = pccl::utility::loadConst(&proxyCtx->counters) + counterId;
    return counter;
  }
};

template <>
struct pcclGinApi_ResetCounter<PCCL_NET_DEVICE_GIN_PROXY> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinCounter_t counterId) {
    pcclGinProxyGpuCtx_t* proxyCtx = &((pcclGinProxyGpuCtx_t*)ctx.handle)[ctx.contextId];
    uint64_t* counter = pccl::utility::loadConst(&proxyCtx->counters) + counterId;
    *counter = 0;
  }
};

template <>
struct pcclGinApi_GetSignalPtr<PCCL_NET_DEVICE_GIN_PROXY> {
  PCCL_DEVICE_INLINE static pcclGinOffsetPtr call(pcclGinCtx ctx, pcclGinSignal_t signalId) {
    pcclGinProxyGpuCtx_t* proxyCtx = &((pcclGinProxyGpuCtx_t*)ctx.handle)[ctx.contextId];
    uint64_t* signal = pccl::utility::loadConst(&proxyCtx->signals) + signalId;
    return {signal, ctx.ginExtendedContext ? pccl::gin::proxy::signalOffsets(proxyCtx)[signalId] : 0};
  }
};

template <>
struct pcclGinApi_ResetSignal<PCCL_NET_DEVICE_GIN_PROXY> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinSignalDescriptor signal) {
    pcclGinProxyGpuCtx_t* proxyCtx = &((pcclGinProxyGpuCtx_t*)ctx.handle)[ctx.contextId];
    if (signal.type == PCCL_GIN_SIGNAL_TYPE_VA) {
      auto window = signal.vaSignal.pcclWindow;
      size_t offset = signal.vaSignal.signalOffset - 4096 * size_t(pccl::utility::loadConst(&window->ginOffset4K));
      uint64_t* signalPtr = (uint64_t*)pcclGetLocalPointer(window, offset);
      *signalPtr = 0;
    } else {
      auto id = signal.indexedSignal.signalId;
      uint64_t* ptr = pccl::utility::loadConst(&proxyCtx->signals) + id;
      if (ctx.ginExtendedContext && pccl::utility::loadConst(pccl::gin::proxy::signalMode(proxyCtx))) {
        pccl::gin::proxy::signalOffsets(proxyCtx)[id] = hggc::atomic_ref<uint64_t>{*ptr}.load(hggc::memory_order_relaxed);
      } else {
        *ptr = 0;
      }
    }
  }
};

template <>
struct pcclGinApi_Flush<PCCL_NET_DEVICE_GIN_PROXY> {
  template <bool Timed, typename Coop>
  PCCL_DEVICE_INLINE static pcclResult_t flush(pcclGinCtx ctx, Coop coop, hggc::memory_order ord,
                                               uint32_t* abortFlag, uint64_t timeoutCycles) {
    uint64_t start = Timed ? clock64() : 0;
#pragma unroll 1
    for (int i = coop.thread_rank(); i < ctx.peerCount(); i += coop.size()) {
      int pe = ctx.peerAt(i);
      pcclGinRequest_t request;
      pcclGinApi_FlushAsync<PCCL_NET_DEVICE_GIN_PROXY>::call(ctx, pe, &request, pcclGinOptFlagsDefault);
      pcclResult_t ret = pcclGinApi_Wait<PCCL_NET_DEVICE_GIN_PROXY>::wait<Timed>(
          ctx, request, ord, abortFlag, start, timeoutCycles);
      if (ret != pcclSuccess) return ret;
    }
    return pcclSuccess;
  }

  template <typename Coop>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, hggc::memory_order ord, uint32_t* abortFlag) {
    (void)flush<false>(ctx, coop, ord, abortFlag, 0);
  }

  template <typename Coop>
  PCCL_DEVICE_INLINE static pcclResult_t call(pcclGinCtx ctx, Coop coop, hggc::memory_order ord,
                                              uint32_t* abortFlag, uint64_t timeoutCycles) {
    return flush<true>(ctx, coop, ord, abortFlag, timeoutCycles);
  }
};

template <>
struct pcclGinApi_Put<PCCL_NET_DEVICE_GIN_PROXY> {
  template <typename Coop>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, int peer, bool hasWins,
                                      pcclGinWindow_t dstWin, size_t dstOff, pcclGinWindow_t srcWin,
                                      size_t srcOff, size_t bytes,
                                      pcclGinSignalDescriptor signal, pcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasCounter,
                                      pcclGinCounter_t counterId, bool hasDescriptor,
                                      pcclGinDescriptorSmem* descriptor,
                                      hggc::thread_scope required, hggc::thread_scope given,
                                      uint32_t optFlags = pcclGinOptFlagsDefault) {
    pcclGinProxyGfdShort_t tmpDesc;
    pcclGinProxyGfdShort_t* desc = hasDescriptor ? (pcclGinProxyGfdShort_t*)descriptor : &tmpDesc;
    pcclGinProxyGpuCtx_t* proxyCtx = &((pcclGinProxyGpuCtx_t*)ctx.handle)[ctx.contextId];
    pccl::gin::proxy::put<Coop, uint64_t>(coop, desc, proxyCtx, ctx.ginExtendedContext, peer, dstWin, dstOff, 0, false,
                                          srcWin, srcOff, bytes, signal, signalOp, signalOpArg,
                                          hasCounter, counterId, required, given);
  }
};

template <>
struct pcclGinApi_PutValue<PCCL_NET_DEVICE_GIN_PROXY> {
  template <typename Coop, typename T>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, int peer, pcclGinWindow_t dstWin,
                                      size_t dstOff, T srcVal,
                                      pcclGinSignalDescriptor signal, pcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasDescriptor,
                                      pcclGinDescriptorSmem* descriptor,
                                      hggc::thread_scope required, hggc::thread_scope given,
                                      uint32_t optFlags = pcclGinOptFlagsDefault) {
    pcclGinProxyGfdShort_t tmpDesc;
    pcclGinProxyGfdShort_t* desc = hasDescriptor ? (pcclGinProxyGfdShort_t*)descriptor : &tmpDesc;
    pcclGinProxyGpuCtx_t* proxyCtx = &((pcclGinProxyGpuCtx_t*)ctx.handle)[ctx.contextId];
    pccl::gin::proxy::put<Coop, T>(coop, desc, proxyCtx, ctx.ginExtendedContext, peer, dstWin,
                                   dstOff, srcVal, true, nullptr, 0, sizeof(T), signal,
                                   signalOp, signalOpArg, false, 0, required, given);
  }
};

#endif
