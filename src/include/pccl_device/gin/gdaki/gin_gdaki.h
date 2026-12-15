/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _PCCL_DEVICE_GIN_GDAKI_H_
#define _PCCL_DEVICE_GIN_GDAKI_H_

#include <cstdint>
#ifndef DOCA_VERBS_USE_HGGC_WRAPPER
#define DOCA_VERBS_USE_HGGC_WRAPPER
#endif

#ifndef DOCA_VERBS_USE_NET_WRAPPER
#define DOCA_VERBS_USE_NET_WRAPPER
#endif

#ifdef PCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
#define DOCA_GPUNETIO_VERBS_ENABLE_DEBUG 1
#endif

#include "../gin_device_common.h"
#include "gin_gdaki_device_host_common.h"

// DOCA-GPUNetIO is third-party (NVIDIA): its packed-typedef structs draw
// Silence -Wignored-attributes for the doca_gpunetio include (the structs
// have explicit static_assert sizeof checks so __packed__ is a no-op here).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"
#include "doca_gpunetio/doca_gpunetio_device.h"
#pragma GCC diagnostic pop

struct pcclGinGdakiRequest {
  int peer;
  uint64_t sqReserved;
};
static_assert(sizeof(pcclGinGdakiRequest) <= sizeof(pcclGinRequest_t),
              "pcclGinGdakiRequest must fit in pcclGinRequest_t");

#ifdef PCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
#include <stdio.h>
#endif

namespace pccl {
namespace gin {
namespace gdaki {

PCCL_DEVICE_INLINE uint32_t docaOptFlagsFromGinOptFlags(uint32_t ginOptFlags) {
  return DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT
    | (!!(ginOptFlags & pcclGinOptFlagsMaySkipCreditCheck) * DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_AVAILABILITY_CHECK)
    | (!!(ginOptFlags & pcclGinOptFlagsAggregateRequests) * DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_DB_RINGING);
}

// GDAKI-only interface for a thread-issued group of one-WQE puts. `peer` is a
// GIN-relative peer (the public pcclGin layer must translate a team-relative
// rank before calling this internal interface).
struct PutGroupThread {
  doca_gpu_dev_verbs_put_group_thread_t docaGroup;
  int peer;
};

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode>
PCCL_DEVICE_INLINE static void putGroupThreadBeginMode(
    pcclGinCtx ctx, int peer, uint32_t count, PutGroupThread* group) {
  using pccl::utility::loadConst;
  pcclGinGdakiGPUContext* gdaki =
    &((struct pcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
  doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
  doca_gpu_dev_verbs_put_group_thread_begin<resource_sharing_mode>(
    qp, count, &group->docaGroup);
  group->peer = peer;
}

PCCL_DEVICE_INLINE static void putGroupThreadBegin(
    pcclGinCtx ctx, int peer, uint32_t count, PutGroupThread* group) {
  switch ((pcclGinResourceSharingMode)ctx.resourceSharingMode) {
    case PCCL_GIN_RESOURCE_SHARING_THREAD:
      putGroupThreadBeginMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(
        ctx, peer, count, group);
      break;
    case PCCL_GIN_RESOURCE_SHARING_CTA:
      putGroupThreadBeginMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(
        ctx, peer, count, group);
      break;
    default:
      putGroupThreadBeginMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
        ctx, peer, count, group);
      break;
  }
}

PCCL_DEVICE_INLINE static void putGroupThreadPrepare(
    pcclGinCtx /*ctx*/, PutGroupThread* group, uint32_t ordinal,
    pcclGinWindow_t dstWin, size_t dstOff,
    pcclGinWindow_t srcWin, size_t srcOff, size_t bytes) {
  using pccl::utility::loadConst;
  pcclGinGdakiMemHandle* dstMh = (pcclGinGdakiMemHandle*)dstWin;
  pcclGinGdakiMemHandle* srcMh = (pcclGinGdakiMemHandle*)srcWin;
  doca_gpu_dev_verbs_addr raddr, laddr;
  raddr.addr = dstOff;
  raddr.key = loadConst(loadConst(&dstMh->rkeys) + group->peer);
  laddr.addr = srcOff;
  laddr.key = loadConst(&srcMh->lkey);
  doca_gpu_dev_verbs_put_group_thread_prepare(
    &group->docaGroup, ordinal, raddr, laddr, bytes);
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode>
PCCL_DEVICE_INLINE static void putGroupThreadCommitMode(
    PutGroupThread* group, doca_gpu_dev_verbs_ticket_t* outTicket) {
  doca_gpu_dev_verbs_put_group_thread_commit<resource_sharing_mode>(
    &group->docaGroup, outTicket);
}

PCCL_DEVICE_INLINE static void putGroupThreadCommit(
    pcclGinCtx ctx, PutGroupThread* group,
    hggc::thread_scope required, hggc::thread_scope given,
    doca_gpu_dev_verbs_ticket_t* outTicket) {
  // The grouped-put submission path releases prepared WQEs at GPU scope.
  // The caller must finish payload production and synchronize its producer
  // threads before entering commit; the WQE release cannot do that for them.
  // Add a system release when the requested scope is stronger than the one
  // already supplied by the caller.
  // hggc::thread_scope_system has the lowest value.
  if ((required == hggc::thread_scope_system) && (given > required))
    doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();

  switch ((pcclGinResourceSharingMode)ctx.resourceSharingMode) {
    case PCCL_GIN_RESOURCE_SHARING_THREAD:
      putGroupThreadCommitMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(
        group, outTicket);
      break;
    case PCCL_GIN_RESOURCE_SHARING_CTA:
      putGroupThreadCommitMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(
        group, outTicket);
      break;
    default:
      putGroupThreadCommitMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
        group, outTicket);
      break;
  }
#ifdef PCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
  doca_gpu_dev_verbs_wait(group->docaGroup.qp);
#endif
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode, typename Coop>
PCCL_DEVICE_INLINE static void putImplMode(pcclGinCtx ctx, Coop coop, int peer, bool hasWins,
                                              pcclGinWindow_t dstWin, size_t dstOff, pcclGinWindow_t srcWin,
                                              size_t srcOff, size_t bytes, bool hasSignal,
                                              size_t signalOffset, __be32 signalKey, pcclGinSignalOp_t signalOp,
                                              uint64_t signalOpArg, bool hasCounter,
                                              pcclGinCounter_t counterId, bool hasDescriptor,
                                              pcclGinDescriptorSmem* descriptor,
                                              hggc::thread_scope required, hggc::thread_scope given,
                                              uint32_t optFlags) {
  if (hasSignal && signalOp == pcclxGinSignalSet) {
    // SignalSet is not implemented by this backend.
    __builtin_trap();
  }
  using pccl::utility::loadConst;
  coop.sync();
  if (coop.thread_rank() == 0) {
    pcclGinGdakiGPUContext* gdaki = &((struct pcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    doca_gpu_dev_verbs_qp* companion_qp;
    pcclGinGdakiMemHandle* dstMh = (pcclGinGdakiMemHandle*)dstWin;
    pcclGinGdakiMemHandle* srcMh = (pcclGinGdakiMemHandle*)srcWin;
    uint32_t codeOpt = pccl::gin::gdaki::docaOptFlagsFromGinOptFlags(optFlags);

    doca_gpu_dev_verbs_addr raddr, laddr;
    if (hasWins) {
      raddr.addr = dstOff;
      raddr.key = loadConst(loadConst(&dstMh->rkeys) + peer);
      laddr.addr = srcOff, laddr.key = loadConst(&srcMh->lkey);
    }

    doca_gpu_dev_verbs_addr sig_raddr, sig_laddr;
    if (hasSignal) {
      if (signalOp == pcclGinSignalInc) signalOpArg = 1;
      sig_raddr.addr = signalOffset;
      sig_raddr.key = signalKey;
      sig_laddr.addr = 0;
      sig_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }

    doca_gpu_dev_verbs_addr counter_raddr, counter_laddr;
    if (hasCounter) {
      companion_qp = loadConst(&gdaki->companion_gdqp) + peer;
      counter_raddr.addr = sizeof(uint64_t) * (counterId + loadConst(&gdaki->counters_table.offset));
      counter_raddr.key = loadConst(loadConst(&gdaki->counters_table.rkeys) + ctx.rank);
      counter_laddr.addr = 0;
      counter_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }

    // hggc::thread_scope_system has the lowest value
    // DOCA guarantees SCOPE_GPU. Only add another release if SCOPE_SYSTEM is required.
    if ((required == hggc::thread_scope_system) && (given > required)) {
      doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    }

    if (hasWins) {
      if (hasSignal && hasCounter) {
        doca_gpu_dev_verbs_put_signal_counter<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
          qp, raddr, laddr, bytes, sig_raddr, sig_laddr, signalOpArg, companion_qp, counter_raddr,
          counter_laddr, 1, codeOpt);
      } else if (hasSignal) {
        doca_gpu_dev_verbs_put_signal<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
          qp, raddr, laddr, bytes, sig_raddr, sig_laddr, signalOpArg, codeOpt);
      } else if (hasCounter) {
        doca_gpu_dev_verbs_put_counter<resource_sharing_mode>(
          qp, raddr, laddr, bytes, companion_qp, counter_raddr, counter_laddr, 1, codeOpt);
      } else {
        doca_gpu_dev_verbs_put<resource_sharing_mode>(qp, raddr, laddr, bytes, codeOpt);
      }
    } else {
      if (hasCounter) {
        doca_gpu_dev_verbs_signal_counter<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
          qp, sig_raddr, sig_laddr, signalOpArg, companion_qp, counter_raddr, counter_laddr, 1, codeOpt);
      } else {
        doca_gpu_dev_verbs_signal<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
          qp, sig_raddr, sig_laddr, signalOpArg, codeOpt);
      }
    }

#ifdef PCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
    doca_gpu_dev_verbs_wait(qp);
    if (hasCounter) doca_gpu_dev_verbs_wait(companion_qp);
#endif
  }
  coop.sync();
}

template <typename Coop>
PCCL_DEVICE_INLINE static void putImpl(pcclGinCtx ctx, Coop coop, int peer, bool hasWins,
                                              pcclGinWindow_t dstWin, size_t dstOff, pcclGinWindow_t srcWin,
                                              size_t srcOff, size_t bytes, bool hasSignal,
                                              size_t signalOffset, __be32 signalKey, pcclGinSignalOp_t signalOp,
                                              uint64_t signalOpArg, bool hasCounter,
                                              pcclGinCounter_t counterId, bool hasDescriptor,
                                              pcclGinDescriptorSmem* descriptor,
                                              hggc::thread_scope required, hggc::thread_scope given,
                                              uint32_t optFlags) {
  switch ((pcclGinResourceSharingMode)ctx.resourceSharingMode) {
    case PCCL_GIN_RESOURCE_SHARING_THREAD:
      putImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(
        ctx, coop, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes,
        hasSignal, signalOffset, signalKey, signalOp, signalOpArg,
        hasCounter, counterId, hasDescriptor, descriptor,
        required, given, optFlags);
      break;
    case PCCL_GIN_RESOURCE_SHARING_CTA:
      putImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(
        ctx, coop, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes,
        hasSignal, signalOffset, signalKey, signalOp, signalOpArg,
        hasCounter, counterId, hasDescriptor, descriptor,
        required, given, optFlags);
      break;
    default:
      putImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
        ctx, coop, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes,
        hasSignal, signalOffset, signalKey, signalOp, signalOpArg,
        hasCounter, counterId, hasDescriptor, descriptor,
        required, given, optFlags);
      break;
  }
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode, typename Coop, typename T>
PCCL_DEVICE_INLINE static void putValueImplMode(pcclGinCtx ctx, Coop coop, int peer, pcclGinWindow_t dstWin,
                                      size_t dstOff, T srcData, bool hasSignal,
                                      size_t signalOffset, __be32 signalKey, pcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasDescriptor,
                                      pcclGinDescriptorSmem* descriptor,
                                      hggc::thread_scope required, hggc::thread_scope given,
                                      uint32_t optFlags) {
  if (hasSignal && signalOp == pcclxGinSignalSet) {
    // SignalSet is not implemented by this backend.
    __builtin_trap();
  }
  using pccl::utility::loadConst;

  coop.sync();
  if (coop.thread_rank() == 0) {
    pcclGinGdakiGPUContext* gdaki = &((struct pcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    pcclGinGdakiMemHandle* dstMh = (pcclGinGdakiMemHandle*)dstWin;
    uint32_t codeOpt = pccl::gin::gdaki::docaOptFlagsFromGinOptFlags(optFlags);

    doca_gpu_dev_verbs_addr raddr;
    raddr.addr = dstOff;
    raddr.key = loadConst(loadConst(&dstMh->rkeys) + peer);

    doca_gpu_dev_verbs_addr sig_raddr, sig_laddr;
    if (hasSignal) {
      if (signalOp == pcclGinSignalInc) signalOpArg = 1;
      sig_raddr.addr = signalOffset;
      sig_raddr.key = signalKey;
      sig_laddr.addr = 0;
      sig_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }

    // hggc::thread_scope_system has the lowest value
    // DOCA guarantees SCOPE_GPU. Only add another release if SCOPE_SYSTEM is required.
    if ((required == hggc::thread_scope_system) && (given > required)) {
      doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    }

    if (hasSignal) {
      doca_gpu_dev_verbs_p_signal<T, DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
        qp, raddr, srcData, sig_raddr, sig_laddr, signalOpArg, codeOpt);
    } else {
      doca_gpu_dev_verbs_p<T, resource_sharing_mode>(qp, raddr, srcData, codeOpt);
    }

#ifdef PCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
    doca_gpu_dev_verbs_wait(qp);
#endif
  }
  coop.sync();
}

template <typename Coop, typename T>
PCCL_DEVICE_INLINE static void putValueImpl(pcclGinCtx ctx, Coop coop, int peer, pcclGinWindow_t dstWin,
                                      size_t dstOff, T srcData, bool hasSignal,
                                      size_t signalOffset, __be32 signalKey, pcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasDescriptor,
                                      pcclGinDescriptorSmem* descriptor,
                                      hggc::thread_scope required, hggc::thread_scope given,
                                      uint32_t optFlags) {
  switch ((pcclGinResourceSharingMode)ctx.resourceSharingMode) {
    case PCCL_GIN_RESOURCE_SHARING_THREAD:
      putValueImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(
        ctx, coop, peer, dstWin, dstOff, srcData,
        hasSignal, signalOffset, signalKey, signalOp, signalOpArg,
        hasDescriptor, descriptor, required, given, optFlags);
      break;
    case PCCL_GIN_RESOURCE_SHARING_CTA:
      putValueImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(
        ctx, coop, peer, dstWin, dstOff, srcData,
        hasSignal, signalOffset, signalKey, signalOp, signalOpArg,
        hasDescriptor, descriptor, required, given, optFlags);
      break;
    default:
      putValueImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
        ctx, coop, peer, dstWin, dstOff, srcData,
        hasSignal, signalOffset, signalKey, signalOp, signalOpArg,
        hasDescriptor, descriptor, required, given, optFlags);
      break;
  }
}

PCCL_DEVICE_INLINE pcclGinGdakiGetState* getState(pcclGinCtx ctx, const pcclGinGdakiGPUContext* gdaki, int peer) {
  if (!ctx.ginExtendedContext) return nullptr;
  uint32_t offset = pccl::utility::loadConst(&gdaki->getStateOffset);
  if (!offset) return nullptr;
  return reinterpret_cast<pcclGinGdakiGetState*>(static_cast<char*>(ctx.handle) + offset) + peer;
}

} // namespace gdaki
} // namespace gin
} // namespace pccl

template <>
struct pcclGinApi_Get<PCCL_NET_DEVICE_GIN_GDAKI> {
  template <doca_gpu_dev_verbs_resource_sharing_mode mode>
  PCCL_DEVICE_INLINE static void get(doca_gpu_dev_verbs_qp* qp, doca_gpu_dev_verbs_addr remote,
                                     doca_gpu_dev_verbs_addr local, size_t bytes, uint32_t optFlags,
                                     pcclGinGdakiGetState* state) {
    doca_gpu_dev_verbs_ticket_t ticket;
    doca_gpu_dev_verbs_get<mode>(qp, remote, local, bytes, {}, &ticket, optFlags);
    if (state) doca_gpu_dev_verbs_atomic_max<uint64_t, mode>(&state->issued, ticket + 1);
  }

  template <typename Coop>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, int peer, pcclGinWindow_t remoteWin, size_t remoteOff,
                                      pcclGinWindow_t localWin, size_t localOff, size_t bytes,
                                      bool hasDescriptor, pcclGinDescriptorSmem* descriptor,
                                      uint32_t optFlags = pcclGinOptFlagsDefault) {
    using pccl::utility::loadConst;
    coop.sync();
    if (coop.thread_rank() == 0) {
      pcclGinGdakiGPUContext* gdaki = &((struct pcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
      doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
      pcclGinGdakiMemHandle* remoteMh = (pcclGinGdakiMemHandle*)remoteWin;
      pcclGinGdakiMemHandle* localMh = (pcclGinGdakiMemHandle*)localWin;
      doca_gpu_dev_verbs_addr raddr, laddr;
      raddr.addr = remoteOff;
      raddr.key = loadConst(loadConst(&remoteMh->rkeys) + peer);
      laddr.addr = localOff;
      laddr.key = loadConst(&localMh->lkey);
      uint32_t codeOpt = pccl::gin::gdaki::docaOptFlagsFromGinOptFlags(optFlags);
      auto* state = pccl::gin::gdaki::getState(ctx, gdaki, peer);
      switch (ctx.resourceSharingMode) {
        case PCCL_GIN_RESOURCE_SHARING_THREAD:
          get<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(qp, raddr, laddr, bytes, codeOpt, state);
          break;
        case PCCL_GIN_RESOURCE_SHARING_CTA:
          get<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(qp, raddr, laddr, bytes, codeOpt, state);
          break;
        default:
          get<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(qp, raddr, laddr, bytes, codeOpt, state);
          break;
      }
    }
    coop.sync();
  }
};

template <>
struct pcclGinApi_FlushAsync<PCCL_NET_DEVICE_GIN_GDAKI> {
  template <doca_gpu_dev_verbs_resource_sharing_mode mode>
  PCCL_DEVICE_INLINE static void flushAsync(pcclGinCtx ctx, int peer, pcclGinRequest_t* outRequest) {
    using pccl::utility::loadConst;
    pcclGinGdakiRequest* req = reinterpret_cast<pcclGinGdakiRequest*>(outRequest);
    req->peer = peer;
    pcclGinGdakiGPUContext* gdaki = &((struct pcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    auto* state = pccl::gin::gdaki::getState(ctx, gdaki, peer);
    // A completion alone does not guarantee visibility of prior GET payloads.
    // A legacy context has no per-peer state and always needs the dump.
    if (!state || doca_gpu_dev_verbs_atomic_read<uint64_t, mode>(&state->issued) >
                  doca_gpu_dev_verbs_atomic_read<uint64_t, mode>(&state->visible)) {
      doca_gpu_dev_verbs_addr daddr;
      daddr.addr = 0;
      daddr.key = loadConst(&gdaki->sink_buffer_lkey);
      doca_gpu_dev_verbs_ticket_t ticket;
      doca_gpu_dev_verbs_mcst<mode, DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO>(qp, daddr, &ticket);
      req->sqReserved = ticket + 1;
      if (state) doca_gpu_dev_verbs_atomic_max<uint64_t, mode>(&state->visible, ticket + 1);
    } else {
      req->sqReserved = doca_gpu_dev_verbs_atomic_read<uint64_t, mode>(&qp->sq_rsvd_index);
    }
  }

  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, int peer, pcclGinRequest_t* outRequest, uint32_t optFlags) {
    switch (ctx.resourceSharingMode) {
      case PCCL_GIN_RESOURCE_SHARING_THREAD:
        return flushAsync<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(ctx, peer, outRequest);
      case PCCL_GIN_RESOURCE_SHARING_CTA:
        return flushAsync<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(ctx, peer, outRequest);
      default:
        return flushAsync<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(ctx, peer, outRequest);
    }
  }
};

template <>
struct pcclGinApi_Wait<PCCL_NET_DEVICE_GIN_GDAKI> {
  template <bool Timed, doca_gpu_dev_verbs_resource_sharing_mode mode>
  PCCL_DEVICE_INLINE static pcclResult_t waitMode(pcclGinCtx ctx, pcclGinRequest_t& request, hggc::memory_order ord,
                                              uint32_t* abortFlag, uint64_t start, uint64_t timeoutCycles) {
    auto& req = reinterpret_cast<pcclGinGdakiRequest&>(request);
    if (!req.sqReserved) return pcclSuccess;
    auto* gdaki = &static_cast<pcclGinGdakiGPUContext*>(ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = pccl::utility::loadConst(&gdaki->gdqp) + req.peer;
    uint64_t ticket = req.sqReserved - 1;
    if (!Timed && !abortFlag) {
      doca_gpu_dev_verbs_wait<mode>(qp, ticket);
    } else {
      uint32_t steps = 0;
#pragma unroll 1
      while (doca_gpu_dev_verbs_poll_one_cq_at<mode>(&qp->cq_sq, ticket) != 0) {
        if (Timed && clock64() - start >= timeoutCycles) return pcclTimeout;
        if (pccl::utility::testAbort(abortFlag, steps)) break;
      }
    }
    hggc::atomic_thread_fence(ord, hggc::thread_scope_system);
    return pcclSuccess;
  }

  template <bool Timed>
  PCCL_DEVICE_INLINE static pcclResult_t wait(pcclGinCtx ctx, pcclGinRequest_t& request, hggc::memory_order ord,
                                              uint32_t* abortFlag, uint64_t start, uint64_t timeoutCycles) {
    switch (ctx.resourceSharingMode) {
      case PCCL_GIN_RESOURCE_SHARING_THREAD:
        return waitMode<Timed, DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(
            ctx, request, ord, abortFlag, start, timeoutCycles);
      case PCCL_GIN_RESOURCE_SHARING_CTA:
        return waitMode<Timed, DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(
            ctx, request, ord, abortFlag, start, timeoutCycles);
      default:
        return waitMode<Timed, DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
            ctx, request, ord, abortFlag, start, timeoutCycles);
    }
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
struct pcclGinApi_Put<PCCL_NET_DEVICE_GIN_GDAKI> {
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
    using pccl::utility::loadConst;
    size_t signalOffset = 0;
    __be32 signalKey = 0;
    bool hasSignal = signal.type != PCCL_GIN_SIGNAL_TYPE_NONE;
    if (signal.type == PCCL_GIN_SIGNAL_TYPE_INDEXED) {
      pcclGinGdakiGPUContext* gdaki = &((struct pcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
      signalOffset = sizeof(uint64_t) * (signal.indexedSignal.signalId + loadConst(&gdaki->signals_table.offset));
      signalKey = loadConst(loadConst(&gdaki->signals_table.rkeys) + peer);
    } else if (signal.type == PCCL_GIN_SIGNAL_TYPE_VA) {
      pcclGinGdakiMemHandle* signalMh = (pcclGinGdakiMemHandle*)signal.vaSignal.signalWindow;
      signalKey = loadConst(loadConst(&signalMh->rkeys) + peer);
      signalOffset = signal.vaSignal.signalOffset;
    }
    pccl::gin::gdaki::putImpl(
      ctx, coop, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes,
      hasSignal, signalOffset, signalKey, signalOp, signalOpArg,
      hasCounter, counterId, hasDescriptor, descriptor,
      required, given, optFlags
    );
  }
};

template <>
struct pcclGinApi_PutValue<PCCL_NET_DEVICE_GIN_GDAKI> {
  template <typename Coop, typename T>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, int peer, pcclGinWindow_t dstWin,
                                      size_t dstOff, T srcVal,
                                      pcclGinSignalDescriptor signal, pcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasDescriptor,
                                      pcclGinDescriptorSmem* descriptor,
                                      hggc::thread_scope required, hggc::thread_scope given,
                                      uint32_t optFlags = pcclGinOptFlagsDefault) {
    using pccl::utility::loadConst;
    size_t signalOffset = 0;
    __be32 signalKey = 0;
    bool hasSignal = signal.type != PCCL_GIN_SIGNAL_TYPE_NONE;
    if (signal.type == PCCL_GIN_SIGNAL_TYPE_VA) {
      pcclGinGdakiMemHandle* signalMh = (pcclGinGdakiMemHandle*)signal.vaSignal.signalWindow;
      signalKey = loadConst(loadConst(&signalMh->rkeys) + peer);
      signalOffset = signal.vaSignal.signalOffset;
    } else if (signal.type == PCCL_GIN_SIGNAL_TYPE_INDEXED) {
      pcclGinGdakiGPUContext* gdaki = &((struct pcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
      signalOffset = sizeof(uint64_t) * (signal.indexedSignal.signalId + loadConst(&gdaki->signals_table.offset));
      signalKey = loadConst(loadConst(&gdaki->signals_table.rkeys) + peer);
    }
    pccl::gin::gdaki::putValueImpl(
      ctx, coop, peer, dstWin, dstOff, srcVal,
      hasSignal, signalOffset, signalKey, signalOp, signalOpArg,
      hasDescriptor, descriptor, required, given, optFlags
    );
  }
};

template <>
struct pcclGinApi_ResetCounter<PCCL_NET_DEVICE_GIN_GDAKI> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinCounter_t counterId) {
    using pccl::utility::loadConst;
    pcclGinGdakiGPUContext* gdaki = &((struct pcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    loadConst(&gdaki->counters_table.buffer)[counterId] = 0;
  }
};

template <>
struct pcclGinApi_ResetSignal<PCCL_NET_DEVICE_GIN_GDAKI> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinSignalDescriptor signal) {
    using pccl::utility::loadConst;
    if (signal.type == PCCL_GIN_SIGNAL_TYPE_VA) {
      auto window = signal.vaSignal.pcclWindow;
      size_t offset = signal.vaSignal.signalOffset - 4096 * size_t(loadConst(&window->ginOffset4K));
      uint64_t* signalPtr = (uint64_t*)pcclGetLocalPointer(window, offset);
      *signalPtr = 0;
    } else {
      pcclGinGdakiGPUContext* gdaki = &((struct pcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
      loadConst(&gdaki->signals_table.buffer)[signal.indexedSignal.signalId] = 0;
    }
  }
};

template <>
struct pcclGinApi_GetCounterPtr<PCCL_NET_DEVICE_GIN_GDAKI> {
  PCCL_DEVICE_INLINE static uint64_t* call(pcclGinCtx ctx, pcclGinCounter_t counterId) {
    using pccl::utility::loadConst;
    pcclGinGdakiGPUContext* gdaki = &((struct pcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    return loadConst(&gdaki->counters_table.buffer) + counterId;
  }
};

template <>
struct pcclGinApi_GetSignalPtr<PCCL_NET_DEVICE_GIN_GDAKI> {
  PCCL_DEVICE_INLINE static pcclGinOffsetPtr call(pcclGinCtx ctx, pcclGinSignal_t signalId) {
    using pccl::utility::loadConst;
    pcclGinGdakiGPUContext* gdaki = &((struct pcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    return {loadConst(&gdaki->signals_table.buffer) + signalId, 0};
  }
};

template <>
struct pcclGinApi_Flush<PCCL_NET_DEVICE_GIN_GDAKI> {
  template <bool Timed, typename Coop>
  PCCL_DEVICE_INLINE static pcclResult_t flush(pcclGinCtx ctx, Coop coop, hggc::memory_order ord,
                                               uint32_t* abortFlag, uint64_t timeoutCycles) {
    uint64_t start = Timed ? clock64() : 0;
#pragma unroll 1
    for (int i = coop.thread_rank(); i < ctx.peerCount(); i += coop.size()) {
      int peer = ctx.peerAt(i);
      pcclGinRequest_t request;
      pcclGinApi_FlushAsync<PCCL_NET_DEVICE_GIN_GDAKI>::call(ctx, peer, &request, pcclGinOptFlagsDefault);
      pcclResult_t ret = pcclGinApi_Wait<PCCL_NET_DEVICE_GIN_GDAKI>::wait<Timed>(
          ctx, request, hggc::memory_order_relaxed, abortFlag, start, timeoutCycles);
      if (ret != pcclSuccess) return ret;
    }
    hggc::atomic_thread_fence(ord, hggc::thread_scope_system);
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

#endif /* _PCCL_DEVICE_GIN_GDAKI_H_ */
