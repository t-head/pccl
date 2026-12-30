/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _PCCLX_DEVICE_GIN_EIC_H_
#define _PCCLX_DEVICE_GIN_EIC_H_

#include <stdio.h>

#include "../gin_device_common.h"
#include "gin_eic_device_host_common.h"
#include "gin_eic_hw.h"

namespace pcclx {
namespace gin {
namespace eic {

static_assert(sizeof(fic2_soe_hw_sqe) == 128, "EIC SQE size");
static_assert(sizeof(fic2_soe_hw_sq_sge) == 12, "EIC SGE size");
static_assert(offsetof(fic2_soe_hw_sqe, data) == 32, "EIC SQE inline offset");
static_assert(offsetof(fic2_soe_hw_sqe, sge) == 32, "EIC SQE SGE offset");
static_assert(offsetof(fic2_soe_hw_sqe, atomic.inline_mode.data.atomic_8B.swap_and) == 40,
              "EIC SQE atomic swap_and offset");
static_assert(offsetof(fic2_soe_hw_sqe, atomic.inline_mode.resp) == 116,
              "EIC SQE atomic resp offset");

// Memory primitives kept deliberately plain: volatile load/store plus __threadfence.
PCCL_DEVICE_INLINE void qpStateFence(bool ctaShared = false) {
  if (ctaShared) __threadfence_block();
  else __threadfence();
}

// NIC-visibility fence on the WQE->doorbell path.
PCCL_DEVICE_INLINE void membar() { __threadfence(); }

template <typename T>
PCCL_DEVICE_INLINE void storeRelaxed(T* ptr, T val) {
  *(volatile T*)ptr = val;
}

template <typename T>
PCCL_DEVICE_INLINE void storeRelease(T* ptr, T val) {
  membar();
  *(volatile T*)ptr = val;
}

template <typename T>
PCCL_DEVICE_INLINE T atomicRead(T* ptr) {
  return *(volatile T*)ptr;
}

PCCL_DEVICE_INLINE void lockRelease(int* lock, bool ctaShared = false) {
  qpStateFence(ctaShared);
  atomicExch(lock, 0);
}

// SIMT-deadlock-free acquire-release spinlock without warp-convergent
// intrinsics (matching gin_troce.h's tryLock/unlock pattern). Avoids
// propagating the LLVM `convergent` attribute into caller loops (which
// otherwise blocks `#pragma unroll` on non-EIC paths such as Engram).
// WQE reservation uses single-iteration CAS(resvHead, readyHead, readyHead + count)
// so a winning lane always ensures credits, writes WQEs, and publishes
// readyHead before leaving its iteration; lock hierarchy is
// rb->lock -> pollLock -> postLock.
template <typename Fn>
PCCL_DEVICE_INLINE void eicWithSpinLock(int* lock, Fn&& fn) {
  bool done = false;
  #pragma unroll 1
  while (__builtin_expect(!done, 0)) {
    if (atomicCAS(lock, 0, 1) == 0) {
      qpStateFence(false);
      fn();
      lockRelease(lock, false);
      done = true;
    }
  }
}

// EIC uses a 128-byte WQEBB, unlike TROCE/TSOE's 64-byte WQEBB.
PCCL_DEVICE_INLINE uint32_t* eicGetWqeWords(pcclxGinEicQp* qp, uint64_t index) {
  const uint32_t slot = static_cast<uint32_t>(index) & (qp->nwqes - 1);
  return reinterpret_cast<uint32_t*>(
      reinterpret_cast<uintptr_t>(qp->sqWqe) + static_cast<uintptr_t>(slot) * FIC2_SEND_WQE_BB);
}

PCCL_DEVICE_INLINE void* eicGetWqePtr(pcclxGinEicQp* qp, uint64_t index) {
  return static_cast<void*>(eicGetWqeWords(qp, index));
}

// Direct zero-stack SQE writers matching fic2_soe_hw_sqe bit-for-bit.
// Body helpers are inline so true-leaf GET helpers can reuse them with zero
// sub-calls, while __noinline__ wrappers keep multi-call-site PUT/PutValue
// kernels compact.
PCCL_DEVICE_INLINE void eicStoreSqeHeaderBody(
    uint32_t* dst, pcclxGinEicQp* qp, uint64_t index, uint8_t opcode,
    uint8_t lenOrSgNum, uint32_t ctrl, uint64_t remoteAddr, __be32 remoteKey) {
  const uint32_t idx16 = static_cast<uint32_t>(static_cast<uint16_t>(index));
  const uint32_t cid = (qp->qpn + PCCLX_EIC_CID_OFFSET) & 0xffffffu;
  storeRelaxed(dst + 0, static_cast<uint32_t>(opcode) |
                        (static_cast<uint32_t>(lenOrSgNum) << 8) | (idx16 << 16));
  storeRelaxed(dst + 1, (ctrl & 1u) | ((qp->dscpSelect & 1u) << 1) | (cid << 8));
  storeRelaxed(dst + 2, static_cast<uint32_t>(remoteAddr));
  storeRelaxed(dst + 3, static_cast<uint32_t>((remoteAddr >> 32) & 0xffffu));
  storeRelaxed(dst + 4, (static_cast<uint32_t>(remoteKey) & 0xffffffu) |
                        (static_cast<uint32_t>(PCCLX_EIC_HW_ENABLE_SE) << 24));
  storeRelaxed(dst + 5, 0u);
  storeRelaxed(dst + 6, 0u);
  storeRelaxed(dst + 7, idx16 << 16);
}

static __device__ __noinline__ void eicStoreSqeHeader(
    uint32_t* dst, pcclxGinEicQp* qp, uint64_t index, uint8_t opcode,
    uint8_t lenOrSgNum, uint32_t ctrl, uint64_t remoteAddr, __be32 remoteKey) {
  eicStoreSqeHeaderBody(dst, qp, index, opcode, lenOrSgNum, ctrl, remoteAddr, remoteKey);
}

PCCL_DEVICE_INLINE void eicStoreSge(uint32_t* dst, uint64_t addr, __be32 key, uint32_t len) {
  const uint32_t k = static_cast<uint32_t>(key);
  storeRelaxed(dst + 0, static_cast<uint32_t>(addr));
  storeRelaxed(dst + 1, static_cast<uint32_t>((addr >> 32) & 0xffffu) | ((k & 0xffffu) << 16));
  storeRelaxed(dst + 2, ((k >> 16) & 1u) | ((len & 0x7fffffffu) << 1));
}

static __device__ __noinline__ void eicZeroWords(uint32_t* dst, unsigned begin, unsigned end) {
  #pragma unroll 1
  for (unsigned i = begin; i < end; ++i) storeRelaxed(dst + i, 0u);
}

PCCL_DEVICE_INLINE void eicWriteRdmaWqe(
    pcclxGinEicQp* qp, uint64_t localAddr, __be32 localKey,
    uint64_t remoteAddr, __be32 remoteKey, uint32_t bytes, uint64_t index,
    bool write) {
  uint32_t* dst = eicGetWqeWords(qp, index);
  eicStoreSqeHeader(dst, qp, index, write ? FIC2_SOE_WR_WRITE : FIC2_SOE_WR_READ,
                    1u, PCCLX_EIC_SQE_FLAG_SGE, remoteAddr, remoteKey);
  eicStoreSge(dst + 8, localAddr, localKey, bytes);
  eicZeroWords(dst, 11, 32);
}

PCCL_DEVICE_INLINE void eicWriteInlineWqe(
    pcclxGinEicQp* qp, const void* value, uint32_t bytes,
    uint64_t remoteAddr, __be32 remoteKey, uint64_t index) {
  uint32_t* dst = eicGetWqeWords(qp, index);
  eicStoreSqeHeader(dst, qp, index, FIC2_SOE_WR_WRITE,
                    static_cast<uint8_t>(bytes), PCCLX_EIC_SQE_FLAG_INLINE_DATA,
                    remoteAddr, remoteKey);
  eicZeroWords(dst, 8, 32);
  auto* payload = reinterpret_cast<uint8_t*>(dst + 8);
  const auto* src = static_cast<const uint8_t*>(value);
  #pragma unroll 1
  for (uint32_t i = 0; i < bytes; ++i) storeRelaxed(payload + i, src[i]);
}

PCCL_DEVICE_INLINE void eicWriteAtomicAddWqe(
    pcclxGinEicQp* qp, uint64_t addValue, uint64_t remoteAddr,
    __be32 remoteKey, uint64_t index) {
  uint32_t* dst = eicGetWqeWords(qp, index);
  eicStoreSqeHeader(dst, qp, index, FIC2_SOE_WR_NOFETCH_ADD,
                    PCCLX_EIC_MAX_INLINE_DATA, PCCLX_EIC_SQE_FLAG_INLINE_DATA,
                    remoteAddr, remoteKey);
  storeRelaxed(dst + 8, 0u);
  storeRelaxed(dst + 9, 0u);
  storeRelaxed(dst + 10, static_cast<uint32_t>(addValue));
  storeRelaxed(dst + 11, static_cast<uint32_t>(addValue >> 32));
  eicZeroWords(dst, 12, 29);
  eicStoreSge(dst + 29, qp->sinkAddr, qp->sinkLkey, sizeof(pcclxGinEicQpSink::atomicResponse));
}

PCCL_DEVICE_INLINE void eicRingDb(pcclxGinEicQp* qp, uint64_t prod) {
  const uint32_t value = ((static_cast<uint32_t>(prod) & (qp->nwqes - 1)) << 16) |
                         (qp->qpn & 0xffffu);
  storeRelease(static_cast<uint32_t*>(qp->sqDoorbell), value);
}

// Caller must order prior CQE reads with __threadfence_system() before ringing CQ DB.
PCCL_DEVICE_INLINE void eicUpdateCqDb(pcclxGinEicQp* qp, uint64_t cqTail) {
  const uint32_t value = ((static_cast<uint32_t>(cqTail) & (qp->ncqes - 1)) << 16) |
                         (qp->cqn & 0xffffu);
  storeRelaxed(static_cast<uint32_t*>(qp->cqDoorbell), value);
}

PCCL_DEVICE_INLINE uint64_t eicReadSqFrontier(unsigned long long& word) {
  return hggc::atomic_ref<unsigned long long, hggc::thread_scope_device>(word)
      .load(hggc::memory_order_relaxed);
}

// Try once to reserve `count` contiguous WQE slots at the currently published
// frontier `readyHead`. Callers must run this inside a retry loop that ensures
// credits, writes WQEs, and advances `readyHead` to `base + count` before
// leaving the winning iteration, preventing SIMT sibling-lane deadlocks when
// multiple lanes target the same QP.
PCCL_DEVICE_INLINE bool eicTryReserveSlot(
    pcclxGinEicQp* qp, uint32_t count, uint64_t& base) {
  const uint64_t h = atomicRead(qp->readyHead);
  if (atomicCAS(reinterpret_cast<unsigned long long*>(qp->resvHead),
                static_cast<unsigned long long>(h),
                static_cast<unsigned long long>(h + count)) !=
      static_cast<unsigned long long>(h)) {
    return false;
  }
  base = h;
  return true;
}

PCCL_DEVICE_INLINE void eicAdvanceSqDoorbell(pcclxGinEicQp* qp, uint64_t next, bool ctaShared = false) {
  qpStateFence(ctaShared);
  const uint64_t old = atomicMax(reinterpret_cast<unsigned long long*>(qp->prodIdx),
                                 static_cast<unsigned long long>(next));
  if (next > old) eicRingDb(qp, next);
}

// Single-lane-per-QP doorbell issuer.
PCCL_DEVICE_INLINE void eicRingSqDbSingle(pcclxGinEicQp* qp, uint64_t next, bool ctaShared = false) {
  eicWithSpinLock(qp->postLock, [&]() {
    eicAdvanceSqDoorbell(qp, next, ctaShared);
  });
}

PCCL_DEVICE_INLINE void eicSubmitSingleBody(
    pcclxGinEicQp* qp, uint64_t base, uint64_t end, bool ringDb, bool ctaShared = false) {
  const uint64_t next = end + 1;
  membar();
  while (__builtin_expect(atomicCAS(reinterpret_cast<unsigned long long*>(qp->readyHead),
                   static_cast<unsigned long long>(base),
                   static_cast<unsigned long long>(next)) != static_cast<unsigned long long>(base), 0))
    continue;
  if (!ringDb) return;
  qpStateFence(ctaShared);
  eicRingSqDbSingle(qp, next, ctaShared);
}

static __device__ __noinline__ void eicSubmitSingle(
    pcclxGinEicQp* qp, uint64_t base, uint64_t end, bool ringDb, bool ctaShared = false) {
  eicSubmitSingleBody(qp, base, end, ringDb, ctaShared);
}

PCCL_DEVICE_INLINE void eicRingPendingDb(pcclxGinEicQp* qp, bool ctaShared = false) {
  const uint64_t ready = atomicRead(qp->readyHead);
  if (ready == atomicRead(qp->prodIdx)) return;
  qpStateFence(ctaShared);
  eicRingSqDbSingle(qp, ready, ctaShared);
}

PCCL_DEVICE_INLINE void eicTryRingPendingDb(pcclxGinEicQp* qp, bool ctaShared = false) {
  uint64_t ready = atomicRead(qp->readyHead);
  if (ready <= atomicRead(qp->prodIdx)) return;
  if (atomicCAS(qp->postLock, 0, 1) != 0) return;
  ready = atomicRead(qp->readyHead);
  eicAdvanceSqDoorbell(qp, ready, ctaShared);
  lockRelease(qp->postLock, false);
}

PCCL_DEVICE_INLINE uint8_t eicCqeStatus(fic2_soe_hw_cqe* cqe) {
  return atomicRead(reinterpret_cast<uint8_t*>(cqe));
}

PCCL_DEVICE_INLINE uint16_t eicCqeReqId(fic2_soe_hw_cqe* cqe) {
  return atomicRead(reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(cqe) + 4));
}

#ifdef PCCLX_DEVICE_GIN_EIC_ENABLE_DEBUG
PCCL_DEVICE_INLINE const char* eicCqeErrorReason(uint8_t status) {
  switch (status) {
    case EIC_SOE_CQE_SQ_NAK_0x61: return "remote invalid request (NAK 0x61)";
    case EIC_SOE_CQE_SQ_NAK_0x62: return "remote access error (NAK 0x62)";
    case EIC_SOE_CQE_SQ_NAK_0x63: return "remote operation error (NAK 0x63)";
    case EIC_SOE_CQE_SQ_NAK_0x64: return "retry exceeded (NAK 0x64)";
    case EIC_SOE_CQE_SQ_NAK_0x65: return "retry exceeded (NAK 0x65)";
    case EIC_SOE_CQE_EXTERN_READ_RESP_CTABLE_ERR: return "external read response connection table error";
    case EIC_SOE_CQE_EXTERN_READ_RESP_MR_ERR: return "external read response MR access error";
    case EIC_SOE_CQE_EXTERN_READ_RESP_RRETH_LEN_ERR: return "external read response RRETH length error";
    case EIC_SOE_SCQE_RESPONSER_MR_ERR: return "send CQ responder MR access error";
    case EIC_SOE_SCQE_READ_SEND_REQUESTER_MR_ERR: return "read/send requester MR access error";
    case EIC_SOE_CQE_SEND_CID_HW_ERR: return "invalid send CID hardware entry";
    case EIC_SOE_CQE_SEND_CID_STATE_ERR: return "invalid send CID state";
    case EIC_SOE_CQE_SEND_CID_STATE_HW_ERR: return "invalid send CID state and hardware entry";
    case EIC_SOE_CQE_SEND_MR_ERR: return "send MR local protection error";
    case EIC_SOE_SCQE_WRITE_REQUESTER_MR_ERR: return "write requester MR access error";
    case EIC_SOE_CQE_SEND_FAIL_ERR: return "send retries exhausted";
    case EIC_SOE_CQE_SQE_FIELD_ERR: return "SQE field validation failed";
    case EIC_SOE_CQE_OBM_ECC_ERR: return "send CQ OBM ECC error";
    case EIC_SOE_CQE_RECV_LEN_ERR: return "invalid receive length";
    case EIC_SOE_CQE_RECV_MR_ERR: return "receive MR access error";
    case EIC_SOE_CQE_RECV_FRAG_ERR: return "receive fragment timeout";
    case EIC_SOE_CQE_RECV_FRAG_FLUSH: return "receive fragments flushed after connection table exception";
    case EIC_SOE_CQE_RECV_ADDRESS_ALIGN_ERR: return "receive address is not 4-byte aligned";
    case EIC_SOE_CQE_RECV_ORDER_ID_ERR: return "invalid receive order ID";
    case EIC_SOE_RCQE_RESPONSER_MR_ERR: return "receive CQ responder MR access error";
    case EIC_SOE_RCQE_OBM_ECC_ERR: return "receive CQ OBM ECC error";
    default: return "unknown EIC CQE status";
  }
}
#endif

static constexpr uint64_t kEicFatalValidBit = 1ULL << 63;
static constexpr uint64_t kEicPollOoo = UINT64_MAX;
static constexpr uint64_t kEicPollFatal = UINT64_MAX - 1u;

// Latch the first fatal CQE metadata into unused sink->requested/acknowledged
// under qp->pollLock (no device sub-call / printf inside leaf pollers).
PCCL_DEVICE_INLINE void eicRecordFatalCqe(
    pcclxGinEicQp* qp, fic2_soe_hw_cqe* cqe, uint64_t cqIndex, uint8_t status) {
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  if ((atomicRead(&sink->acknowledged) & kEicFatalValidBit) == 0) {
    const uint64_t info = kEicFatalValidBit
                        | (static_cast<uint64_t>(status) << 24)
                        | (static_cast<uint64_t>(atomicRead(&cqe->opcode)) << 16)
                        | static_cast<uint64_t>(eicCqeReqId(cqe));
    storeRelaxed(&sink->requested, static_cast<unsigned long long>(cqIndex));
    membar();
    storeRelaxed(&sink->acknowledged, static_cast<unsigned long long>(info));
  }
}

PCCL_DEVICE_INLINE bool eicHasFatalCqe(pcclxGinEicQp* qp) {
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  return (atomicRead(&sink->acknowledged) & kEicFatalValidBit) != 0;
}

// Called only at depth-0 inline poll boundaries so inner leaf pollers and
// slow-path helpers never inherit libdevice vprintf's register/stack clobbers.
[[noreturn]] static __device__ __noinline__ void eicReportFatalCqe(
    pcclxGinEicQp* qp, uint64_t waitTarget) {
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  const uint64_t info = atomicRead(&sink->acknowledged);
  membar();
  const uint64_t cqIndex = atomicRead(&sink->requested);
  const uint8_t status = static_cast<uint8_t>((info >> 24) & 0xffu);
  const uint8_t opcode = static_cast<uint8_t>((info >> 16) & 0xffu);
  const uint16_t reqId = static_cast<uint16_t>(info & 0xffffu);
#ifdef PCCLX_DEVICE_GIN_EIC_ENABLE_DEBUG
  printf("GIN/EIC fatal CQE: qpn=0x%x cqn=0x%x cq_index=%llu ep=%u req_id=%u opcode=0x%02x status=0x%02x target=%llu reason=%s\n",
         qp->qpn, qp->cqn, static_cast<unsigned long long>(cqIndex),
         static_cast<unsigned>(cqIndex & (PCCLX_EIC_EP_NUM - 1u)),
         unsigned(reqId), unsigned(opcode), unsigned(status),
         static_cast<unsigned long long>(waitTarget), eicCqeErrorReason(status));
#else
  printf("GIN/EIC fatal CQE: qpn=0x%x cqn=0x%x cq_index=%llu ep=%u req_id=%u opcode=0x%02x status=0x%02x target=%llu\n",
         qp->qpn, qp->cqn, static_cast<unsigned long long>(cqIndex),
         static_cast<unsigned>(cqIndex & (PCCLX_EIC_EP_NUM - 1u)),
         unsigned(reqId), unsigned(opcode), unsigned(status),
         static_cast<unsigned long long>(waitTarget));
#endif
  __trap();
  __builtin_unreachable();
}

// Pipelined dual-EP CQE check with hoisted CQ descriptor arguments so loops do
// not reload qp->cqCqe / qp->ncqes across volatile error-path stores.
// Returns 0 = not ready/misplaced, 1 = ready & in-order, -1 = fatal CQE latched.
PCCL_DEVICE_INLINE int eicCqeReadyAt(pcclxGinEicQp* qp, fic2_soe_hw_cqe* cqCqe,
                                     uint32_t ncqes, uint64_t ticket, bool& misplaced) {
  const uint64_t slot = ticket * PCCLX_EIC_EP_NUM;
  auto* pair = cqCqe + (slot & (ncqes - 1));
  const uint8_t owner = (slot & ncqes) == 0;
  const uint8_t own0 = atomicRead(&pair[0].own);
  const uint8_t own1 = atomicRead(&pair[1].own);
  const uint16_t id = static_cast<uint16_t>(ticket);
  if (__builtin_expect(own0 == owner && own1 == owner, true)) {
    const uint8_t s0 = eicCqeStatus(pair + 0);
    const uint8_t s1 = eicCqeStatus(pair + 1);
    const uint16_t id0 = eicCqeReqId(pair + 0);
    const uint16_t id1 = eicCqeReqId(pair + 1);
    if (__builtin_expect(s0 != EIC_SOE_CQE_SUCCESS || s1 != EIC_SOE_CQE_SUCCESS, false)) {
      const unsigned ep = (s0 == EIC_SOE_CQE_SUCCESS) ? 1u : 0u;
      eicRecordFatalCqe(qp, pair + ep, slot + ep, ep ? s1 : s0);
      return -1;
    }
    misplaced = (id0 != id) || (id1 != id);
    return misplaced ? 0 : 1;
  }
  misplaced = false;
  if (own0 == owner || own1 == owner) {
    const unsigned ep = (own0 != owner) ? 1u : 0u;
    const uint8_t status = eicCqeStatus(pair + ep);
    if (__builtin_expect(status != EIC_SOE_CQE_SUCCESS, false)) {
      eicRecordFatalCqe(qp, pair + ep, slot + ep, status);
      return -1;
    }
    misplaced = eicCqeReqId(pair + ep) != id;
  }
  return 0;
}

PCCL_DEVICE_INLINE int eicCqeReady(pcclxGinEicQp* qp, uint64_t ticket, bool& misplaced) {
  return eicCqeReadyAt(qp, static_cast<fic2_soe_hw_cqe*>(qp->cqCqe), qp->ncqes, ticket, misplaced);
}

PCCL_DEVICE_INLINE pcclxGinEicReadback* eicReadbackState(pcclxGinEicQpSink* sink) {
  if (__builtin_expect(sink->version != PCCLX_GIN_EIC_VERSION || !sink->readback, false)) {
#ifdef PCCLX_DEVICE_GIN_EIC_ENABLE_DEBUG
    printf("GIN/EIC: completion tracking requires a matching EIC plugin (device ABI %d)\n", PCCLX_GIN_EIC_VERSION);
#endif
    __trap();
  }
  return sink->readback;
}

template <bool kGetWait = false>
PCCL_DEVICE_INLINE void eicFinishGets(pcclxGinEicQp* qp, uint64_t end, uint32_t* abortFlag);

PCCL_DEVICE_INLINE void eicCommitCqTail(pcclxGinEicQp* qp, uint64_t tail) {
  eicUpdateCqDb(qp, tail);
  atomicMax(reinterpret_cast<unsigned long long*>(qp->cqTail), static_cast<unsigned long long>(tail));
  lockRelease(qp->postLock, false);
}

template <bool kCreditPoll>
PCCL_DEVICE_INLINE bool eicPollDone(pcclxGinEicQp* qp, uint64_t index) {
  if (atomicRead(qp->consIdx) <= index) return false;
  if (kCreditPoll) {
    return atomicRead(qp->cqTail) / PCCLX_EIC_EP_NUM > index;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Lock-held CQ polling & GET retirement primitives.
// Caller holds qp->pollLock continuously across each entire poll round, so
// seenMask/doneMask, cqTail, rb->pending[], and consIdx updates are strictly
// atomic with respect to concurrent pollers and eicDrainGets.
// Single-source inline *Body helpers power both:
//   - <= 27 VGPR __noinline__ leaf wrappers (EicPollDispatch<true>) used by
//     eicEnsureSlotsSlow & eicPollCqAtSingle for minimal PUT/hybrid_dispatch stack,
//   - a zero-sub-call true-leaf eicPollCreditTrueLeaf (EicPollDispatch<false>)
//     used by GET credit reclamation so unrolled GET kernels avoid non-leaf
//     callee-saved VGPR clobbers.
// ---------------------------------------------------------------------------

static __device__ __noinline__ void eicTryRingDbStep(pcclxGinEicQp* qp, bool ctaShared) {
  eicTryRingPendingDb(qp, ctaShared);
}

// Fast path: scan contiguous in-order CQE pairs up to min(posted, limitEnd).
// Returns:
//   kEicPollFatal -> fatal CQE latched in sink; caller reports and traps
//   kEicPollOoo   -> OOO / tracked CQ state detected; caller runs OOO steps
//   begin         -> no in-order CQE pair ready yet
//   > begin       -> new retireEnd (batched up to 8/64 WQEs) ready to commit
PCCL_DEVICE_INLINE uint64_t eicScanInOrderBody(
    pcclxGinEicQp* qp, uint64_t limitEnd) {
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  const uint64_t begin = atomicRead(qp->consIdx);
  if (__builtin_expect(begin != (atomicRead(qp->cqTail) >> 1) || sink->trackedEnd > begin, false)) {
    return kEicPollOoo;
  }
  const uint64_t posted = atomicRead(qp->prodIdx);
  const uint64_t limit = limitEnd < posted ? limitEnd : posted;
  auto* const cqCqe = static_cast<fic2_soe_hw_cqe*>(qp->cqCqe);
  const uint32_t ncqes = qp->ncqes;
  uint64_t retireEnd = begin;
  bool misplaced = false;
  #pragma unroll 1
  while (retireEnd < limit) {
    const int st = eicCqeReadyAt(qp, cqCqe, ncqes, retireEnd, misplaced);
    if (__builtin_expect(st < 0, false)) return kEicPollFatal;
    if (st == 0) break;
    ++retireEnd;
  }
  return (retireEnd == begin && misplaced) ? kEicPollOoo : retireEnd;
}
static __device__ __noinline__ uint64_t eicScanInOrderLocked(
    pcclxGinEicQp* qp, uint64_t limitEnd) {
  return eicScanInOrderBody(qp, limitEnd);
}

// Probe one pair behind an empty head in round-robin order [0, posted-begin-1)
// so a hole cannot hide a displaced completion or fatal CQE error.
// Returns: -1 = fatal CQE, 0 = not misplaced, 1 = misplaced (enter OOO), 2 = wrapped to 0.
PCCL_DEVICE_INLINE int eicProbeBehindBody(
    pcclxGinEicQp* qp, uint32_t probeOff) {
  const uint64_t begin = atomicRead(qp->consIdx);
  const uint64_t posted = atomicRead(qp->prodIdx);
  if (posted <= begin + 1) return 0;
  const uint32_t span = static_cast<uint32_t>(posted - begin - 1);
  const bool wrap = probeOff >= span;
  const uint32_t off = wrap ? 0u : probeOff;
  bool misplaced = false;
  const int st = eicCqeReady(qp, begin + 1 + off, misplaced);
  if (__builtin_expect(st < 0, false)) return -1;
  return misplaced ? 1 : (wrap ? 2 : 0);
}
static __device__ __noinline__ int eicProbeBehindLocked(
    pcclxGinEicQp* qp, uint32_t probeOff) {
  return eicProbeBehindBody(qp, probeOff);
}

// Commit a batched CQ tail (up to 8/64 pairs in one MMIO). Returns false if
// postLock is currently contended (caller retries next iteration).
PCCL_DEVICE_INLINE bool eicCommitCqTailBody(
    pcclxGinEicQp* qp, uint64_t newCqEnd, bool ctaShared) {
  (void)ctaShared;
  if (atomicCAS(qp->postLock, 0, 1) != 0) return false;
  // System fence acquires both NIC CQE payloads and postLock state before DB write.
  __threadfence_system();
  eicCommitCqTail(qp, newCqEnd << 1);
  return true;
}
static __device__ __noinline__ bool eicCommitCqTailLocked(
    pcclxGinEicQp* qp, uint64_t newCqEnd, bool ctaShared) {
  return eicCommitCqTailBody(qp, newCqEnd, ctaShared);
}

// OOO step 1a: scan physical CQE slots [head*2 + startSlot, prodIdx*2) in
// physical pair order (EP0 then EP1 per pair), stopping early as soon as both
// the requested SQ prefix [consIdx, limit) and CQ prefix [head, limit) are
// satisfied. Because nwqes <= 32768 with one reserved slot, in-flight pairs
// are <= 32767 (0x7fff) and physical CQE offsets are < 65534 (0xfffe), so the
// verified prefix length from min(consIdx, head) (upper 16 bits) and physical
// CQE offset (lower 16 bits) pack into a single uint32_t without overflowing
// into bit 16 on ++ or colliding with sentinel UINT32_MAX.
PCCL_DEVICE_INLINE uint32_t eicFindOooReadySlotBody(
    pcclxGinEicQp* qp, uint32_t slotState, uint64_t limitEnd) {
  auto* slots = eicReadbackState(reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr))->slots;
  const uint64_t begin = atomicRead(qp->consIdx);
  const uint64_t head = atomicRead(qp->cqTail) >> 1;
  const uint64_t posted = atomicRead(qp->prodIdx);
  const uint64_t limit = limitEnd < posted ? limitEnd : posted;
  const uint64_t base = begin < head ? begin : head;
  const uint32_t need = limit > base ? static_cast<uint32_t>(limit - base) : 0u;
  const uint32_t sqStart = static_cast<uint32_t>(begin - base);
  const uint32_t cqStart = static_cast<uint32_t>(head - base);
  const uint32_t base32 = static_cast<uint32_t>(base);
  const uint32_t sqMask = qp->nwqes - 1;
  uint32_t verified = slotState >> 16;
  #pragma unroll 1
  while (verified < need) {
    const auto& entry = slots[(base32 + verified) & sqMask];
    if ((verified >= sqStart && entry.doneMask != 3) ||
        (verified >= cqStart && entry.seenMask != 3)) {
      break;
    }
    ++verified;
  }
  if (verified >= need) return UINT32_MAX;
  const uint32_t slotCount = static_cast<uint32_t>(posted - head) << 1;
  const uint32_t cqMask = qp->ncqes - 1;
  const uint32_t head32 = static_cast<uint32_t>(head);
  #pragma unroll 1
  for (uint32_t slotOff = slotState & 0xffffu; slotOff < slotCount; ++slotOff) {
    const uint8_t bit = static_cast<uint8_t>(1u << (slotOff & 1u));
    if (slots[(head32 + (slotOff >> 1)) & sqMask].seenMask & bit) continue;
    const uint32_t s = (head32 << 1) + slotOff;
    auto* cqe = static_cast<fic2_soe_hw_cqe*>(qp->cqCqe) + (s & cqMask);
    if (atomicRead(&cqe->own) == ((s & qp->ncqes) == 0)) {
      return (verified << 16) | slotOff;
    }
  }
  return UINT32_MAX;
}
static __device__ __noinline__ uint32_t eicFindOooReadySlotLocked(
    pcclxGinEicQp* qp, uint32_t slotState, uint64_t limitEnd) {
  return eicFindOooReadySlotBody(qp, slotState, limitEnd);
}

// OOO step 1b: validate status (latching fatal CQE into sink on error) and read req_id.
// Returns 16-bit req_id, or UINT32_MAX on fatal CQE.
PCCL_DEVICE_INLINE uint32_t eicReadOooReqBody(
    pcclxGinEicQp* qp, uint32_t slotOff) {
  const uint64_t s = (atomicRead(qp->cqTail) & ~1ULL) + slotOff;
  auto* cqe = static_cast<fic2_soe_hw_cqe*>(qp->cqCqe) + (s & (qp->ncqes - 1));
  const uint8_t status = eicCqeStatus(cqe);
  if (__builtin_expect(status != EIC_SOE_CQE_SUCCESS, false)) {
    eicRecordFatalCqe(qp, cqe, s, status);
    return UINT32_MAX;
  }
  return eicCqeReqId(cqe);
}
static __device__ __noinline__ uint32_t eicReadOooReqLocked(
    pcclxGinEicQp* qp, uint32_t slotOff) {
  return eicReadOooReqBody(qp, slotOff);
}

// OOO step 1c: atomically record BOTH doneMask and seenMask for (head*2 + slotOff, reqId).
PCCL_DEVICE_INLINE void eicMarkOooReqBody(
    pcclxGinEicQp* qp, uint32_t slotOff, uint32_t reqId) {
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  auto* slots = eicReadbackState(sink)->slots;
  const uint64_t begin = atomicRead(qp->consIdx);
  const uint16_t delta = static_cast<uint16_t>(static_cast<uint16_t>(reqId) - static_cast<uint16_t>(begin));
  if (delta < atomicRead(qp->prodIdx) - begin) {
    const uint32_t sqMask = qp->nwqes - 1;
    const uint8_t bit = static_cast<uint8_t>(1u << (slotOff & 1u));
    const uint64_t pos = (atomicRead(qp->cqTail) >> 1) + (slotOff >> 1);
    const uint64_t ticket = begin + delta;
    slots[static_cast<uint32_t>(ticket) & sqMask].doneMask |= bit;
    slots[static_cast<uint32_t>(pos) & sqMask].seenMask |= bit;
    if (sink->trackedEnd <= ticket) sink->trackedEnd = ticket + 1;
    if (sink->trackedEnd <= pos) sink->trackedEnd = pos + 1;
  }
}
static __device__ __noinline__ void eicMarkOooReqLocked(
    pcclxGinEicQp* qp, uint32_t slotOff, uint32_t reqId) {
  eicMarkOooReqBody(qp, slotOff, reqId);
}

// OOO step 2a: count contiguous CQ pairs ready to return to the NIC.
PCCL_DEVICE_INLINE uint32_t eicCountOooCqReadyBody(pcclxGinEicQp* qp) {
  auto* slots = eicReadbackState(reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr))->slots;
  const uint64_t head = atomicRead(qp->cqTail) >> 1;
  const uint32_t maxAdv = static_cast<uint32_t>(atomicRead(qp->prodIdx) - head);
  const uint32_t sqMask = qp->nwqes - 1;
  uint32_t adv = 0;
  #pragma unroll 1
  while (adv < maxAdv && slots[(static_cast<uint32_t>(head) + adv) & sqMask].seenMask == 3) ++adv;
  return adv;
}
static __device__ __noinline__ uint32_t eicCountOooCqReadyLocked(pcclxGinEicQp* qp) {
  return eicCountOooCqReadyBody(qp);
}

PCCL_DEVICE_INLINE void eicClearSeenMaskBody(pcclxGinEicQp* qp, uint32_t adv) {
  auto* slots = eicReadbackState(reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr))->slots;
  const uint32_t sqMask = qp->nwqes - 1;
  const uint32_t start = static_cast<uint32_t>((atomicRead(qp->cqTail) >> 1) - adv);
  #pragma unroll 1
  for (uint32_t i = 0; i < adv; ++i) {
    slots[(start + i) & sqMask].seenMask = 0;
  }
}
static __device__ __noinline__ void eicClearSeenMaskLocked(pcclxGinEicQp* qp, uint32_t adv) {
  eicClearSeenMaskBody(qp, adv);
}

// Single-pass scan & clear of contiguous completed SQ slots [begin, limit).
PCCL_DEVICE_INLINE uint64_t eicAdvanceOooConsBody(
    pcclxGinEicQp* qp, uint64_t limitEnd, bool needFence) {
  auto* slots = eicReadbackState(reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr))->slots;
  const uint32_t sqMask = qp->nwqes - 1;
  const uint64_t begin = atomicRead(qp->consIdx);
  const uint64_t posted = atomicRead(qp->prodIdx);
  const uint64_t limit = limitEnd < posted ? limitEnd : posted;
  uint64_t retireEnd = begin;
  #pragma unroll 1
  while (retireEnd < limit) {
    auto& dm = slots[static_cast<uint32_t>(retireEnd) & sqMask].doneMask;
    if (dm != 3) break;
    dm = 0;
    ++retireEnd;
  }
  if (retireEnd > begin && needFence) __threadfence_system();
  return retireEnd;
}
static __device__ __noinline__ uint64_t eicAdvanceOooConsLocked(
    pcclxGinEicQp* qp, uint64_t limitEnd, bool needFence) {
  return eicAdvanceOooConsBody(qp, limitEnd, needFence);
}

// Caller holds qp->pollLock continuously.
// True leaf (<= 23 VGPRs): record one coalesced GET destination [first, last]
// into rb->pending[] using target/rkey/address from slot (last - 1).
PCCL_DEVICE_INLINE void eicRememberTargetBody(
    pcclxGinEicQp* qp, uint64_t first, uint64_t last) {
  auto* rb = eicReadbackState(reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr));
  const uint32_t idx = static_cast<uint32_t>(last - 1) & (qp->nwqes - 1);
  const uint16_t target = rb->slots[idx].target;
  uint32_t k = 0;
  #pragma unroll 1
  while (k < rb->count && rb->pending[k].target != target) ++k;
  if (k == rb->count) {
    if (k >= rb->capacity) __trap();
    rb->pending[k].first = first;
    rb->pending[k].target = target;
    ++rb->count;
  }
  const auto* w = reinterpret_cast<const uint32_t*>(
      reinterpret_cast<uintptr_t>(qp->sqWqe) + static_cast<uintptr_t>(idx) * FIC2_SEND_WQE_BB);
  rb->pending[k].address = static_cast<uint64_t>(atomicRead(w + 8)) |
                           (static_cast<uint64_t>(atomicRead(w + 9) & 0xffffu) << 32);
  rb->pending[k].rkey = rb->slots[idx].rkey;
  rb->last = last;
}
static __device__ __noinline__ void eicRememberTargetLocked(
    pcclxGinEicQp* qp, uint64_t first, uint64_t last) {
  eicRememberTargetBody(qp, first, last);
}

// Fast path for PUT-only (postedGetEnd <= begin) and single-target local-PPU
// GET batches (otherGetEnd <= begin).
PCCL_DEVICE_INLINE uint64_t eicScanLocalGetBatchBody(
    pcclxGinEicQp* qp, uint64_t retireEnd) {
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  const uint64_t begin = atomicRead(qp->consIdx);
  if (retireEnd <= begin) return 0;
  const uint64_t posted = eicReadSqFrontier(sink->postedGetEnd);
  if (__builtin_expect(posted <= begin, true)) {
    membar();
    atomicMax(reinterpret_cast<unsigned long long*>(qp->consIdx),
              static_cast<unsigned long long>(retireEnd));
    return 0;
  }
  auto* rb = eicReadbackState(sink);
  membar();
  if (__builtin_expect(eicReadSqFrontier(rb->otherGetEnd) > begin, false)) {
    return UINT64_MAX;
  }
  const uint32_t mask = qp->nwqes - 1;
  uint64_t b = begin;
  uint64_t e = posted < retireEnd ? posted : retireEnd;
  #pragma unroll 1
  while (b < e && atomicRead(&rb->slots[static_cast<uint32_t>(e - 1) & mask].end) != e) --e;
  if (b == e) {
    membar();
    atomicMax(reinterpret_cast<unsigned long long*>(qp->consIdx),
              static_cast<unsigned long long>(retireEnd));
    return 0;
  }
  #pragma unroll 1
  while (b + 1 < e && atomicRead(&rb->slots[static_cast<uint32_t>(b) & mask].end) != b + 1) ++b;
  return (static_cast<uint64_t>(static_cast<uint32_t>(b + 1 - begin)) << 32) |
         static_cast<uint32_t>(e - begin);
}
static __device__ __noinline__ uint64_t eicScanLocalGetBatchLocked(
    pcclxGinEicQp* qp, uint64_t retireEnd) {
  return eicScanLocalGetBatchBody(qp, retireEnd);
}

// Scan next contiguous same-target GET run starting at `cursor` in
// [cursor, min(postedGetEnd, retireEnd)).
PCCL_DEVICE_INLINE uint64_t eicFindNextGetRunBody(
    pcclxGinEicQp* qp, uint64_t cursor, uint64_t retireEnd) {
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  auto* rb = eicReadbackState(sink);
  const uint64_t posted = eicReadSqFrontier(sink->postedGetEnd);
  const uint64_t end = posted < retireEnd ? posted : retireEnd;
  const uint32_t mask = qp->nwqes - 1;
  uint64_t first = 0, last = 0;
  uint16_t target = 0;
  #pragma unroll 1
  for (uint64_t i = cursor; i < end; ++i) {
    auto& slot = rb->slots[static_cast<uint32_t>(i) & mask];
    if (atomicRead(&slot.end) != i + 1) continue;
    if (first && slot.target != target) break;
    if (!first) {
      first = i + 1;
      target = slot.target;
    }
    last = i + 1;
  }
  if (!first) return 0;
  return (static_cast<uint64_t>(static_cast<uint32_t>(first - cursor)) << 32) |
         static_cast<uint32_t>(last - cursor);
}
static __device__ __noinline__ uint64_t eicFindNextGetRunLocked(
    pcclxGinEicQp* qp, uint64_t cursor, uint64_t retireEnd) {
  return eicFindNextGetRunBody(qp, cursor, retireEnd);
}

template <bool kOutlineLeaves>
struct EicPollDispatch {
  PCCL_DEVICE_INLINE static uint64_t scanInOrder(pcclxGinEicQp* qp, uint64_t l) { return eicScanInOrderLocked(qp, l); }
  PCCL_DEVICE_INLINE static int probeBehind(pcclxGinEicQp* qp, uint32_t o) { return eicProbeBehindLocked(qp, o); }
  PCCL_DEVICE_INLINE static bool commitCqTail(pcclxGinEicQp* qp, uint64_t e, bool c) { return eicCommitCqTailLocked(qp, e, c); }
  PCCL_DEVICE_INLINE static uint32_t findOooReadySlot(pcclxGinEicQp* qp, uint32_t s, uint64_t l) { return eicFindOooReadySlotLocked(qp, s, l); }
  PCCL_DEVICE_INLINE static uint32_t readOooReq(pcclxGinEicQp* qp, uint32_t s) { return eicReadOooReqLocked(qp, s); }
  PCCL_DEVICE_INLINE static void markOooReq(pcclxGinEicQp* qp, uint32_t s, uint32_t r) { eicMarkOooReqLocked(qp, s, r); }
  PCCL_DEVICE_INLINE static uint32_t countOooCqReady(pcclxGinEicQp* qp) { return eicCountOooCqReadyLocked(qp); }
  PCCL_DEVICE_INLINE static void clearSeenMask(pcclxGinEicQp* qp, uint32_t a) { eicClearSeenMaskLocked(qp, a); }
  PCCL_DEVICE_INLINE static uint64_t advanceOooCons(pcclxGinEicQp* qp, uint64_t l, bool f) { return eicAdvanceOooConsLocked(qp, l, f); }
  PCCL_DEVICE_INLINE static uint64_t scanLocalGetBatch(pcclxGinEicQp* qp, uint64_t e) { return eicScanLocalGetBatchLocked(qp, e); }
  PCCL_DEVICE_INLINE static uint64_t findNextGetRun(pcclxGinEicQp* qp, uint64_t c, uint64_t e) { return eicFindNextGetRunLocked(qp, c, e); }
  PCCL_DEVICE_INLINE static void rememberTarget(pcclxGinEicQp* qp, uint64_t f, uint64_t l) { eicRememberTargetLocked(qp, f, l); }
};

template <>
struct EicPollDispatch<false> {
  PCCL_DEVICE_INLINE static uint64_t scanInOrder(pcclxGinEicQp* qp, uint64_t l) { return eicScanInOrderBody(qp, l); }
  PCCL_DEVICE_INLINE static int probeBehind(pcclxGinEicQp* qp, uint32_t o) { return eicProbeBehindBody(qp, o); }
  PCCL_DEVICE_INLINE static bool commitCqTail(pcclxGinEicQp* qp, uint64_t e, bool c) { return eicCommitCqTailBody(qp, e, c); }
  PCCL_DEVICE_INLINE static uint32_t findOooReadySlot(pcclxGinEicQp* qp, uint32_t s, uint64_t l) { return eicFindOooReadySlotBody(qp, s, l); }
  PCCL_DEVICE_INLINE static uint32_t readOooReq(pcclxGinEicQp* qp, uint32_t s) { return eicReadOooReqBody(qp, s); }
  PCCL_DEVICE_INLINE static void markOooReq(pcclxGinEicQp* qp, uint32_t s, uint32_t r) { eicMarkOooReqBody(qp, s, r); }
  PCCL_DEVICE_INLINE static uint32_t countOooCqReady(pcclxGinEicQp* qp) { return eicCountOooCqReadyBody(qp); }
  PCCL_DEVICE_INLINE static void clearSeenMask(pcclxGinEicQp* qp, uint32_t a) { eicClearSeenMaskBody(qp, a); }
  PCCL_DEVICE_INLINE static uint64_t advanceOooCons(pcclxGinEicQp* qp, uint64_t l, bool f) { return eicAdvanceOooConsBody(qp, l, f); }
  PCCL_DEVICE_INLINE static uint64_t scanLocalGetBatch(pcclxGinEicQp* qp, uint64_t e) { return eicScanLocalGetBatchBody(qp, e); }
  PCCL_DEVICE_INLINE static uint64_t findNextGetRun(pcclxGinEicQp* qp, uint64_t c, uint64_t e) { return eicFindNextGetRunBody(qp, c, e); }
  PCCL_DEVICE_INLINE static void rememberTarget(pcclxGinEicQp* qp, uint64_t f, uint64_t l) { eicRememberTargetBody(qp, f, l); }
};

// Caller holds qp->pollLock. Executes one atomic fast-or-OOO poll round and
// publishes consIdx after retiring any completed GETs.
template <bool kOutlineLeaves = true, bool kTrackCreditEnd = false>
PCCL_DEVICE_INLINE uint64_t eicPollOneRoundLocked(
    pcclxGinEicQp* qp, uint64_t limitEnd, bool ctaShared, uint32_t& probeOff) {
  using Ops = EicPollDispatch<kOutlineLeaves>;
  uint64_t retireEnd = Ops::scanInOrder(qp, limitEnd);
  if (__builtin_expect(retireEnd == kEicPollFatal, false)) return kEicPollFatal;
  if (retireEnd == atomicRead(qp->consIdx)) {
    const int pr = Ops::probeBehind(qp, probeOff);
    if (__builtin_expect(pr < 0, false)) return kEicPollFatal;
    if (pr == 1) retireEnd = kEicPollOoo;
    else probeOff = (pr == 2) ? 1u : (probeOff + 1u);
  }
  bool fenced = false;
  if (__builtin_expect(retireEnd != kEicPollOoo, true)) {
    if (retireEnd > atomicRead(qp->consIdx)) {
      if (!Ops::commitCqTail(qp, retireEnd, ctaShared)) {
        return kTrackCreditEnd ? 0 : atomicRead(qp->consIdx);
      }
      fenced = true;
    }
  } else {
    uint32_t slotState = 0;
    #pragma unroll 1
    while ((slotState = Ops::findOooReadySlot(qp, slotState, limitEnd)) != UINT32_MAX) {
      const uint32_t slotOff = slotState & 0xffffu;
      const uint32_t reqId = Ops::readOooReq(qp, slotOff);
      if (__builtin_expect(reqId == UINT32_MAX, false)) return kEicPollFatal;
      Ops::markOooReq(qp, slotOff, reqId);
      ++slotState;
    }
    const uint32_t cqAdv = Ops::countOooCqReady(qp);
    if (cqAdv != 0) {
      if (!Ops::commitCqTail(qp, (atomicRead(qp->cqTail) >> 1) + cqAdv, ctaShared)) {
        return kTrackCreditEnd ? 0 : atomicRead(qp->consIdx);
      }
      Ops::clearSeenMask(qp, cqAdv);
      fenced = true;
    }
    retireEnd = Ops::advanceOooCons(qp, limitEnd, cqAdv == 0);
    if (cqAdv == 0 && retireEnd > atomicRead(qp->consIdx)) fenced = true;
  }
  const uint64_t begin = atomicRead(qp->consIdx);
  if (retireEnd > begin) {
    const uint64_t span = Ops::scanLocalGetBatch(qp, retireEnd);
    if (__builtin_expect(span != 0, false)) {
      if (__builtin_expect(span != UINT64_MAX, true)) {
        Ops::rememberTarget(qp, begin + (span >> 32), begin + static_cast<uint32_t>(span));
      } else {
        uint64_t cursor = begin;
        uint64_t run = 0;
        #pragma unroll 1
        while ((run = Ops::findNextGetRun(qp, cursor, retireEnd)) != 0) {
          Ops::rememberTarget(qp, cursor + (run >> 32), cursor + static_cast<uint32_t>(run));
          cursor += static_cast<uint32_t>(run);
        }
      }
      membar();
      atomicMax(reinterpret_cast<unsigned long long*>(qp->consIdx),
                static_cast<unsigned long long>(retireEnd));
    }
  }
  if (kTrackCreditEnd) {
    if (!fenced) return 0;
    const uint64_t cons = atomicRead(qp->consIdx);
    const uint64_t cq = atomicRead(qp->cqTail) >> 1;
    return cons < cq ? cons : cq;
  }
  return retireEnd;
}

// Returns 0 = completed, -1 = aborted, -2 = fatal CQE latched in sink.
static __device__ __noinline__ int eicPollCqAtSingle(
    pcclxGinEicQp* qp, uint64_t index, uint32_t* abortFlag, bool ctaShared = false) {
  using pccl::utility::testAbort;
  uint32_t steps = 0;
  uint32_t probeOff = 0;
  uint64_t acquiredEnd = 0;
  int result = 0;
  #pragma unroll 1
  while (!eicPollDone<false>(qp, index)) {
    if (__builtin_expect(eicHasFatalCqe(qp), false)) return -2;
    if (abortFlag && testAbort(abortFlag, steps)) {
      result = -1;
      break;
    }
    if (atomicCAS(qp->pollLock, 0, 1) == 0) {
      qpStateFence(ctaShared);
      if (__builtin_expect(eicHasFatalCqe(qp), false)) {
        lockRelease(qp->pollLock, ctaShared);
        return -2;
      }
      if (!eicPollDone<false>(qp, index)) {
        const uint64_t retireEnd = eicPollOneRoundLocked(qp, index + 1u, ctaShared, probeOff);
        if (__builtin_expect(retireEnd == kEicPollFatal, false)) {
          lockRelease(qp->pollLock, ctaShared);
          return -2;
        }
        if (retireEnd > acquiredEnd) acquiredEnd = retireEnd;
      }
      lockRelease(qp->pollLock, ctaShared);
    }
  }
  if (result == 0 && acquiredEnd <= index) __threadfence_system();
  return result;
}

PCCL_DEVICE_INLINE int eicPollCqAt(pcclxGinEicQp* qp, uint64_t index, uint32_t* abortFlag) {
  const int r = eicPollCqAtSingle(qp, index, abortFlag, false);
  if (__builtin_expect(r == -2, false)) eicReportFatalCqe(qp, index);
  return r;
}

PCCL_DEVICE_INLINE void eicQuiet(pcclxGinEicQp* qp, uint32_t* abortFlag) {
  const uint64_t ready = atomicRead(qp->readyHead);
  if (ready != 0) {
    eicRingPendingDb(qp, false);
    if (eicPollCqAt(qp, ready - 1, abortFlag) == 0) eicFinishGets<false>(qp, ready, abortFlag);
  }
}

// Returns false on success, true if a fatal CQE was latched in sink.
template <bool kOutlineLeaves>
PCCL_DEVICE_INLINE bool eicPollCreditsBody(
    pcclxGinEicQp* qp, uint64_t target, bool ctaShared) {
  uint32_t probeOff = 0;
  bool acquired = false;
  #pragma unroll 1
  while (!acquired && !eicPollDone<true>(qp, target)) {
    if (__builtin_expect(eicHasFatalCqe(qp), false)) return true;
    if (atomicRead(qp->prodIdx) <= target) {
      if (kOutlineLeaves) eicTryRingDbStep(qp, ctaShared);
      else eicTryRingPendingDb(qp, ctaShared);
    }
    if (atomicCAS(qp->pollLock, 0, 1) == 0) {
      qpStateFence(ctaShared);
      if (__builtin_expect(eicHasFatalCqe(qp), false)) {
        lockRelease(qp->pollLock, ctaShared);
        return true;
      }
      if (!eicPollDone<true>(qp, target)) {
        const uint64_t doneEnd = eicPollOneRoundLocked<kOutlineLeaves, true>(
            qp, target + (ctaShared ? 8u : 64u), ctaShared, probeOff);
        if (__builtin_expect(doneEnd == kEicPollFatal, false)) {
          lockRelease(qp->pollLock, ctaShared);
          return true;
        }
        if (doneEnd > target) acquired = true;
      }
      lockRelease(qp->pollLock, ctaShared);
    }
  }
  if (!acquired) __threadfence_system();
  return false;
}

// Zero-sub-call true leaf for steady-state in-order PUT/signal credit reclamation
// (e.g. barrier / dispatch / combine / PP when CQEs are already ready). Hoists
// immutable CQ descriptors, pipelines dual-EP loads, and commits CQ doorbell +
// cqTail + consIdx with no redundant fences when postedGetEnd <= begin.
// Returns: 0 = target credits reclaimed, 1 = fallback to slow poller, -1 = fatal CQE.
static __device__ __noinline__ int eicTryCreditFastLeaf(
    pcclxGinEicQp* qp, uint64_t target, bool ctaShared) {
  if (__builtin_expect(eicHasFatalCqe(qp), false)) return -1;
  const uint64_t posted = atomicRead(qp->prodIdx);
  if (__builtin_expect(posted <= target, false)) return 1;
  if (__builtin_expect(atomicCAS(qp->pollLock, 0, 1) != 0, false)) return 1;
  qpStateFence(ctaShared);
  int res = 1;
  bool needPeerFence = false;
  if (__builtin_expect(eicHasFatalCqe(qp), false)) {
    res = -1;
  } else {
    const uint64_t begin = atomicRead(qp->consIdx);
    const uint64_t head = atomicRead(qp->cqTail) >> 1;
    auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
    if (__builtin_expect(begin > target && head > target, false)) {
      res = 0;
      needPeerFence = true;
    } else if (__builtin_expect(begin == head && sink->trackedEnd <= begin &&
                                eicReadSqFrontier(sink->postedGetEnd) <= begin, true)) {
      const uint64_t want = target + (ctaShared ? 8u : 64u);
      const uint64_t limit = want < posted ? want : posted;
      auto* const cqCqe = static_cast<fic2_soe_hw_cqe*>(qp->cqCqe);
      const uint32_t ncqes = qp->ncqes;
      uint64_t retireEnd = begin;
      bool misplaced = false;
      #pragma unroll 1
      while (retireEnd < limit) {
        const int st = eicCqeReadyAt(qp, cqCqe, ncqes, retireEnd, misplaced);
        if (__builtin_expect(st < 0, false)) {
          res = -1;
          break;
        }
        if (st == 0) break;
        ++retireEnd;
      }
      if (__builtin_expect(res > 0 && retireEnd > target && atomicCAS(qp->postLock, 0, 1) == 0, true)) {
        // System fence orders CQE reads before returning CQ slots via doorbell;
        // eicCommitCqTail's postLock release (__threadfence()) orders cqTail
        // before consIdx (postedGetEnd <= begin guarantees zero GET metadata writes).
        __threadfence_system();
        eicCommitCqTail(qp, retireEnd << 1);
        atomicMax(reinterpret_cast<unsigned long long*>(qp->consIdx),
                  static_cast<unsigned long long>(retireEnd));
        res = 0;
      }
    }
  }
  lockRelease(qp->pollLock, ctaShared);
  if (__builtin_expect(needPeerFence, false)) __threadfence_system();
  return res;
}

static __device__ __noinline__ bool eicEnsureSlotsSlow(
    pcclxGinEicQp* qp, uint64_t target, bool ctaShared) {
  return eicPollCreditsBody<true>(qp, target, ctaShared);
}

PCCL_DEVICE_INLINE void eicEnsureSlotsSingle(pcclxGinEicQp* qp, uint64_t endExclusive, bool ctaShared = false) {
  uint64_t capacity = qp->nwqes;
  const uint64_t cqCapacity = qp->ncqes / PCCLX_EIC_EP_NUM;
  if (cqCapacity < capacity) capacity = cqCapacity;
  if (capacity > 1) capacity--;
  uint64_t completed = atomicRead(qp->consIdx);
  const uint64_t cqCompleted = atomicRead(qp->cqTail) / PCCLX_EIC_EP_NUM;
  if (cqCompleted < completed) completed = cqCompleted;
  if (__builtin_expect(endExclusive > completed && endExclusive - completed > capacity, false)) {
    const uint64_t target = endExclusive - capacity - 1;
    const int fast = eicTryCreditFastLeaf(qp, target, ctaShared);
    if (__builtin_expect(fast != 0, false)) {
      if (fast < 0 || eicEnsureSlotsSlow(qp, target, ctaShared)) {
        eicReportFatalCqe(qp, target);
      }
    }
  }
}

// Zero-sub-call true leaf (<= 51 VGPRs) for GET credit reclamation so unrolled
// GET callers avoid non-leaf callee-saved VGPR clobbers and stack spills.
static __device__ __noinline__ bool eicPollCreditTrueLeaf(
    pcclxGinEicQp* qp, uint64_t target, bool ctaShared) {
  return eicPollCreditsBody<false>(qp, target, ctaShared);
}

PCCL_DEVICE_INLINE uint64_t eicGroupMax(uint32_t group, uint64_t value) {
  if ((group & (group - 1)) == 0) return value;
  uint64_t target = value;
  #pragma unroll 1
  for (uint32_t lanes = group; lanes; lanes &= lanes - 1) {
    const uint64_t other = __shfl_sync(group, value, __ffs(lanes) - 1);
    if (other > target) target = other;
  }
  return target;
}

template <bool kGetWait>
struct EicReadbackOps {
  PCCL_DEVICE_INLINE static uint64_t post(pcclxGinEicReadback* rb, uint64_t address, uint32_t key) {
    auto* self = rb->self;
    uint64_t ticket = 0;
    bool done = false;
    #pragma unroll 1
    while (!done) {
      if (eicTryReserveSlot(self, 1u, ticket)) {
        eicEnsureSlotsSingle(self, ticket + 1, false);
        eicWriteRdmaWqe(self, rb->hostByte, rb->hostLkey, address, key, 1, ticket, false);
        eicSubmitSingle(self, ticket, ticket, true, false);
        done = true;
      }
    }
    return ticket;
  }
  PCCL_DEVICE_INLINE static int poll(pcclxGinEicQp* self, uint64_t ticket, uint32_t* abortFlag) {
    return eicPollCqAt(self, ticket, abortFlag);
  }
};

// Coalesced loopback READ posting & polling on rb->self, instantiated ONLY on
// the Wait() path (kGetWait=true) so Flush/Put/Get kernels never pull in
// warp-convergent intrinsics.
template <>
struct EicReadbackOps<true> {
  PCCL_DEVICE_INLINE static uint64_t post(pcclxGinEicReadback* rb, uint64_t address, uint32_t key) {
    auto* self = rb->self;
    const uint32_t group = __match_any_sync(
        __activemask(), static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(self->resvHead)));
    const uint32_t count = __popc(group);
    uint64_t cap = self->nwqes;
    const uint64_t cqCap = self->ncqes / PCCLX_EIC_EP_NUM;
    if (cqCap < cap) cap = cqCap;
    if (cap > 1) cap--;
    if (__builtin_expect(count > cap, false)) {
      return EicReadbackOps<false>::post(rb, address, key);
    }
    const int lane = pccl::utility::lane();
    const int leader = __ffs(group) - 1;
    uint64_t ticket = 0;
    bool done = false;
    #pragma unroll 1
    while (!done) {
      uint64_t base = 0;
      bool won = false;
      if (lane == leader) {
        if (eicTryReserveSlot(self, count, base)) {
          eicEnsureSlotsSingle(self, base + count, false);
          won = true;
        }
      }
      won = __shfl_sync(group, won ? 1 : 0, leader) != 0;
      if (won) {
        base = __shfl_sync(group, base, leader);
        ticket = base + __popc(group & ((1u << lane) - 1));
        eicWriteRdmaWqe(self, rb->hostByte, rb->hostLkey, address, key, 1, ticket, false);
        if (count != 1) {
          membar();
          __syncwarp(group);
        }
        if (lane == leader) eicSubmitSingle(self, base, base + count - 1, true, false);
        __syncwarp(group);
        done = true;
      }
    }
    return ticket;
  }
  PCCL_DEVICE_INLINE static int poll(pcclxGinEicQp* self, uint64_t ticket, uint32_t* abortFlag) {
    const uint32_t group = __match_any_sync(
        __activemask(), static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(self->pollLock)));
    const int leader = __ffs(group) - 1;
    const uint64_t maxTicket = eicGroupMax(group, ticket);
    int res = 0;
    if (pccl::utility::lane() == leader) {
      res = eicPollCqAtSingle(self, maxTicket, abortFlag, false);
    }
    res = __shfl_sync(group, res, leader);
    if (__builtin_expect(res == -2, false)) {
      if (pccl::utility::lane() == leader) eicReportFatalCqe(self, maxTicket);
      __trap();
    }
    if (res == 0 && pccl::utility::lane() != leader) __threadfence_system();
    return res;
  }
};

template <bool kGetWait>
static __device__ __noinline__ void eicDrainGets(
    pcclxGinEicQp* qp, pcclxGinEicQpSink* sink, uint64_t end, uint32_t* abortFlag) {
  auto* rb = sink->readback;
  hggc::atomic_ref<uint64_t, hggc::thread_scope_device> inFlightFirst(rb->inFlightFirst);
  bool pending = true;
  uint32_t steps = 0;
  #pragma unroll 1
  while (pending) {
    if (abortFlag && pccl::utility::testAbort(abortFlag, steps)) break;
    if (atomicCAS(&rb->lock, 0, 1) == 0) {
      qpStateFence(false);
      bool claimed = false;
      uint64_t address = 0;
      uint32_t key = 0;
      uint64_t first = inFlightFirst.load(hggc::memory_order_relaxed);
      if (!first && atomicCAS(qp->pollLock, 0, 1) == 0) {
        qpStateFence(false);
        if (rb->count && rb->pending[0].first <= end) {
          const auto entry = rb->pending[0];
          first = entry.first;
          inFlightFirst.store(first, hggc::memory_order_release);
          address = entry.address;
          key = entry.rkey;
          --rb->count;
          for (uint32_t i = 0; i < rb->count; ++i) rb->pending[i] = rb->pending[i + 1];
          rb->inFlightLast = rb->count ? rb->pending[0].first - 1 : rb->last;
          claimed = true;
        } else {
          pending = false;
        }
        lockRelease(qp->pollLock, false);
      }
      if (claimed) {
        rb->ticket = EicReadbackOps<kGetWait>::post(rb, address, key);
      }
      if (first) {
        if (first > end || EicReadbackOps<kGetWait>::poll(rb->self, rb->ticket, abortFlag) != 0) {
          pending = false;
        } else {
          membar();
          atomicExch(&sink->visibleGetEnd, static_cast<unsigned long long>(rb->inFlightLast));
          inFlightFirst.store(0, hggc::memory_order_relaxed);
          pending = rb->inFlightLast < end;
        }
      }
      lockRelease(&rb->lock, false);
    } else if (inFlightFirst.load(hggc::memory_order_acquire) > end) {
      pending = false;
    }
  }
  __threadfence_system();
}

template <bool kGetWait>
PCCL_DEVICE_INLINE void eicFinishGets(pcclxGinEicQp* qp, uint64_t end, uint32_t* abortFlag) {
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  const uint64_t posted = eicReadSqFrontier(sink->postedGetEnd);
  if (posted) {
    if (eicReadSqFrontier(sink->visibleGetEnd) < (posted < end ? posted : end))
      eicDrainGets<kGetWait>(qp, sink, end, abortFlag);
    else
      __threadfence_system();
  }
}

struct Segment {
  uint64_t address;
  uint32_t key;
  size_t remaining;
};

PCCL_DEVICE_INLINE void checkRange(const pcclxGinEicMemHandle* window,
                                   size_t offset, size_t bytes) {
  const size_t length = pccl::utility::loadConst(&window->bytes);
  if (offset > length || bytes > length - offset) __trap();
}

// Exact unsigned division by (2^14 - 1) = 16383 using shifts and adds only
// (converges in <= 4 iterations for any 64-bit byte offset >> 12, avoiding
// heavy software 64-bit division helpers in device code).
PCCL_DEVICE_INLINE size_t eicDiv16383(size_t page) {
  size_t q = 0;
  size_t rem = page;
  #pragma unroll 1
  while (rem >= 16384u) {
    const size_t hi = rem >> 14;
    q += hi;
    rem = (rem & 16383u) + hi;
  }
  if (rem == 16383u) ++q;
  return q;
}

static __device__ __noinline__ size_t eicSegmentIndexSlow(size_t offset) {
  return eicDiv16383(offset >> 12);
}

PCCL_DEVICE_INLINE Segment resolveSegment(const pcclxGinEicMemHandle* window,
                                          size_t offset, int peer) {
  using pccl::utility::loadConst;
  const size_t bytes = loadConst(&window->bytes);
  if (offset >= bytes) __trap();
  size_t segment = 0;
  size_t within = offset;
  if (__builtin_expect(offset >= pcclxGinEicMrSegmentBytes, false)) {
    segment = eicSegmentIndexSlow(offset);
    within = offset - segment * pcclxGinEicMrSegmentBytes;
  }
  const auto* entries = peer < 0 ? loadConst(&window->local) :
    loadConst(&window->remote) + size_t(peer) * loadConst(&window->segments);
  const auto& entry = entries[segment];
  const size_t segmentRemaining = pcclxGinEicMrSegmentBytes - within;
  return {loadConst(&entry.base) + within, loadConst(&entry.key),
          segmentRemaining < bytes - offset ? segmentRemaining : bytes - offset};
}

PCCL_DEVICE_INLINE pcclxGinEicGPUContext* getContext(pcclGinCtx ctx) {
  return static_cast<pcclxGinEicGPUContext*>(ctx.handle) + ctx.contextId;
}

PCCL_DEVICE_INLINE Segment getSignal(pcclxGinEicGPUContext* context, int peer,
                                     pcclGinSignalDescriptor signal) {
  using pccl::utility::loadConst;
  if (signal.type == PCCL_GIN_SIGNAL_TYPE_INDEXED) {
    const auto& remote = loadConst(&context->remoteSignals)[peer];
    return {loadConst(&remote.base) + loadConst(&context->signalOffset) +
              sizeof(uint64_t) * signal.indexedSignal.signalId,
            loadConst(&remote.key), sizeof(uint64_t)};
  }
  if (signal.type == PCCL_GIN_SIGNAL_TYPE_VA) {
    Segment segment = resolveSegment(static_cast<pcclxGinEicMemHandle*>(signal.vaSignal.signalWindow),
                                     signal.vaSignal.signalOffset, peer);
    if (segment.remaining < sizeof(uint64_t) || segment.address % alignof(uint64_t) != 0) __trap();
    return segment;
  }
  return {};
}

PCCL_DEVICE_INLINE void releaseFence(hggc::thread_scope required, hggc::thread_scope given) {
  if (required == hggc::thread_scope_system && given > required) __threadfence_system();
}

PCCL_DEVICE_INLINE uint64_t postTransfer(bool ctaShared, pcclxGinEicQp* qp,
    const pcclxGinEicMemHandle* remoteWin, size_t remoteOff,
    const pcclxGinEicMemHandle* localWin, size_t localOff, size_t bytes,
    int peer, bool hasSignal, Segment signal, uint64_t signalValue, bool submit) {
  if (bytes != 0) {
    checkRange(localWin, localOff, bytes);
    checkRange(remoteWin, remoteOff, bytes);
  }
  uint64_t ticket = UINT64_MAX;
  #pragma unroll 1
  do {
    Segment local{}, remote{};
    size_t chunk = bytes;
    if (bytes != 0) {
      local = resolveSegment(localWin, localOff, -1);
      remote = resolveSegment(remoteWin, remoteOff, peer);
      if (chunk > local.remaining) chunk = local.remaining;
      if (chunk > remote.remaining) chunk = remote.remaining;
      if (chunk > pcclxGinEicMaxTransferBytes) chunk = pcclxGinEicMaxTransferBytes;
    }
    const bool last = chunk == bytes;
    const bool sendSignal = last && hasSignal;
    const uint32_t count = (chunk != 0 ? 1u : 0u) + (sendSignal ? 1u : 0u);
    if (count == 0) return ticket;
    bool posted = false;
    #pragma unroll 1
    while (!posted) {
      uint64_t base = 0;
      if (eicTryReserveSlot(qp, count, base)) {
        eicEnsureSlotsSingle(qp, base + count, ctaShared);
        if (chunk != 0) {
          eicWriteRdmaWqe(qp, local.address, local.key, remote.address, remote.key,
                          static_cast<uint32_t>(chunk), base, true);
        }
        if (sendSignal) {
          eicWriteAtomicAddWqe(qp, signalValue, signal.address, signal.key, base + count - 1);
        }
        ticket = base + count - 1;
        eicSubmitSingle(qp, base, ticket, last && submit, ctaShared);
        posted = true;
      }
    }
    bytes -= chunk;
    localOff += chunk;
    remoteOff += chunk;
  } while (bytes != 0);
  return ticket;
}

struct Request {
  uint64_t ticket;
  int peer;
  uint32_t valid;
};
static_assert(sizeof(Request) <= sizeof(pcclGinRequest_t), "EIC request size");

PCCL_DEVICE_INLINE uint64_t flushAsync(pcclxGinEicQp* qp) {
  const uint64_t ready = atomicRead(qp->readyHead);
  if (ready != 0) eicRingPendingDb(qp, false);
  return ready == 0 ? UINT64_MAX : ready - 1;
}

// True-leaf (0 sub-calls, <= 54 VGPRs each) GET helpers so unrolled GET loops
// (e.g., Engram) retain 4x unrolling with 0 B stack spill and low IPRA pressure.
static __device__ __noinline__ void eicGetValidateLeaf(
    pcclxGinEicQp* qp, const pcclxGinEicMemHandle* remoteWin, size_t remoteOff,
    const pcclxGinEicMemHandle* localWin, size_t localOff, size_t bytes) {
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  (void)eicReadbackState(sink);
  checkRange(localWin, localOff, bytes);
  checkRange(remoteWin, remoteOff, bytes);
}

static __device__ __noinline__ uint64_t eicGetTryReserveLeaf(pcclxGinEicQp* qp) {
  uint64_t base = 0;
  if (!eicTryReserveSlot(qp, 1u, base)) return UINT64_MAX;
  uint64_t capacity = qp->nwqes;
  const uint64_t cqCapacity = qp->ncqes / PCCLX_EIC_EP_NUM;
  if (cqCapacity < capacity) capacity = cqCapacity;
  if (capacity > 1) capacity--;
  uint64_t completed = atomicRead(qp->consIdx);
  const uint64_t cqCompleted = atomicRead(qp->cqTail) / PCCLX_EIC_EP_NUM;
  if (cqCompleted < completed) completed = cqCompleted;
  return (base + 1 > completed && base + 1 - completed > capacity) ? ((1ULL << 63) | base) : base;
}

static __device__ __noinline__ size_t eicGetWriteLocalLeaf(
    pcclxGinEicQp* qp, const pcclxGinEicMemHandle* localWin, size_t localOff,
    size_t bytes, uint64_t base) {
  using pccl::utility::loadConst;
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  auto* rb = sink->readback;
  const size_t lseg = __builtin_expect(localOff >= pcclxGinEicMrSegmentBytes, false)
                          ? eicDiv16383(localOff >> 12) : 0;
  const size_t lwithin = localOff - lseg * pcclxGinEicMrSegmentBytes;
  size_t chunk = pcclxGinEicMrSegmentBytes - lwithin;
  if (chunk > bytes) chunk = bytes;
  if (chunk > pcclxGinEicMaxTransferBytes) chunk = pcclxGinEicMaxTransferBytes;
  const auto& le = loadConst(&localWin->local)[lseg];
  uint32_t* dst = eicGetWqeWords(qp, base);
  eicStoreSge(dst + 8, loadConst(&le.base) + lwithin, loadConst(&le.key), 0u);
  #pragma unroll 1
  for (unsigned i = 11; i < 32; ++i) storeRelaxed(dst + i, 0u);
  auto& slot = rb->slots[static_cast<uint32_t>(base) & (qp->nwqes - 1)];
  slot.rkey = loadConst(&le.localRkey);
  slot.target = loadConst(&localWin->target);
  slot.end = base + 1;
  if (slot.target != rb->home)
    atomicMax(&rb->otherGetEnd, static_cast<unsigned long long>(base + 1));
  atomicMax(&sink->postedGetEnd, static_cast<unsigned long long>(base + 1));
  return chunk;
}

template <bool kSubmit>
static __device__ __noinline__ size_t eicGetWriteRemoteSubmitLeaf(
    pcclxGinEicQp* qp, const pcclxGinEicMemHandle* remoteWin, size_t remoteOff,
    size_t localChunk, size_t bytes, uint32_t peerFlags, uint64_t base) {
  using pccl::utility::loadConst;
  const int peer = static_cast<int>(peerFlags >> 1);
  const bool ctaShared = (peerFlags & 1u) != 0;
  const size_t rseg = __builtin_expect(remoteOff >= pcclxGinEicMrSegmentBytes, false)
                          ? eicDiv16383(remoteOff >> 12) : 0;
  const size_t rwithin = remoteOff - rseg * pcclxGinEicMrSegmentBytes;
  size_t chunk = pcclxGinEicMrSegmentBytes - rwithin;
  if (chunk > localChunk) chunk = localChunk;
  const bool last = (chunk == bytes);
  const auto& re = (loadConst(&remoteWin->remote) + size_t(peer) * loadConst(&remoteWin->segments))[rseg];
  uint32_t* dst = eicGetWqeWords(qp, base);
  eicStoreSqeHeaderBody(dst, qp, base, FIC2_SOE_WR_READ, 1u, PCCLX_EIC_SQE_FLAG_SGE,
                        loadConst(&re.base) + rwithin, loadConst(&re.key));
  const uint32_t keyHi = atomicRead(dst + 10) & 1u;
  storeRelaxed(dst + 10, keyHi | ((static_cast<uint32_t>(chunk) & 0x7fffffffu) << 1));
  eicSubmitSingleBody(qp, base, base, last && kSubmit, ctaShared);
  return last ? 0 : chunk;
}

template <bool kSubmit>
PCCL_DEVICE_INLINE void eicPostGet(
    bool ctaShared, pcclxGinEicQp* qp,
    const pcclxGinEicMemHandle* remoteWin, size_t remoteOff,
    const pcclxGinEicMemHandle* localWin, size_t localOff,
    size_t bytes, int peer) {
  if (bytes == 0) return;
  eicGetValidateLeaf(qp, remoteWin, remoteOff, localWin, localOff, bytes);
  const uint32_t pf = (static_cast<uint32_t>(peer) << 1) | (ctaShared ? 1u : 0u);
  #pragma unroll 1
  for (;;) {
    uint64_t base = eicGetTryReserveLeaf(qp);
    if (__builtin_expect(base == UINT64_MAX, false)) continue;
    if (__builtin_expect((base & (1ULL << 63)) != 0, false)) {
      base &= ~(1ULL << 63);
      uint64_t cap = qp->nwqes;
      const uint64_t cqCap = qp->ncqes / PCCLX_EIC_EP_NUM;
      if (cqCap < cap) cap = cqCap;
      if (cap > 1) cap--;
      if (__builtin_expect(eicPollCreditTrueLeaf(qp, base - cap, ctaShared), false)) {
        eicReportFatalCqe(qp, base - cap);
      }
    }
    const size_t lchunk = eicGetWriteLocalLeaf(qp, localWin, localOff, bytes, base);
    const size_t done = eicGetWriteRemoteSubmitLeaf<kSubmit>(
        qp, remoteWin, remoteOff, lchunk, bytes, pf, base);
    if (__builtin_expect(done == 0, true)) break;
    bytes -= done;
    localOff += done;
    remoteOff += done;
  }
}

template <typename Coop, typename T>
PCCL_DEVICE_INLINE void postPutValue(pcclGinCtx ctx, Coop coop, int peer,
    pcclGinWindow_t dstWin, size_t dstOff, T data, pcclGinSignalDescriptor signal,
    pcclGinSignalOp_t op, uint64_t value, hggc::thread_scope required, hggc::thread_scope given,
    uint32_t flags) {
  using pccl::utility::loadConst;
  static_assert(sizeof(T) <= PCCLX_EIC_MAX_INLINE_DATA, "EIC inline data size");
  coop.sync();
  if (coop.thread_rank() == 0) {
    const bool hasSignal = signal.type != PCCL_GIN_SIGNAL_TYPE_NONE;
    if (hasSignal && op == pcclxGinSignalSet) __trap();
    const bool ctaShared = ctx.resourceSharingMode == PCCL_GIN_RESOURCE_SHARING_CTA;
    auto* context = getContext(ctx);
    auto* qp = loadConst(&context->mainQps) + peer;
    const auto remoteSignal = getSignal(context, peer, signal);
    releaseFence(required, given);
    auto* handle = static_cast<pcclxGinEicMemHandle*>(dstWin);
    checkRange(handle, dstOff, sizeof(T));
    const bool submit = !(flags & pcclGinOptFlagsAggregateRequests);
    size_t sent = 0;
    #pragma unroll 1
    while (sent < sizeof(T)) {
      const auto segment = resolveSegment(handle, dstOff + sent, peer);
      const size_t remaining = sizeof(T) - sent;
      const size_t chunk = remaining < segment.remaining ? remaining : segment.remaining;
      const bool last = remaining == chunk;
      const uint32_t count = last && hasSignal ? 2u : 1u;
      bool posted = false;
      #pragma unroll 1
      while (!posted) {
        uint64_t base = 0;
        if (eicTryReserveSlot(qp, count, base)) {
          eicEnsureSlotsSingle(qp, base + count, ctaShared);
          eicWriteInlineWqe(qp, reinterpret_cast<const uint8_t*>(&data) + sent,
                            static_cast<uint32_t>(chunk), segment.address, segment.key, base);
          if (count == 2u) {
            eicWriteAtomicAddWqe(qp, op == pcclGinSignalInc ? 1 : value,
                                 remoteSignal.address, remoteSignal.key, base + 1);
          }
          eicSubmitSingle(qp, base, base + count - 1, last && submit, ctaShared);
          posted = true;
        }
      }
      sent += chunk;
    }
  }
  coop.sync();
}

} // namespace eic
} // namespace gin
} // namespace pcclx

template <>
struct pcclGinApi_Put<PCCLX_NET_DEVICE_GIN_EIC> {
  template <typename Coop>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, int peer, bool hasWins,
      pcclGinWindow_t dstWin, size_t dstOff, pcclGinWindow_t srcWin, size_t srcOff, size_t bytes,
      pcclGinSignalDescriptor signal, pcclGinSignalOp_t op, uint64_t value,
      bool hasCounter, pcclGinCounter_t counter, bool, pcclGinDescriptorSmem*,
      hggc::thread_scope required, hggc::thread_scope given, uint32_t flags) {
    using namespace pcclx::gin::eic;
    using pccl::utility::loadConst;
    coop.sync();
    if (coop.thread_rank() == 0) {
      auto* context = getContext(ctx);
      auto* qp = loadConst(&context->mainQps) + peer;
      const bool hasSignal = signal.type != PCCL_GIN_SIGNAL_TYPE_NONE;
      if (hasSignal && op == pcclxGinSignalSet) __trap();
      releaseFence(required, given);
      const bool submit = hasCounter || !(flags & pcclGinOptFlagsAggregateRequests);
      const bool hasData = hasWins && bytes != 0;
      uint64_t ticket = UINT64_MAX;
      if (hasData || hasSignal) {
        const bool ctaShared = ctx.resourceSharingMode == PCCL_GIN_RESOURCE_SHARING_CTA;
        ticket = postTransfer(ctaShared, qp, static_cast<pcclxGinEicMemHandle*>(dstWin), dstOff,
                     static_cast<pcclxGinEicMemHandle*>(srcWin), srcOff, hasData ? bytes : 0, peer,
                     hasSignal, getSignal(context, peer, signal), op == pcclGinSignalInc ? 1 : value, submit);
      } else if (submit) {
        ticket = flushAsync(qp);
      }
      if (hasCounter && ((ticket != UINT64_MAX && eicPollCqAt(qp, ticket, ctx.abortFlag) == 0) ||
                        (!hasData && !hasSignal && ticket == UINT64_MAX))) {
        auto* counters = loadConst(&context->counters);
        hggc::atomic_ref<uint64_t, hggc::thread_scope_device> localCounter(counters[counter]);
        localCounter.fetch_add(uint64_t{1}, hggc::memory_order_release);
      }
    }
    coop.sync();
  }
};

template <>
struct pcclGinApi_Get<PCCLX_NET_DEVICE_GIN_EIC> {
  template <typename Coop>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, int peer,
      pcclGinWindow_t remoteWin, size_t remoteOff, pcclGinWindow_t localWin, size_t localOff,
      size_t bytes, bool, pcclGinDescriptorSmem*, uint32_t flags) {
    using namespace pcclx::gin::eic;
    using pccl::utility::loadConst;
    coop.sync();
    if (coop.thread_rank() == 0) {
      auto* qp = loadConst(&getContext(ctx)->mainQps) + peer;
      const bool submit = !(flags & pcclGinOptFlagsAggregateRequests);
      if (bytes == 0 && submit) flushAsync(qp);
      if (bytes != 0) {
        const bool ctaShared = ctx.resourceSharingMode == PCCL_GIN_RESOURCE_SHARING_CTA;
        if (submit) {
          eicPostGet<true>(ctaShared, qp, static_cast<pcclxGinEicMemHandle*>(remoteWin), remoteOff,
                           static_cast<pcclxGinEicMemHandle*>(localWin), localOff, bytes, peer);
        } else {
          eicPostGet<false>(ctaShared, qp, static_cast<pcclxGinEicMemHandle*>(remoteWin), remoteOff,
                            static_cast<pcclxGinEicMemHandle*>(localWin), localOff, bytes, peer);
        }
      }
    }
    coop.sync();
  }
};

template <>
struct pcclGinApi_PutValue<PCCLX_NET_DEVICE_GIN_EIC> {
  template <typename Coop, typename T>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, int peer,
      pcclGinWindow_t dstWin, size_t dstOff, T data, pcclGinSignalDescriptor signal,
      pcclGinSignalOp_t op, uint64_t value, bool, pcclGinDescriptorSmem*,
      hggc::thread_scope required, hggc::thread_scope given, uint32_t flags) {
    pcclx::gin::eic::postPutValue(ctx, coop, peer, dstWin, dstOff, data, signal, op, value, required, given, flags);
  }
};

template <>
struct pcclGinApi_Flush<PCCLX_NET_DEVICE_GIN_EIC> {
  template <typename Coop>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, hggc::memory_order, uint32_t* abortFlag) {
    using namespace pcclx::gin::eic;
    auto* qps = pccl::utility::loadConst(&getContext(ctx)->mainQps);
    for (int peer = coop.thread_rank(); peer < ctx.nRanks; peer += coop.size())
      eicQuiet(qps + peer, abortFlag);
    coop.sync();
  }
};

template <>
struct pcclGinApi_FlushAsync<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, uint32_t peer, pcclGinRequest_t* request, uint32_t) {
    using namespace pcclx::gin::eic;
    auto* qp = pccl::utility::loadConst(&getContext(ctx)->mainQps) + peer;
    *reinterpret_cast<Request*>(request) = {flushAsync(qp), static_cast<int>(peer), 1u};
  }
};

template <>
struct pcclGinApi_Wait<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinRequest_t& request, bool,
                                     pcclGinDescriptorSmem*, hggc::memory_order, uint32_t* abortFlag) {
    using namespace pcclx::gin::eic;
    const auto& req = reinterpret_cast<const Request&>(request);
    if (req.ticket != UINT64_MAX) {
      auto* qp = pccl::utility::loadConst(&getContext(ctx)->mainQps) + req.peer;
      if (eicPollCqAt(qp, req.ticket, abortFlag) == 0) eicFinishGets<true>(qp, req.ticket + 1, abortFlag);
    }
  }
};

template <>
struct pcclGinApi_GetSignalPtr<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static uint64_t* call(pcclGinCtx ctx, pcclGinSignal_t signal) {
    return pccl::utility::loadConst(&pcclx::gin::eic::getContext(ctx)->signals) + signal;
  }
};

template <>
struct pcclGinApi_ResetSignal<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinSignalDescriptor signal) {
    if (signal.type == PCCL_GIN_SIGNAL_TYPE_INDEXED) {
      *pcclGinApi_GetSignalPtr<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, signal.indexedSignal.signalId) = 0;
    } else if (signal.type == PCCL_GIN_SIGNAL_TYPE_VA) {
      auto segment = pcclx::gin::eic::resolveSegment(
        static_cast<pcclxGinEicMemHandle*>(signal.vaSignal.signalWindow), signal.vaSignal.signalOffset, -1);
      if (segment.remaining < sizeof(uint64_t) || segment.address % alignof(uint64_t) != 0) __trap();
      *reinterpret_cast<uint64_t*>(segment.address) = 0;
    }
  }
};

template <>
struct pcclGinApi_GetCounterPtr<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static uint64_t* call(pcclGinCtx ctx, pcclGinCounter_t counter) {
    return pccl::utility::loadConst(&pcclx::gin::eic::getContext(ctx)->counters) + counter;
  }
};

template <>
struct pcclGinApi_ResetCounter<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinCounter_t counter) {
    *pcclGinApi_GetCounterPtr<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, counter) = 0;
  }
};

#endif
