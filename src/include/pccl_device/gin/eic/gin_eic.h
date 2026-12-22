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

// Memory primitives kept deliberately plain: sailSHMEM's PTX variants are all
// behind #ifdefs that are off by default, so the code paths proven to work on
// this NIC are volatile load/store plus __threadfence. Anything stronger (e.g.
// system-scoped atomic_ref) risks emitting an instruction the NIC BAR cannot
// service when the target is a mapped doorbell register.
// The caller supplies the QP sharing mode for this operation. Only the
// ordering between software issuers can be narrowed to the owning CTA.
template <bool ctaShared = false>
PCCL_DEVICE_INLINE void qpStateFence() {
  if (ctaShared) __threadfence_block();
  else __threadfence();
}
// NIC-visibility fence on the WQE->doorbell path. sailSHMEM's IBGDA_MEMBAR uses
// __threadfence() when the NIC buffers live in GPU memory, which is our case
// (SQ/CQ are device allocations), so device scope matches the reference.
PCCL_DEVICE_INLINE void membar() { __threadfence(); }

template <typename T>
PCCL_DEVICE_INLINE void storeRelaxed(T *ptr, T val) {
  *(volatile T *)ptr = val;
}

template <typename T>
PCCL_DEVICE_INLINE void storeRelease(T *ptr, T val) {
  membar();
  *(volatile T *)ptr = val;
}

template <typename T>
PCCL_DEVICE_INLINE T atomicRead(T *ptr) {
  return *(volatile T *)ptr;
}

template <bool ctaShared = false>
PCCL_DEVICE_INLINE void lockRelease(int *lock) {
  qpStateFence<ctaShared>();
  atomicExch(lock, 0);
}

// A warp must not receive interleaved tickets around its credit boundary:
// a high-ticket lane could wait for a low ticket owned by a masked sibling.
// Reserve each same-QP subgroup as one contiguous batch. The SQ floor exceeds
// the largest batch (32 lanes, two WQEs each), so credit waits target a prior
// batch whose issuer can still publish independently.
PCCL_DEVICE_INLINE uint64_t eicReserveWqeSlots(pcclxGinEicQp* qp, uint32_t n) {
  uint32_t mask = __activemask();
  uint32_t group = __match_any_sync(mask, (unsigned long long)(uintptr_t)qp->resvHead);
  if ((group & (group - 1)) == 0) return atomicAdd((unsigned long long*)qp->resvHead, (unsigned long long)n);
  int lane = pccl::utility::lane();
  int leader = __ffs(group) - 1;
  uint32_t total = 0, prefix = 0;
  for (uint32_t remaining = group; remaining; remaining &= remaining - 1) {
    int source = __ffs(remaining) - 1;
    uint32_t count = __shfl_sync(group, n, source);
    total += count;
    if (source < lane) prefix += count;
  }
  unsigned long long base = 0;
  if (lane == leader) base = atomicAdd((unsigned long long*)qp->resvHead, (unsigned long long)total);
  base = __shfl_sync(group, base, leader);
  return base + prefix;
}

// EIC uses a 128-byte WQEBB, unlike TROCE/TSOE's 64-byte WQEBB.
PCCL_DEVICE_INLINE void* eicGetWqePtr(pcclxGinEicQp* qp,
                                      uint64_t index) {
  uint32_t slot = (uint32_t)(index & (qp->nwqes - 1));
  return (void*)((uintptr_t)qp->sqWqe +
                 (uintptr_t)slot * FIC2_SEND_WQE_BB);
}

PCCL_DEVICE_INLINE void eicStoreSqe(void* dstPtr,
                                    const fic2_soe_hw_sqe* sqe) {
  uint32_t* dst = (uint32_t*)dstPtr;
  const uint32_t* src = (const uint32_t*)sqe;
  for (unsigned i = 0; i < sizeof(*sqe) / sizeof(uint32_t); i++)
    storeRelaxed(dst + i, src[i]);
}

PCCL_DEVICE_INLINE void eicFillCommon(pcclxGinEicQp* qp,
                                      fic2_soe_hw_sqe* sqe,
                                      uint64_t index, uint8_t opcode,
                                      uint64_t remoteAddr, __be32 remoteKey) {
  sqe->opcode = opcode;
  sqe->req_id = (__be16)index;
  sqe->debug_order_id = (__be16)index;
  sqe->local_cid = qp->qpn + PCCLX_EIC_CID_OFFSET;
  sqe->dscp_sel = qp->dscpSelect;
  sqe->remote_vir_addr = remoteAddr;
  sqe->remote_mr_key = remoteKey;
  // SE enables the normal EIC send processing/completion path. CE remains
  // enabled because PCCLX_EIC_HW_DISABLE_CE is intentionally not set.
  sqe->se = PCCLX_EIC_HW_ENABLE_SE;
}

PCCL_DEVICE_INLINE void eicWriteRdmaWqe(
    pcclxGinEicQp* qp, uint64_t localAddr, __be32 localKey,
    uint64_t remoteAddr, __be32 remoteKey, uint32_t bytes, uint64_t index,
    bool write) {
  fic2_soe_hw_sqe sqe = {};
  eicFillCommon(qp, &sqe, index,
                write ? FIC2_SOE_WR_WRITE : FIC2_SOE_WR_READ,
                remoteAddr, remoteKey);
  sqe.ctrl = PCCLX_EIC_SQE_FLAG_SGE;
  sqe.sg_num = 1;
  sqe.sge[0].addr = localAddr;
  sqe.sge[0].key_hi = (localKey >> 16) & 1;
  sqe.sge[0].key_lo = localKey & 0xffff;
  sqe.sge[0].len = bytes;
  eicStoreSqe(eicGetWqePtr(qp, index), &sqe);
}

PCCL_DEVICE_INLINE void eicWriteInlineWqe(
    pcclxGinEicQp* qp, const void* value, uint32_t bytes,
    uint64_t remoteAddr, __be32 remoteKey, uint64_t index) {
  fic2_soe_hw_sqe sqe = {};
  eicFillCommon(qp, &sqe, index, FIC2_SOE_WR_WRITE,
                remoteAddr, remoteKey);
  sqe.ctrl = PCCLX_EIC_SQE_FLAG_INLINE_DATA;
  sqe.inline_len = (uint8_t)bytes;
  const uint8_t* src = (const uint8_t*)value;
  for (uint32_t i = 0; i < bytes; i++) sqe.data[i] = src[i];
  eicStoreSqe(eicGetWqePtr(qp, index), &sqe);
}

PCCL_DEVICE_INLINE void eicWriteAtomicAddWqe(
    pcclxGinEicQp* qp, uint64_t addValue, uint64_t remoteAddr,
    __be32 remoteKey, uint64_t index) {
  fic2_soe_hw_sqe sqe = {};
  eicFillCommon(qp, &sqe, index, FIC2_SOE_WR_NOFETCH_ADD,
                remoteAddr, remoteKey);
  sqe.ctrl = PCCLX_EIC_SQE_FLAG_INLINE_DATA;
  sqe.inline_len = PCCLX_EIC_MAX_INLINE_DATA;
  sqe.atomic.inline_mode.data.atomic_8B.swap_and = addValue;
  // libfic2 still describes the response SGE for NOFETCH_ADD. The value is
  // discarded in PCCL, so every QP owns an independent registered sink slot.
  sqe.atomic.inline_mode.resp.len = sizeof(pcclxGinEicQpSink::atomicResponse);
  sqe.atomic.inline_mode.resp.addr = qp->sinkAddr;
  sqe.atomic.inline_mode.resp.key_hi = (qp->sinkLkey >> 16) & 1;
  sqe.atomic.inline_mode.resp.key_lo = qp->sinkLkey & 0xffff;
  eicStoreSqe(eicGetWqePtr(qp, index), &sqe);
}

PCCL_DEVICE_INLINE void eicRingDb(pcclxGinEicQp* qp, uint64_t prod) {
  uint32_t value = ((uint32_t)(prod % qp->nwqes) << 16) |
                   (qp->qpn & 0xffff);
  storeRelease((uint32_t*)qp->sqDoorbell, value);
}

PCCL_DEVICE_INLINE void eicUpdateCqDb(pcclxGinEicQp* qp,
                                      uint64_t cqTail) {
  uint32_t value = ((uint32_t)(cqTail % qp->ncqes) << 16) |
                   (qp->cqn & 0xffff);
  storeRelease((uint32_t*)qp->cqDoorbell, value);
}

PCCL_DEVICE_INLINE uint64_t eicReadSqFrontier(unsigned long long& word) {
  return hggc::atomic_ref<unsigned long long, hggc::thread_scope_device>(word)
      .load(hggc::memory_order_relaxed);
}

// MMIO writes from different issuing lanes are emitted one at a time. Keep all
// participants in the vote until completion, including under --no-simt. The
// cursor lets other QPs progress when one QP's lock or completion is pending.
PCCL_DEVICE_INLINE int eicNextWarpIssuer(uint32_t mask, bool candidate,
                                         unsigned& cursor) {
  if ((mask & (mask - 1)) == 0) return candidate ? __ffs(mask) - 1 : -1;
  uint32_t candidates = __ballot_sync(mask, candidate);
  uint32_t preferred = candidates & (0xffffffffu << cursor);
  int issuer = __ffs(preferred ? preferred : candidates) - 1;
  cursor = unsigned(issuer + 1) & 31;
  return issuer;
}

template <bool ctaShared = false>
PCCL_DEVICE_INLINE void eicAdvanceSqDoorbell(pcclxGinEicQp* qp, uint64_t next) {
  qpStateFence<ctaShared>();
  uint64_t old = atomicMax((unsigned long long*)qp->prodIdx,
                           (unsigned long long)next);
  if (next > old) {
    eicRingDb(qp, next);
  }
}

// Locks protect each QP's producer/MMIO ordering across warps. Release inside
// the retry loop so no successful lane holds a lock across another warp vote.
template <bool ctaShared = false>
PCCL_DEVICE_INLINE void eicRingSqDbSerialized(pcclxGinEicQp* qp,
                                             uint64_t next) {
  uint32_t mask = __activemask();
  int lane = pccl::utility::lane();
  unsigned cursor = 0;
  bool pending = true;
  while (__any_sync(mask, pending)) {
    int issuer = eicNextWarpIssuer(mask, pending, cursor);
    if (pending && lane == issuer && atomicCAS(qp->postLock, 0, 1) == 0) {
      eicAdvanceSqDoorbell<ctaShared>(qp, next);
      // Order MMIO from this issuer before another can ring the doorbell.
      lockRelease(qp->postLock);
      pending = false;
    }
  }
}

// Shared submitters advertise only explicit targets. A flush can still use
// the ordinary serialized path and leave this confirmed prefix conservative.
PCCL_DEVICE_INLINE void eicRingSharedSqDb(pcclxGinEicQp* qp, uint64_t next) {
  const uint32_t mask = __activemask();
  const int lane = pccl::utility::lane();
  unsigned cursor = 0;
  bool pending = true;
  bool advertised = false;
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  while (__any_sync(mask, pending)) {
    int issuer = eicNextWarpIssuer(mask, pending, cursor);
    if (pending && lane == issuer) {
      if (atomicCAS(qp->postLock, 0, 1) == 0) {
        uint64_t target = next;
        uint64_t requested = eicReadSqFrontier(sink->requested);
        // eicAdvanceSqDoorbell acquires at device scope before it publishes
        // the producer, including when taking another submitter's target.
        if (requested > next && requested <= atomicRead(qp->readyHead)) target = requested;
        eicAdvanceSqDoorbell(qp, target);
        // Order MMIO before confirming the prefix or releasing postLock. Lock
        // acquisition order may differ from ticket order, so use a monotonic ack.
        membar();
        atomicMax(&sink->acknowledged, (unsigned long long)target);
        atomicExch(qp->postLock, 0);
        pending = false;
      } else if (eicReadSqFrontier(sink->acknowledged) >= next) {
        membar();
        pending = false;
      } else if (!advertised) {
        membar();
        atomicMax(&sink->requested, (unsigned long long)next);
        advertised = true;
      }
    }
  }
}

PCCL_DEVICE_INLINE void eicRingCqDbSerialized(pcclxGinEicQp* qp,
                                             uint64_t tail) {
  uint32_t mask = __activemask();
  int lane = pccl::utility::lane();
  unsigned cursor = 0;
  bool pending = true;
  while (__any_sync(mask, pending)) {
    int issuer = eicNextWarpIssuer(mask, pending, cursor);
    if (pending && lane == issuer && atomicCAS(qp->postLock, 0, 1) == 0) {
      qpStateFence<>();
      eicUpdateCqDb(qp, tail);
      lockRelease(qp->postLock);
      pending = false;
    }
  }
}

template <bool ctaShared = false>
PCCL_DEVICE_INLINE void eicSubmit(pcclxGinEicQp* qp, uint64_t base,
                                  uint64_t end, bool ringDb) {
  uint64_t next = end + 1;
  // Another CTA may publish/ring this range, so make the WQE globally visible
  // before advancing readyHead.
  membar();
  while (atomicCAS((unsigned long long*)qp->readyHead,
                   (unsigned long long)base,
                   (unsigned long long)next) !=
         (unsigned long long)base)
    continue;
  if (!ringDb) return;
  // Only a ringing publisher must acquire earlier batches before the doorbell.
  qpStateFence<ctaShared>();

  if (ctaShared) eicRingSqDbSerialized<true>(qp, next);
  else eicRingSharedSqDb(qp, next);
}

template <bool ctaShared = false>
PCCL_DEVICE_INLINE void eicRingPendingDb(pcclxGinEicQp* qp) {
  uint64_t ready = atomicRead(qp->readyHead);
  if (ready == atomicRead(qp->prodIdx)) return;
  eicRingSqDbSerialized<ctaShared>(qp, ready);
}

// Avoid nested warp votes while siblings participate in the CQ polling protocol.
template <bool ctaShared = false>
PCCL_DEVICE_INLINE void eicTryRingPendingDb(pcclxGinEicQp* qp) {
  uint64_t ready = atomicRead(qp->readyHead);
  if (ready <= atomicRead(qp->prodIdx)) return;
  if (atomicCAS(qp->postLock, 0, 1) != 0) return;
  ready = atomicRead(qp->readyHead);
  eicAdvanceSqDoorbell<ctaShared>(qp, ready);
  lockRelease(qp->postLock);
}

PCCL_DEVICE_INLINE bool eicCqeSingleEp(uint8_t opcode) {
  return opcode == FIC2_SOE_WC_SEND ||
         opcode == FIC2_SOE_WC_SEND_WITH_IMM ||
         opcode == FIC2_SOE_WC_WRITE ||
         opcode == FIC2_SOE_WC_WRITE_WITH_IMM;
}

PCCL_DEVICE_INLINE uint8_t eicCqeStatus(fic2_soe_hw_cqe* cqe) {
  // The first wire byte is the status, independent of the alignment of raw.
  return atomicRead(reinterpret_cast<uint8_t*>(cqe));
}

PCCL_DEVICE_INLINE uint16_t eicCqeReqId(fic2_soe_hw_cqe* cqe) {
  uint8_t* raw = (uint8_t*)cqe;
  return (uint16_t)atomicRead(raw + 4) |
         ((uint16_t)atomicRead(raw + 5) << 8);
}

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

[[noreturn]] static __device__ __noinline__ void eicFatalCqe(
    pcclxGinEicQp* qp, fic2_soe_hw_cqe* cqe, uint64_t cqIndex, uint8_t status) {
  printf("GIN/EIC fatal CQE: qpn=0x%x cqn=0x%x cq_index=%llu req_id=%u opcode=0x%02x status=0x%02x reason=%s\n",
         qp->qpn, qp->cqn, static_cast<unsigned long long>(cqIndex), unsigned(eicCqeReqId(cqe)),
         unsigned(atomicRead(&cqe->opcode)), unsigned(status), eicCqeErrorReason(status));
  __trap();
  __builtin_unreachable();
}

PCCL_DEVICE_INLINE bool eicCqeReady(pcclxGinEicQp* qp,
                                    uint64_t cqeIndex,
                                    fic2_soe_hw_cqe** result) {
  fic2_soe_hw_cqe* cqe = (fic2_soe_hw_cqe*)qp->cqCqe +
                         (cqeIndex % qp->ncqes);
  uint8_t owner = atomicRead(&cqe->own);
  if (owner == 0xff) return false;
  uint8_t phase = (uint8_t)((cqeIndex / qp->ncqes) & 1);
  if (owner != (uint8_t)!phase) return false;
  if (!eicCqeSingleEp(atomicRead(&cqe->opcode))) {
    fic2_soe_hw_cqe* second = (fic2_soe_hw_cqe*)qp->cqCqe +
      ((cqeIndex + 1) % qp->ncqes);
    uint8_t secondPhase = (uint8_t)(((cqeIndex + 1) / qp->ncqes) & 1);
    if (atomicRead(&second->own) != (uint8_t)!secondPhase) return false;
  }
  // Both the target scan and credit lookahead must stop at the actual failed entry.
  const uint8_t status = eicCqeStatus(cqe);
  if (__builtin_expect(status != EIC_SOE_CQE_SUCCESS, false)) eicFatalCqe(qp, cqe, cqeIndex, status);
  *result = cqe;
  return true;
}

// EIC reserves two CQ slots for every WQE. Hardware is allowed to complete
// different QPs independently, so each QP serialises its own CQ scan while SQ
// issue remains concurrent. This follows lib_rpm's backward scan and advances
// the hardware consumer to the newest ready pair found in the scan window.
template <bool ctaShared = false>
PCCL_DEVICE_INLINE int eicPollCqAt(pcclxGinEicQp* qp, uint64_t index,
                                   uint32_t* abortFlag, bool refreshPending = false,
                                   uint64_t startCycle = 0, uint64_t timeoutCycles = UINT64_MAX) {
  using pccl::utility::testAbort;
  uint32_t steps = 0;
  uint32_t mask = __activemask();
  uint32_t group = __match_any_sync(mask, (unsigned long long)(uintptr_t)qp->pollLock);
  int leader = __ffs(group) - 1;
  bool pollingLane = pccl::utility::lane() == leader;
  // One lane polls the furthest target for each same-QP subgroup. Other lanes
  // participate in the warp vote and receive its result, rather than competing
  // for the same lock with different completion targets.
  uint64_t target = index;
  for (uint32_t remaining = group; remaining; remaining &= remaining - 1) {
    uint64_t other = __shfl_sync(group, index, __ffs(remaining) - 1);
    if (other > target) target = other;
  }
  index = target;
  bool pending = true;
  int result = 0;
  uint64_t acquiredEnd = 0;
  const uint64_t targetEnd = (index + 1) * PCCLX_EIC_EP_NUM;
  const uint16_t targetReq = (uint16_t)index;
  unsigned pollCursor = 0;
  #pragma unroll 1
  while (__any_sync(mask, pending)) {
    int pollIssuer = eicNextWarpIssuer(mask, pending && pollingLane, pollCursor);
    bool aborted = pending && abortFlag && testAbort(abortFlag, steps);
    uint32_t aborts = __ballot_sync(mask, aborted);
    const bool groupAborted = (group & aborts) != 0;
    const bool completed = !groupAborted && pending && pollingLane && atomicRead(qp->consIdx) > index;
    const bool issuePoll = !groupAborted && !completed && pccl::utility::lane() == pollIssuer;
    // prodIdx is exclusive. A doorbell already covering the target can still
    // be in flight under postLock. Only an uncovered target needs a refresh.
    if (refreshPending && issuePoll && atomicRead(qp->prodIdx) <= index)
      eicTryRingPendingDb<ctaShared>(qp);
    if (timeoutCycles != UINT64_MAX && pending && pollingLane && !completed &&
        clock64() - startCycle >= timeoutCycles) {
      result = -2;
      pending = false;
    } else if (groupAborted) {
      result = -1;
      pending = false;
    } else if (completed) {
      // A waiter for future credit can repeatedly win pollLock. A completed
      // issuer must still be able to publish the WQEs that waiter needs, so
      // observe the monotonic completion frontier without competing for it.
      pending = false;
    } else if (issuePoll && atomicCAS(qp->pollLock, 0, 1) == 0) {
      qpStateFence<ctaShared>();
      if (atomicRead(qp->consIdx) > index) {
        pending = false;
      } else {
        uint64_t oldTail = atomicRead(qp->cqTail);
        uint64_t scanBegin = targetEnd > qp->ncqes ? targetEnd - qp->ncqes : 0;
        if (scanBegin < oldTail) scanBegin = oldTail;
        scanBegin = (scanBegin + PCCLX_EIC_EP_NUM - 1) & ~(uint64_t)(PCCLX_EIC_EP_NUM - 1);
        bool sawReady = false;
        bool found = false;
        uint64_t newestTail = oldTail;
        uint64_t completedEnd = index + 1;

        for (uint64_t scan = targetEnd; scan > scanBegin;) {
          scan -= PCCLX_EIC_EP_NUM;
          fic2_soe_hw_cqe* cqe = nullptr;
          if (!eicCqeReady(qp, scan, &cqe)) continue;
          if (!sawReady) {
            newestTail = scan + PCCLX_EIC_EP_NUM;
            sawReady = true;
          }
          if (eicCqeReqId(cqe) == targetReq) {
            found = true;
            // Under credit pressure adjacent submitted WQEs may already be
            // complete. Reclaim only a consecutive prefix at its expected CQ
            // positions, stopping before any gap or unexpected ID.
            if (refreshPending && scan + PCCLX_EIC_EP_NUM == targetEnd) {
              constexpr int maxCreditBatch = ctaShared ? 8 : 16;
              const uint64_t posted = atomicRead(qp->prodIdx);
              #pragma unroll 1
              for (int count = 1; count < maxCreditBatch && completedEnd < posted; ++count) {
                fic2_soe_hw_cqe* next = nullptr;
                if (!eicCqeReady(qp, newestTail, &next) ||
                    eicCqeReqId(next) != (uint16_t)completedEnd) break;
                ++completedEnd;
                newestTail += PCCLX_EIC_EP_NUM;
              }
            }
            break;
          }
        }

        if (found) {
          // A retry may observe additional completions. Acquire each extension
          // before exposing its CQ tail or software completion frontier.
          if (acquiredEnd < completedEnd) {
            __threadfence_system();
            acquiredEnd = completedEnd;
          }
          // A scan now releases pollLock even while its target is pending.
          // Do not consume older CQEs without retiring their WQEs: another
          // waiter may still need them before this target completes.
          // Only the winning poll lane executes this branch. Never enter a
          // second warp-vote lock protocol here: its mask can include lanes
          // still in the outer poll round under --no-simt. Try this QP's posting
          // lock once, and release pollLock before retrying if it is busy.
          bool retired = true;
          if (newestTail > oldTail) {
            if (atomicCAS(qp->postLock, 0, 1) != 0) {
              retired = false;
            } else {
              qpStateFence<ctaShared>();
              eicUpdateCqDb(qp, newestTail);
              atomicMax((unsigned long long*)qp->cqTail, (unsigned long long)newestTail);
              lockRelease(qp->postLock);
            }
          }
          if (retired) {
            membar();
            atomicMax((unsigned long long*)qp->consIdx, (unsigned long long)completedEnd);
            pending = false;
          }
        }
      }
      lockRelease<ctaShared>(qp->pollLock);
    }
    // Positive means pending, zero success, negative means aborted.
    int state = __shfl_sync(group, pending ? 1 : result, leader);
    pending = state > 0;
    result = pending ? 0 : state;
    // Keep every participant in the warp vote until all targets finish. In
    // particular, a completed lane must not enter another same-warp protocol
    // while a sibling is still acquiring this QP's polling lock.
  }
  if (result == 0 && acquiredEnd == 0) __threadfence_system();
  return result;
}

PCCL_DEVICE_INLINE void eicQuiet(pcclxGinEicQp* qp,
                                 uint32_t* abortFlag) {
  uint64_t ready = atomicRead(qp->readyHead);
  if (ready != 0) {
    eicRingPendingDb(qp);
    (void)eicPollCqAt(qp, ready - 1, abortFlag);
  }
}

template <bool ctaShared = false>
PCCL_DEVICE_INLINE bool eicEnsureSlots(
    pcclxGinEicQp* qp, uint64_t endExclusive) {
  // An EIC completion may consume two 64-byte CQ entries. Keep one WQE worth
  // of CQ capacity unused, matching lib_rpm/sailSHMEM's send-window rule, so a
  // full producer/consumer ring is never ambiguous to hardware.
  uint64_t capacity = qp->nwqes;
  uint64_t cqCapacity = qp->ncqes / PCCLX_EIC_EP_NUM;
  if (cqCapacity < capacity) capacity = cqCapacity;
  if (capacity > 1) capacity--;
  uint64_t completed = atomicRead(qp->consIdx);
  // The credit poll submits pending prefixes, including ones published after
  // this reservation. Cached credits need no CQ or doorbell access.
  if (endExclusive > completed && endExclusive - completed > capacity) {
    return eicPollCqAt<ctaShared>(qp, endExclusive - capacity - 1, nullptr, true) == 0;
  }
  return true;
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

PCCL_DEVICE_INLINE Segment resolveSegment(const pcclxGinEicMemHandle* window,
                                         size_t offset, int peer) {
  using pccl::utility::loadConst;
  const size_t bytes = loadConst(&window->bytes);
  if (offset >= bytes) __trap();
  const size_t segment = offset / pcclxGinEicMrSegmentBytes;
  const size_t within = offset % pcclxGinEicMrSegmentBytes;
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

template <bool ctaShared = false>
PCCL_DEVICE_INLINE uint64_t postTransfer(pcclxGinEicQp* qp, const pcclxGinEicMemHandle* remoteWin,
    size_t remoteOff, const pcclxGinEicMemHandle* localWin, size_t localOff, size_t bytes,
    int peer, bool write, bool hasSignal, Segment signal, uint64_t signalValue, bool submit) {
  // Follow both MR boundaries. Keep the signal on the same QP and publish it
  // with the last data WQE so the peer sees a single notification.
  if (bytes != 0) {
    checkRange(localWin, localOff, bytes);
    checkRange(remoteWin, remoteOff, bytes);
  }
  uint64_t ticket = UINT64_MAX;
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
    const uint64_t base = eicReserveWqeSlots(qp, count);
    if (!eicEnsureSlots<ctaShared>(qp, base + count)) return UINT64_MAX;
    if (chunk != 0)
      eicWriteRdmaWqe(qp, local.address, local.key, remote.address, remote.key,
                      static_cast<uint32_t>(chunk), base, write);
    if (sendSignal) eicWriteAtomicAddWqe(qp, signalValue, signal.address, signal.key, base + count - 1);
    ticket = base + count - 1;
    eicSubmit<ctaShared>(qp, base, ticket, last && submit);
    bytes -= chunk;
    localOff += chunk;
    remoteOff += chunk;
  } while (bytes != 0);
  return ticket;
}

PCCL_DEVICE_INLINE uint64_t postTransfer(pcclGinCtx ctx, pcclxGinEicQp* qp,
    const pcclxGinEicMemHandle* remoteWin, size_t remoteOff, const pcclxGinEicMemHandle* localWin,
    size_t localOff, size_t bytes, int peer, bool write, bool hasSignal, Segment signal,
    uint64_t signalValue, bool submit) {
  if (ctx.resourceSharingMode == PCCL_GIN_RESOURCE_SHARING_CTA)
    return postTransfer<true>(qp, remoteWin, remoteOff, localWin, localOff, bytes, peer,
                              write, hasSignal, signal, signalValue, submit);
  return postTransfer<false>(qp, remoteWin, remoteOff, localWin, localOff, bytes, peer,
                             write, hasSignal, signal, signalValue, submit);
}

struct Request {
  uint64_t ticket;
  int peer;
};
static_assert(sizeof(Request) <= sizeof(pcclGinRequest_t), "EIC request size");

PCCL_DEVICE_INLINE uint64_t flushAsync(pcclxGinEicQp* qp) {
  const uint64_t ready = atomicRead(qp->readyHead);
  if (ready != 0) eicRingPendingDb(qp);
  return ready == 0 ? UINT64_MAX : ready - 1;
}

template <bool ctaShared, typename Coop, typename T>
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
    auto* context = getContext(ctx);
    auto* qp = loadConst(&context->mainQps) + peer;
    const auto remoteSignal = getSignal(context, peer, signal);
    releaseFence(required, given);
    checkRange(static_cast<pcclxGinEicMemHandle*>(dstWin), dstOff, sizeof(T));
    size_t sent = 0;
    while (sent < sizeof(T)) {
      const auto segment = resolveSegment(static_cast<pcclxGinEicMemHandle*>(dstWin), dstOff + sent, peer);
      const size_t remaining = sizeof(T) - sent;
      const size_t chunk = remaining < segment.remaining ? remaining : segment.remaining;
      const bool last = remaining == chunk;
      const uint32_t count = last && hasSignal ? 2 : 1;
      const uint64_t base = eicReserveWqeSlots(qp, count);
      if (!eicEnsureSlots<ctaShared>(qp, base + count)) break;
      eicWriteInlineWqe(qp, reinterpret_cast<const char*>(&data) + sent,
                        static_cast<uint32_t>(chunk), segment.address, segment.key, base);
      if (count == 2)
        eicWriteAtomicAddWqe(qp, op == pcclGinSignalInc ? 1 : value,
                            remoteSignal.address, remoteSignal.key, base + 1);
      eicSubmit<ctaShared>(qp, base, base + count - 1, last && !(flags & pcclGinOptFlagsAggregateRequests));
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
        ticket = postTransfer(ctx, qp, static_cast<pcclxGinEicMemHandle*>(dstWin), dstOff,
                     static_cast<pcclxGinEicMemHandle*>(srcWin), srcOff, hasData ? bytes : 0, peer,
                     true, hasSignal, getSignal(context, peer, signal), op == pcclGinSignalInc ? 1 : value, submit);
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
      if (bytes != 0)
        (void)postTransfer(ctx, qp, static_cast<pcclxGinEicMemHandle*>(remoteWin), remoteOff,
                           static_cast<pcclxGinEicMemHandle*>(localWin), localOff,
                           bytes, peer, false, false, {}, 0, submit);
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
    if (ctx.resourceSharingMode == PCCL_GIN_RESOURCE_SHARING_CTA)
      pcclx::gin::eic::postPutValue<true>(ctx, coop, peer, dstWin, dstOff, data, signal, op, value, required, given, flags);
    else
      pcclx::gin::eic::postPutValue<false>(ctx, coop, peer, dstWin, dstOff, data, signal, op, value, required, given, flags);
  }
};

template <>
struct pcclGinApi_Flush<PCCLX_NET_DEVICE_GIN_EIC> {
  template <typename Coop>
  PCCL_DEVICE_INLINE static pcclResult_t call(pcclGinCtx ctx, Coop coop, hggc::memory_order, uint32_t* abortFlag,
                                             uint64_t timeoutCycles) {
    using namespace pcclx::gin::eic;
    auto* qps = pccl::utility::loadConst(&getContext(ctx)->mainQps);
    uint64_t startCycle = clock64();
    for (int i = coop.thread_rank(); i < ctx.peerCount(); i += coop.size()) {
      int peer = ctx.peerAt(i);
      uint64_t ticket = flushAsync(qps + peer);
      if (ticket != UINT64_MAX && eicPollCqAt(qps + peer, ticket, abortFlag, false, startCycle, timeoutCycles) == -2)
        return pcclTimeout;
    }
    return pcclSuccess;
  }

  template <typename Coop>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, hggc::memory_order, uint32_t* abortFlag) {
    using namespace pcclx::gin::eic;
    auto* qps = pccl::utility::loadConst(&getContext(ctx)->mainQps);
    for (int i = coop.thread_rank(); i < ctx.peerCount(); i += coop.size())
      eicQuiet(qps + ctx.peerAt(i), abortFlag);
    coop.sync();
  }
};

template <>
struct pcclGinApi_FlushAsync<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, uint32_t peer, pcclGinRequest_t* request, uint32_t) {
    using namespace pcclx::gin::eic;
    auto* qp = pccl::utility::loadConst(&getContext(ctx)->mainQps) + peer;
    *reinterpret_cast<Request*>(request) = {flushAsync(qp), static_cast<int>(peer)};
  }
};

template <>
struct pcclGinApi_Wait<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static pcclResult_t call(pcclGinCtx ctx, pcclGinRequest_t& request, bool,
                                             pcclGinDescriptorSmem*, hggc::memory_order, uint32_t* abortFlag,
                                             uint64_t timeoutCycles) {
    using namespace pcclx::gin::eic;
    const auto& req = reinterpret_cast<const Request&>(request);
    if (req.ticket == UINT64_MAX) return pcclSuccess;
    auto* qp = pccl::utility::loadConst(&getContext(ctx)->mainQps) + req.peer;
    return eicPollCqAt(qp, req.ticket, abortFlag, false, clock64(), timeoutCycles) == -2 ? pcclTimeout : pcclSuccess;
  }

  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinRequest_t& request, bool,
                                     pcclGinDescriptorSmem*, hggc::memory_order, uint32_t* abortFlag) {
    using namespace pcclx::gin::eic;
    const auto& req = reinterpret_cast<const Request&>(request);
    if (req.ticket != UINT64_MAX) {
      auto* qp = pccl::utility::loadConst(&getContext(ctx)->mainQps) + req.peer;
      (void)eicPollCqAt(qp, req.ticket, abortFlag);
    }
  }
};

template <>
struct pcclGinApi_GetSignalPtr<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static pcclGinOffsetPtr call(pcclGinCtx ctx, pcclGinSignal_t signal) {
    return {pccl::utility::loadConst(&pcclx::gin::eic::getContext(ctx)->signals) + signal, 0};
  }
};

template <>
struct pcclGinApi_ResetSignal<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinSignalDescriptor signal) {
    if (signal.type == PCCL_GIN_SIGNAL_TYPE_INDEXED) {
      *pcclGinApi_GetSignalPtr<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, signal.indexedSignal.signalId).ptr = 0;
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
