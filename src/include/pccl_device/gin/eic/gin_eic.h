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
struct EicBatch {
  uint64_t first;
  uint32_t group, total, notify;
};
PCCL_DEVICE_INLINE uint64_t eicReserveWqeSlots(pcclxGinEicQp* qp, uint32_t n,
                                               bool ring = false, EicBatch* batch = nullptr) {
  uint32_t mask = __activemask();
  uint32_t group = __match_any_sync(mask, (unsigned long long)(uintptr_t)qp->resvHead);
  if ((group & (group - 1)) == 0) {
    uint64_t base = atomicAdd((unsigned long long*)qp->resvHead, (unsigned long long)n);
    if (batch) *batch = {base, group, n, ring ? n : 0u};
    return base;
  }
  int lane = pccl::utility::lane();
  int leader = __ffs(group) - 1;
  uint32_t total = 0, prefix = 0, notify = 0;
  for (uint32_t remaining = group; remaining; remaining &= remaining - 1) {
    int source = __ffs(remaining) - 1;
    // Each lane requests at most two slots. Carry the submit flag in the high bit.
    uint32_t item = __shfl_sync(group, n | (uint32_t(ring) << 31), source);
    uint32_t count = item & 0x7fffffffu;
    total += count;
    if (item >> 31) notify = total;
    if (source < lane) prefix += count;
  }
  unsigned long long base = 0;
  if (lane == leader) base = atomicAdd((unsigned long long*)qp->resvHead, (unsigned long long)total);
  base = __shfl_sync(group, base, leader);
  if (batch) *batch = {base, group, total, notify};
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

// Compare absolute positions within one QP, before the ring index wraps.
PCCL_DEVICE_INLINE uint64_t eicGroupMax(uint32_t group, uint64_t value) {
  if ((group & (group - 1)) == 0) return value;
  uint64_t target = value;
  for (uint32_t lanes = group; lanes; lanes &= lanes - 1) {
    const uint64_t other = __shfl_sync(group, value, __ffs(lanes) - 1);
    if (other > target) target = other;
  }
  return target;
}

PCCL_DEVICE_INLINE uint32_t eicSqGroup(pcclxGinEicQp* qp) {
  return __match_any_sync(__activemask(), (unsigned long long)(uintptr_t)qp->postLock);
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

// One issuer per QP. Other warps can advertise a newer explicit target even
// when the posting lock is busy. A ready but aggregated suffix stays deferred.
template <bool ctaShared = false>
PCCL_DEVICE_INLINE void eicRingSqDb(pcclxGinEicQp* qp, uint64_t next, uint32_t group) {
  next = eicGroupMax(group, next);
  if (pccl::utility::lane() == __ffs(group) - 1) {
    auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
    atomicMax(&sink->requested, (unsigned long long)next);
    bool pending = true;
    while (pending) {
      if (atomicCAS(qp->postLock, 0, 1) == 0) {
        const uint64_t requested = eicReadSqFrontier(sink->requested);
        if (requested > next && requested <= atomicRead(qp->readyHead)) next = requested;
        eicAdvanceSqDoorbell<ctaShared>(qp, next);
        // prodIdx advances before MMIO. Only acknowledge after the store.
        membar();
        atomicMax(&sink->acknowledged, (unsigned long long)next);
        atomicExch(qp->postLock, 0);
        pending = false;
      } else if (eicReadSqFrontier(sink->acknowledged) >= next) {
        membar();
        pending = false;
      }
    }
  }
  if (group & (group - 1)) __syncwarp(group);
}

template <bool ctaShared = false>
PCCL_DEVICE_INLINE void eicSubmit(pcclxGinEicQp* qp, uint64_t base,
                                  uint64_t end, bool ringDb) {
  uint64_t next = end + 1;
  // Capture submitters before readyHead retries can split a same-QP batch.
  const uint32_t group = ringDb ? eicSqGroup(qp) : 0;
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

  eicRingSqDb<ctaShared>(qp, next, group);
}

template <bool ctaShared = false>
PCCL_DEVICE_INLINE void eicRingPendingDb(pcclxGinEicQp* qp) {
  uint64_t ready = atomicRead(qp->readyHead);
  if (ready == atomicRead(qp->prodIdx)) return;
  qpStateFence<ctaShared>();
  eicRingSqDb<ctaShared>(qp, ready, eicSqGroup(qp));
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

// An error is terminal as soon as that EP publishes its slot. Only successful
// retirement needs both completions.
PCCL_DEVICE_INLINE bool eicCheckCqe(pcclxGinEicQp* qp, fic2_soe_hw_cqe* cqe,
                                    uint64_t slot, uint8_t owner) {
  if (atomicRead(&cqe->own) != owner) return false;
  const uint8_t status = eicCqeStatus(cqe);
  if (__builtin_expect(status != EIC_SOE_CQE_SUCCESS, false)) eicFatalCqe(qp, cqe, slot, status);
  return true;
}

// Fast path for two consecutive CQEs matching the next SQ ticket.
PCCL_DEVICE_INLINE bool eicCqeReady(pcclxGinEicQp* qp, uint64_t ticket, bool& misplaced) {
  const uint64_t slot = ticket * PCCLX_EIC_EP_NUM;
  auto* pair = static_cast<fic2_soe_hw_cqe*>(qp->cqCqe) + (slot & (qp->ncqes - 1));
  const uint8_t owner = (slot & qp->ncqes) == 0;
  const uint8_t own0 = atomicRead(&pair[0].own);
  const uint8_t own1 = atomicRead(&pair[1].own);
  const uint16_t id = static_cast<uint16_t>(ticket);
  if (__builtin_expect(own0 == owner && own1 == owner, true)) {
    // Both slots are published. Read the independent fields together
    // before branching so the second EP does not wait on the first.
    const uint8_t first = eicCqeStatus(pair);
    const uint8_t second = eicCqeStatus(pair + 1);
    const uint16_t id0 = eicCqeReqId(pair);
    const uint16_t id1 = eicCqeReqId(pair + 1);
    if (__builtin_expect(first != EIC_SOE_CQE_SUCCESS || second != EIC_SOE_CQE_SUCCESS, false)) {
      const unsigned ep = first == EIC_SOE_CQE_SUCCESS;
      eicFatalCqe(qp, pair + ep, slot + ep, ep ? second : first);
    }
    misplaced = id0 != id || id1 != id;
    return !misplaced;
  }
  misplaced = false;
  if (own0 == owner || own1 == owner) {
    const unsigned ep = own0 != owner;
    const uint8_t status = eicCqeStatus(pair + ep);
    if (status != EIC_SOE_CQE_SUCCESS) eicFatalCqe(qp, pair + ep, slot + ep, status);
    misplaced = eicCqeReqId(pair + ep) != id;
  }
  return false;
}

PCCL_DEVICE_INLINE pcclxGinEicReadback* eicReadbackState(pcclxGinEicQpSink* sink) {
  if (__builtin_expect(sink->version != PCCLX_GIN_EIC_VERSION || !sink->readback, false)) {
    printf("GIN/EIC: completion tracking requires a matching EIC plugin (device ABI %d)\n", PCCLX_GIN_EIC_VERSION);
    __trap();
  }
  return sink->readback;
}

// Only pollLock touches the masks. A complete physical pair frees CQ space
// independently of the two EP bits needed to complete a particular SQ ticket.
// The SQ window is < 32768, so the 16-bit distance from begin is unambiguous.
static __device__ __noinline__ void eicScanCq(pcclxGinEicQp* qp, pcclxGinEicQpSink* sink,
                                            uint64_t begin, uint64_t posted, uint64_t limit,
                                            uint64_t& sqEnd, uint64_t& cqEnd) {
  auto* slots = eicReadbackState(sink)->slots;
  const uint32_t mask = qp->nwqes - 1;
  const uint32_t cqMask = qp->ncqes - 1;
  uint64_t tracked = sink->trackedEnd;
  for (uint64_t pos = cqEnd; pos < posted; ++pos) {
    const uint64_t slot = pos * PCCLX_EIC_EP_NUM;
    auto* pair = static_cast<fic2_soe_hw_cqe*>(qp->cqCqe) + (slot & cqMask);
    const uint8_t owner = (slot & qp->ncqes) == 0;
    auto& seen = slots[pos & mask].seenMask;
    #pragma unroll
    for (unsigned ep = 0; ep < PCCLX_EIC_EP_NUM; ++ep) {
      const uint8_t bit = 1u << ep;
      if ((seen & bit) || !eicCheckCqe(qp, pair + ep, slot + ep, owner)) continue;
      const uint16_t delta = static_cast<uint16_t>(eicCqeReqId(pair + ep) - static_cast<uint16_t>(begin));
      if (delta >= posted - begin) continue;
      const uint64_t ticket = begin + delta;
      slots[ticket & mask].doneMask |= bit;
      seen |= bit;
      if (tracked <= ticket) tracked = ticket + 1;
      if (tracked <= pos) tracked = pos + 1;
    }
    if (pos == cqEnd && seen == 3) ++cqEnd;
    while (sqEnd < limit && slots[sqEnd & mask].doneMask == 3) ++sqEnd;
    if (sqEnd == limit && cqEnd >= limit) break;
  }
  // The matching CQEs may have already been returned to the NIC by a prior poll.
  while (sqEnd < limit && slots[sqEnd & mask].doneMask == 3) ++sqEnd;
  sink->trackedEnd = tracked;
}

PCCL_DEVICE_INLINE void eicRememberTarget(pcclxGinEicQp* qp, pcclxGinEicReadback* rb,
                                         uint64_t first, uint64_t last, uint16_t target) {
  uint32_t i = 0;
  while (i < rb->count && rb->pending[i].target != target) ++i;
  if (i == rb->count) {
    if (i >= rb->capacity) __trap();
    rb->pending[i].first = first;
    rb->pending[i].target = target;
    ++rb->count;
  }
  const auto* sqe = static_cast<volatile fic2_soe_hw_sqe*>(eicGetWqePtr(qp, last - 1));
  rb->pending[i].address = sqe->sge[0].addr;
  rb->pending[i].rkey = rb->slots[(last - 1) & (qp->nwqes - 1)].rkey;
  rb->last = last;
}

static __device__ __noinline__ void eicRememberGets(pcclxGinEicQp* qp, pcclxGinEicReadback* rb,
                                                    uint64_t begin, uint64_t end) {
  // Copy the last destination for each target before returning SQ credits.
  // Consecutive GETs into one device need only one lookup and one SQE load.
  membar();
  // The usual local-PPU batch only needs its first and last GET.
  if (eicReadSqFrontier(rb->otherGetEnd) <= begin) {
    const uint32_t mask = qp->nwqes - 1;
    while (begin < end && atomicRead(&rb->slots[(end - 1) & mask].end) != end) --end;
    if (begin == end) return;
    while (begin + 1 < end && atomicRead(&rb->slots[begin & mask].end) != begin + 1) ++begin;
    eicRememberTarget(qp, rb, begin + 1, end, rb->home);
    return;
  }
  uint64_t first = 0, last = 0;
  uint16_t target = 0;
  for (uint64_t i = begin; i < end; ++i) {
    auto& slot = rb->slots[i & (qp->nwqes - 1)];
    if (atomicRead(&slot.end) != i + 1) continue;
    if (first && slot.target != target) {
      eicRememberTarget(qp, rb, first, last, target);
      first = 0;
    }
    if (!first) first = i + 1;
    target = slot.target;
    last = i + 1;
  }
  if (first) eicRememberTarget(qp, rb, first, last, target);
}

PCCL_DEVICE_INLINE void eicRetireGets(pcclxGinEicQp* qp, uint64_t end) {
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  const uint64_t posted = eicReadSqFrontier(sink->postedGetEnd);
  if (posted) {
    const uint64_t begin = atomicRead(qp->consIdx);
    if (posted > begin) eicRememberGets(qp, sink->readback, begin, posted < end ? posted : end);
  }
}

template <bool getWait = false>
PCCL_DEVICE_INLINE void eicFinishGets(pcclxGinEicQp* qp, uint64_t end, uint32_t* abortFlag);

// Caller holds postLock. Order this MMIO before any other lane can ring the QP.
PCCL_DEVICE_INLINE void eicCommitCqTail(pcclxGinEicQp* qp, uint64_t tail) {
  eicUpdateCqDb(qp, tail);
  atomicMax((unsigned long long*)qp->cqTail, (unsigned long long)tail);
  lockRelease(qp->postLock);
}

// A public wait only needs its SQ prefix. A credit waiter needs both rings.
PCCL_DEVICE_INLINE bool eicPollDone(pcclxGinEicQp* qp, uint64_t index, bool credit) {
  return atomicRead(qp->consIdx) > index &&
         (!credit || atomicRead(qp->cqTail) / PCCLX_EIC_EP_NUM > index);
}

// pollLock protects the independent SQ and CQ prefixes and any saved EP bits.
template <bool ctaShared = false>
PCCL_DEVICE_INLINE int eicPollCqAt(pcclxGinEicQp* qp, uint64_t index,
                                   uint32_t* abortFlag, bool refreshPending = false) {
  using pccl::utility::testAbort;
  uint32_t steps = 0;
  uint32_t mask = __activemask();
  uint32_t group = __match_any_sync(mask, (unsigned long long)(uintptr_t)qp->pollLock);
  int leader = __ffs(group) - 1;
  bool pollingLane = pccl::utility::lane() == leader;
  // Coalesce waits on this QP, while other QP leaders poll independently.
  index = eicGroupMax(group, index);
  const bool multi = (group & (group - 1)) != 0;
  bool pending = true;
  int result = 0;
  uint64_t acquiredEnd = 0;
  uint64_t probe = 0;
  #pragma unroll 1
  while (pending) {
    uint64_t begin = 0, head = 0, retireEnd = 0, cqEnd = 0;
    bool commit = false, tracked = false;
    auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
    const bool aborted = abortFlag && testAbort(abortFlag, steps);
    const bool groupAborted = multi ? (__ballot_sync(group, aborted) & group) != 0 : aborted;
    const bool completed = !groupAborted && pollingLane && eicPollDone(qp, index, refreshPending);
    const bool issuePoll = !groupAborted && !completed && pollingLane;
    // prodIdx is exclusive. A doorbell already covering the target can still
    // be in flight under postLock. Only an uncovered target needs a refresh.
    if (refreshPending && issuePoll && atomicRead(qp->prodIdx) <= index)
      eicTryRingPendingDb<ctaShared>(qp);
    if (groupAborted) {
      result = -1;
      pending = false;
    } else if (completed) {
      // A waiter for future credit can repeatedly win pollLock. A completed
      // issuer must still be able to publish the WQEs that waiter needs, so
      // observe the monotonic completion frontier without competing for it.
      pending = false;
    } else if (issuePoll && atomicCAS(qp->pollLock, 0, 1) == 0) {
      qpStateFence<ctaShared>();
      begin = atomicRead(qp->consIdx);
      head = atomicRead(qp->cqTail) / PCCLX_EIC_EP_NUM;
      if (begin > index && (!refreshPending || head > index)) {
        pending = false;
      } else {
        const uint64_t posted = atomicRead(qp->prodIdx);
        constexpr int maxCreditBatch = ctaShared ? 8 : 64;
        uint64_t limit = index + (refreshPending ? maxCreditBatch : 1);
        if (limit > posted) limit = posted;
        retireEnd = begin;
        cqEnd = head;
        tracked = begin != head || sink->trackedEnd > begin;
        if (!tracked) {
          #pragma unroll 1
          while (retireEnd < limit && eicCqeReady(qp, retireEnd, tracked)) ++retireEnd;
          cqEnd = retireEnd;
          // A delayed owner alone is common. Probe one more pair per retry
          // so a gap cannot hide a displaced completion or a later error.
          if (!tracked && retireEnd == begin && posted > begin + 1) {
            if (probe <= begin || probe >= posted) probe = begin + 1;
            (void)eicCqeReady(qp, probe++, tracked);
          }
          // Commit the ordered prefix before interpreting any displaced IDs.
          if (retireEnd != begin) tracked = false;
        }
        if (tracked)
          eicScanCq(qp, sink, begin, posted, limit, retireEnd, cqEnd);
        if (retireEnd > begin || cqEnd > head) {
          if (acquiredEnd < retireEnd || tracked) {
            __threadfence_system();
            acquiredEnd = retireEnd;
          }
          if (cqEnd == head) {
            commit = true;
          } else if (atomicCAS(qp->postLock, 0, 1) == 0) {
            qpStateFence<ctaShared>();
            commit = true;
          }
        }
      }
      if (!commit) lockRelease<ctaShared>(qp->pollLock);
    }
    if (commit && cqEnd > head) eicCommitCqTail(qp, cqEnd * PCCLX_EIC_EP_NUM);
    if (commit) {
      if (tracked) {
        auto* slots = sink->readback->slots;
        const uint32_t slotMask = qp->nwqes - 1;
        for (uint64_t i = head; i < cqEnd; ++i) slots[i & slotMask].seenMask = 0;
        for (uint64_t i = begin; i < retireEnd; ++i) slots[i & slotMask].doneMask = 0;
      }
      if (retireEnd > begin) {
        eicRetireGets(qp, retireEnd);
        membar();
        atomicMax((unsigned long long*)qp->consIdx, (unsigned long long)retireEnd);
      }
      lockRelease<ctaShared>(qp->pollLock);
      pending = retireEnd <= index || (refreshPending && cqEnd <= index);
    }
    // Broadcast only after both locks have been released.
    if (multi) {
      int state = __shfl_sync(group, pending ? 1 : result, leader);
      pending = state > 0;
      result = pending ? 0 : state;
    }
  }
  if (result == 0 && acquiredEnd <= index) __threadfence_system();
  return result;
}

PCCL_DEVICE_INLINE void eicQuiet(pcclxGinEicQp* qp,
                                 uint32_t* abortFlag) {
  uint64_t ready = atomicRead(qp->readyHead);
  if (ready != 0) {
    eicRingPendingDb(qp);
    if (eicPollCqAt(qp, ready - 1, abortFlag) == 0) eicFinishGets(qp, ready, abortFlag);
  }
}

template <bool ctaShared>
static __device__ __noinline__ bool eicPollCredits(pcclxGinEicQp* qp, uint64_t index) {
  return eicPollCqAt<ctaShared>(qp, index, nullptr, true) == 0;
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
  const uint64_t cqCompleted = atomicRead(qp->cqTail) / PCCLX_EIC_EP_NUM;
  if (cqCompleted < completed) completed = cqCompleted;
  // The credit poll submits pending prefixes, including ones published after
  // this reservation. Cached credits need no CQ or doorbell access.
  if (endExclusive > completed && endExclusive - completed > capacity) {
    return eicPollCredits<ctaShared>(qp, endExclusive - capacity - 1);
  }
  return true;
}

// Give each data QP its own READ and ticket. Lanes sharing a self SQ can
// publish their contiguous WQEs together after every writer's device fence.
PCCL_DEVICE_INLINE uint64_t eicPostReadback(pcclxGinEicReadback* rb, uint64_t address, uint32_t key) {
  auto* self = rb->self;
  const uint32_t group = __match_any_sync(__activemask(), (unsigned long long)(uintptr_t)self->resvHead);
  const int lane = pccl::utility::lane();
  const int leader = __ffs(group) - 1;
  const uint32_t count = __popc(group);
  uint64_t base = 0;
  if (lane == leader) {
    base = atomicAdd((unsigned long long*)self->resvHead, (unsigned long long)count);
    if (!eicEnsureSlots(self, base + count)) __trap();
  }
  base = __shfl_sync(group, base, leader);
  const uint64_t ticket = base + __popc(group & ((1u << lane) - 1));
  eicWriteRdmaWqe(self, rb->hostByte, rb->hostLkey, address, key, 1, ticket, false);
  if (count != 1) {
    membar();
    __syncwarp(group);
  }
  if (lane == leader) eicSubmit<false>(self, base, base + count - 1, true);
  __syncwarp(group);
  return ticket;
}

// Issue one self READ for the completed GET batch. The separate lock keeps the
// sampled MR in use until the READ finishes. SQ posting and credit polling
// never take this lock, including when the application's peer is self.
template <bool getWait>
static __device__ __noinline__ void eicDrainGets(pcclxGinEicQp* qp, pcclxGinEicQpSink* sink,
                                                uint64_t end, uint32_t* abortFlag) {
  auto* rb = sink->readback;
  hggc::atomic_ref<uint64_t, hggc::thread_scope_device> inFlightFirst(rb->inFlightFirst);
  const uint32_t mask = __activemask();
  const uint32_t group = __match_any_sync(mask, (unsigned long long)(uintptr_t)qp);
  const int leader = __ffs(group) - 1;
  const uint64_t target = eicGroupMax(group, end);
  // Independent data QPs can finish polling at different times. Join only
  // the waiters whose readback is handled by this leader.
  bool pending = pccl::utility::lane() == leader;
  uint32_t steps = 0;
  while (pending) {
    if (abortFlag && pccl::utility::testAbort(abortFlag, steps)) break;
    if (atomicCAS(&rb->lock, 0, 1) == 0) {
      qpStateFence<>();
      bool claimed = false;
      uint64_t address = 0;
      uint32_t key = 0;
      uint64_t first = inFlightFirst.load(hggc::memory_order_relaxed);
      if (!first && atomicCAS(qp->pollLock, 0, 1) == 0) {
        qpStateFence<>();
        // Always claim the oldest destination. For A,B,A a READ from A
        // covers both A requests, but cannot publish visibility past B.
        if (rb->count && rb->pending[0].first <= target) {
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
        lockRelease(qp->pollLock);
      }
      if (claimed) {
        if (getWait) {
          rb->ticket = eicPostReadback(rb, address, key);
        } else {
          const uint64_t ticket = eicReserveWqeSlots(rb->self, 1);
          if (!eicEnsureSlots(rb->self, ticket + 1)) __trap();
          eicWriteRdmaWqe(rb->self, rb->hostByte, rb->hostLkey, address, key, 1, ticket, false);
          eicSubmit<false>(rb->self, ticket, ticket, true);
          rb->ticket = ticket;
        }
      }
      if (first) {
        if (first > target || eicPollCqAt(rb->self, rb->ticket, abortFlag) != 0) {
          pending = false;
        } else {
          membar();
          atomicExch(&sink->visibleGetEnd, (unsigned long long)rb->inFlightLast);
          inFlightFirst.store(0, hggc::memory_order_relaxed);
          // Another target or a resumed READ may cover only a prefix.
          pending = rb->inFlightLast < target;
        }
      }
      lockRelease(&rb->lock);
    } else if (inFlightFirst.load(hggc::memory_order_acquire) > target) {
      // The owner claims batches in ticket order. Every GET through this
      // target was already visible before it claimed the later batch.
      pending = false;
    }
  }
  if (group & (group - 1)) __syncwarp(group);
  __threadfence_system();
}

template <bool getWait>
PCCL_DEVICE_INLINE void eicFinishGets(pcclxGinEicQp* qp, uint64_t end, uint32_t* abortFlag) {
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  const uint64_t posted = eicReadSqFrontier(sink->postedGetEnd);
  if (posted) {
    if (eicReadSqFrontier(sink->visibleGetEnd) < (posted < end ? posted : end))
      eicDrainGets<getWait>(qp, sink, end, abortFlag);
    else
      __threadfence_system();  // Acquire a READ completed by another waiter.
  }
}

template <bool ctaShared>
PCCL_DEVICE_INLINE void eicSubmitBatch(pcclxGinEicQp* qp, const EicBatch& batch) {
  const uint32_t group = batch.group;
  const int leader = __ffs(group) - 1;
  const bool multi = (group & (group - 1)) != 0;
  membar();
  if (multi) __syncwarp(group);
  if (pccl::utility::lane() == leader) {
    const uint64_t base = batch.first;
    while (atomicCAS((unsigned long long*)qp->readyHead,
                     (unsigned long long)base, (unsigned long long)(base + batch.total)) != base)
      continue;
    if (batch.notify) {
      qpStateFence<ctaShared>();
      eicRingSqDb<ctaShared>(qp, base + batch.notify, 1u << leader);
    }
  }
  if (multi) __syncwarp(group);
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
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
  if (bytes != 0) {
    checkRange(localWin, localOff, bytes);
    checkRange(remoteWin, remoteOff, bytes);
    if (!write) (void)eicReadbackState(sink);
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
    EicBatch batch;
    const uint64_t base = write ? eicReserveWqeSlots(qp, count, last && submit, &batch)
                                : eicReserveWqeSlots(qp, count);
    if (!eicEnsureSlots<ctaShared>(qp, base + count)) return UINT64_MAX;
    if (chunk != 0)
      eicWriteRdmaWqe(qp, local.address, local.key, remote.address, remote.key,
                      static_cast<uint32_t>(chunk), base, write);
    if (!write && chunk != 0) {
      auto& slot = sink->readback->slots[base % qp->nwqes];
      auto* segments = pccl::utility::loadConst(&localWin->local);
      slot.rkey = pccl::utility::loadConst(&segments[localOff / pcclxGinEicMrSegmentBytes].localRkey);
      slot.target = pccl::utility::loadConst(&localWin->target);
      slot.end = base + 1;
      if (slot.target != sink->readback->home)
        atomicMax(&sink->readback->otherGetEnd, (unsigned long long)(base + 1));
      atomicMax(&sink->postedGetEnd, (unsigned long long)(base + 1));
    }
    if (sendSignal) eicWriteAtomicAddWqe(qp, signalValue, signal.address, signal.key, base + count - 1);
    ticket = base + count - 1;
    if (write) eicSubmitBatch<ctaShared>(qp, batch);
    else eicSubmit<ctaShared>(qp, base, ticket, last && submit);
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
  uint32_t valid;  // A first completion for peer zero must differ from an unused all-zero slot.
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
      EicBatch batch;
      const uint64_t base = eicReserveWqeSlots(qp, count, last && !(flags & pcclGinOptFlagsAggregateRequests), &batch);
      if (!eicEnsureSlots<ctaShared>(qp, base + count)) break;
      eicWriteInlineWqe(qp, reinterpret_cast<const char*>(&data) + sent,
                        static_cast<uint32_t>(chunk), segment.address, segment.key, base);
      if (count == 2)
        eicWriteAtomicAddWqe(qp, op == pcclGinSignalInc ? 1 : value,
                            remoteSignal.address, remoteSignal.key, base + 1);
      eicSubmitBatch<ctaShared>(qp, batch);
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
      auto* qps = pccl::utility::loadConst(&getContext(ctx)->mainQps);
      auto* qp = qps + req.peer;
      // Capture the shared self SQ before polling can split the warp. Only
      // batch requests that cover a pending GET in this context.
      const uint32_t mask = __activemask();
      auto* state = reinterpret_cast<pcclxGinEicQpSink*>(qp->sinkAddr);
      const uint64_t posted = eicReadSqFrontier(state->postedGetEnd);
      const bool batch = posted && posted <= req.ticket + 1 && eicReadSqFrontier(state->visibleGetEnd) < posted;
      const uint32_t group = __match_any_sync(mask, (unsigned long long)(uintptr_t)(batch ? qps : nullptr));
      const int result = eicPollCqAt(qp, req.ticket, abortFlag);
      // Join once outside the locks, including aborted lanes. The reader
      // rechecks visibility and can skip work completed by another waiter.
      if (batch && (group & (group - 1))) __syncwarp(group);
      if (result == 0) eicFinishGets<true>(qp, req.ticket + 1, abortFlag);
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
