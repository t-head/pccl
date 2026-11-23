/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _PCCLX_DEVICE_GIN_EIC_H_
#define _PCCLX_DEVICE_GIN_EIC_H_

#include "gin_eic_device_host_common.h"
#include "gin_eic_hw.h"

namespace pccl {
namespace gin {
namespace eic {

// Memory primitives kept deliberately plain: sailSHMEM's PTX variants are all
// behind #ifdefs that are off by default, so the code paths proven to work on
// this NIC are volatile load/store plus __threadfence. Anything stronger (e.g.
// system-scoped atomic_ref) risks emitting an instruction the NIC BAR cannot
// service when the target is a mapped doorbell register.
PCCL_DEVICE_INLINE void mfence() { __threadfence_block(); }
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

PCCL_DEVICE_INLINE void lockRelease(int *lock) {
  mfence();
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
  sqe->local_cid = qp->qpn + CID_OFFSET;
  sqe->remote_vir_addr = remoteAddr;
  sqe->remote_mr_key = remoteKey;
  // SE enables the normal EIC send processing/completion path. CE remains
  // enabled because FIC2_HW_DISABLE_CE is intentionally not set.
  sqe->se = FIC2_HW_ENABLE_SE;
}

PCCL_DEVICE_INLINE void eicWriteRdmaWqe(
    pcclxGinEicQp* qp, uint64_t localAddr, __be32 localKey,
    uint64_t remoteAddr, __be32 remoteKey, uint32_t bytes, uint64_t index,
    bool write) {
  fic2_soe_hw_sqe sqe = {};
  eicFillCommon(qp, &sqe, index,
                write ? FIC2_SOE_WR_WRITE : FIC2_SOE_WR_READ,
                remoteAddr, remoteKey);
  sqe.ctrl = FIC2_SQE_FLAG_SGE;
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
  sqe.ctrl = FIC2_SQE_FLAG_INLINE_DATA;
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
  sqe.ctrl = FIC2_SQE_FLAG_INLINE_DATA;
  sqe.inline_len = MAX_INLINE_DATA;
  sqe.atomic.inline_mode.data.atomic_8B.swap_and = addValue;
  // libfic2 still describes the response SGE for NOFETCH_ADD. The value is
  // discarded in PCCL, so every QP owns an independent registered sink slot.
  sqe.atomic.inline_mode.resp.len = sizeof(uint64_t);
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

// Locks protect each QP's producer/MMIO ordering across warps. Release inside
// the retry loop so no successful lane holds a lock across another warp vote.
PCCL_DEVICE_INLINE void eicRingSqDbSerialized(pcclxGinEicQp* qp,
                                             uint64_t next) {
  uint32_t mask = __activemask();
  int lane = pccl::utility::lane();
  unsigned cursor = 0;
  bool pending = true;
  while (__any_sync(mask, pending)) {
    int issuer = eicNextWarpIssuer(mask, pending, cursor);
    if (pending && lane == issuer && atomicCAS(qp->postLock, 0, 1) == 0) {
      mfence();
      uint64_t old = atomicMax((unsigned long long*)qp->prodIdx,
                               (unsigned long long)next);
      if (next > old) {
        membar();
        eicRingDb(qp, next);
      }
      lockRelease(qp->postLock);
      pending = false;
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
      mfence();
      eicUpdateCqDb(qp, tail);
      lockRelease(qp->postLock);
      pending = false;
    }
  }
}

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
  mfence();
  if (!ringDb) return;

  eicRingSqDbSerialized(qp, next);
}

PCCL_DEVICE_INLINE void eicRingPendingDb(pcclxGinEicQp* qp) {
  uint64_t ready = atomicRead(qp->readyHead);
  if (ready == atomicRead(qp->prodIdx)) return;
  eicRingSqDbSerialized(qp, ready);
}

PCCL_DEVICE_INLINE bool eicCqeSingleEp(uint8_t opcode) {
  return opcode == FIC2_SOE_WC_SEND ||
         opcode == FIC2_SOE_WC_SEND_WITH_IMM ||
         opcode == FIC2_SOE_WC_WRITE ||
         opcode == FIC2_SOE_WC_WRITE_WITH_IMM;
}

PCCL_DEVICE_INLINE uint16_t eicCqeReqId(fic2_soe_hw_cqe* cqe) {
  uint8_t* raw = (uint8_t*)cqe;
  return (uint16_t)atomicRead(raw + 4) |
         ((uint16_t)atomicRead(raw + 5) << 8);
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
  *result = cqe;
  return true;
}

// EIC reserves two CQ slots for every WQE. Hardware is allowed to complete
// different QPs independently, so each QP serialises its own CQ scan while SQ
// issue remains concurrent. This follows lib_rpm's backward scan and advances
// the hardware consumer to the newest ready pair found in the scan window.
PCCL_DEVICE_INLINE int eicPollCqAt(pcclxGinEicQp* qp, uint64_t index,
                                   uint32_t* abortFlag) {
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
  const uint64_t targetEnd = (index + 1) * EIC_EP_NUM;
  const uint16_t targetReq = (uint16_t)index;
  unsigned pollCursor = 0;
  #pragma unroll 1
  while (__any_sync(mask, pending)) {
    int pollIssuer = eicNextWarpIssuer(mask, pending && pollingLane, pollCursor);
    bool aborted = pending && abortFlag && testAbort(abortFlag, steps);
    uint32_t aborts = __ballot_sync(mask, aborted);
    if (group & aborts) {
      result = -1;
      pending = false;
    } else if (pending && pollingLane && atomicRead(qp->consIdx) > index) {
      // A waiter for future credit can repeatedly win pollLock. A completed
      // issuer must still be able to publish the WQEs that waiter needs, so
      // observe the monotonic completion frontier without competing for it.
      pending = false;
    } else if (pending && pollingLane && pccl::utility::lane() == pollIssuer &&
               atomicCAS(qp->pollLock, 0, 1) == 0) {
      mfence();
      if (atomicRead(qp->consIdx) > index) {
        pending = false;
      } else {
        uint64_t oldTail = atomicRead(qp->cqTail);
        uint64_t scanBegin = targetEnd > qp->ncqes ? targetEnd - qp->ncqes : 0;
        if (scanBegin < oldTail) scanBegin = oldTail;
        scanBegin = (scanBegin + EIC_EP_NUM - 1) & ~(uint64_t)(EIC_EP_NUM - 1);
        bool sawReady = false;
        bool found = false;
        bool failed = false;
        uint64_t newestTail = oldTail;

        for (uint64_t scan = targetEnd; scan > scanBegin;) {
          scan -= EIC_EP_NUM;
          fic2_soe_hw_cqe* cqe = nullptr;
          if (!eicCqeReady(qp, scan, &cqe)) continue;
          uint8_t status = atomicRead((uint8_t*)&cqe->raw);
          if (status != EIC_SOE_CQE_SUCCESS) {
            failed = true;
            break;
          }
          if (!sawReady) {
            newestTail = scan + EIC_EP_NUM;
            sawReady = true;
          }
          if (eicCqeReqId(cqe) == targetReq) {
            found = true;
            break;
          }
        }

        if (failed) {
          // Like master's abort-aware wait, a supplied abort flag owns the
          // exit. No success frontier or CQ doorbell is advanced on error.
          if (abortFlag == nullptr) {
            result = -EIO;
            pending = false;
          }
        } else if (found) {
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
              mfence();
              eicUpdateCqDb(qp, newestTail);
              atomicMax((unsigned long long*)qp->cqTail, (unsigned long long)newestTail);
              lockRelease(qp->postLock);
            }
          }
          if (retired) {
            atomicMax((unsigned long long*)qp->consIdx, (unsigned long long)(index + 1));
            mfence();
            pending = false;
          }
        }
      }
      lockRelease(qp->pollLock);
    }
    // Positive means pending, zero success, negative preserves the poll error.
    int state = __shfl_sync(group, pending ? 1 : result, leader);
    pending = state > 0;
    result = pending ? 0 : state;
    // Keep every participant in the warp vote until all targets finish. In
    // particular, a completed lane must not enter another same-warp protocol
    // while a sibling is still acquiring this QP's polling lock.
  }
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

PCCL_DEVICE_INLINE bool eicEnsureSlots(
    pcclxGinEicQp* qp, uint64_t endExclusive) {
  // An EIC completion may consume two 64-byte CQ entries. Keep one WQE worth
  // of CQ capacity unused, matching lib_rpm/sailSHMEM's send-window rule, so a
  // full producer/consumer ring is never ambiguous to hardware.
  uint64_t capacity = qp->nwqes;
  uint64_t cqCapacity = qp->ncqes / EIC_EP_NUM;
  if (cqCapacity < capacity) capacity = cqCapacity;
  if (capacity > 1) capacity--;
  uint64_t completed = atomicRead(qp->consIdx);
  // Cached completions already grant these slots. Only pressure needs to
  // submit a deferred batch before waiting for more credit.
  if (endExclusive > completed && endExclusive - completed > capacity) {
    eicRingPendingDb(qp);
    return eicPollCqAt(qp, endExclusive - capacity - 1, nullptr) == 0;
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
    if (!eicEnsureSlots(qp, base + count)) return UINT64_MAX;
    if (chunk != 0)
      eicWriteRdmaWqe(qp, local.address, local.key, remote.address, remote.key,
                      static_cast<uint32_t>(chunk), base, write);
    if (sendSignal) eicWriteAtomicAddWqe(qp, signalValue, signal.address, signal.key, base + count - 1);
    ticket = base + count - 1;
    eicSubmit(qp, base, ticket, last && submit);
    bytes -= chunk;
    localOff += chunk;
    remoteOff += chunk;
  } while (bytes != 0);
  return ticket;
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

} // namespace eic
} // namespace gin
} // namespace pccl

template <>
struct pcclGinApi_Put<PCCLX_NET_DEVICE_GIN_EIC> {
  template <typename Coop>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, int peer, bool hasWins,
      pcclGinWindow_t dstWin, size_t dstOff, pcclGinWindow_t srcWin, size_t srcOff, size_t bytes,
      pcclGinSignalDescriptor signal, pcclGinSignalOp_t op, uint64_t value,
      bool hasCounter, pcclGinCounter_t counter, bool, pcclGinDescriptorSmem*,
      hggc::thread_scope required, hggc::thread_scope given, uint32_t flags) {
    using namespace pccl::gin::eic;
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
        ticket = postTransfer(qp, static_cast<pcclxGinEicMemHandle*>(dstWin), dstOff,
                     static_cast<pcclxGinEicMemHandle*>(srcWin), srcOff, hasData ? bytes : 0, peer,
                     true, hasSignal, getSignal(context, peer, signal), op == pcclGinSignalInc ? 1 : value, submit);
      } else if (submit) {
        ticket = flushAsync(qp);
      }
      if (hasCounter && ((ticket != UINT64_MAX && eicPollCqAt(qp, ticket, nullptr) == 0) ||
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
    using namespace pccl::gin::eic;
    using pccl::utility::loadConst;
    coop.sync();
    if (coop.thread_rank() == 0) {
      auto* qp = loadConst(&getContext(ctx)->mainQps) + peer;
      const bool submit = !(flags & pcclGinOptFlagsAggregateRequests);
      if (bytes == 0 && submit) flushAsync(qp);
      if (bytes != 0)
        (void)postTransfer(qp, static_cast<pcclxGinEicMemHandle*>(remoteWin), remoteOff,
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
    using namespace pccl::gin::eic;
    using pccl::utility::loadConst;
    static_assert(sizeof(T) <= MAX_INLINE_DATA, "EIC inline data size");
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
        if (!eicEnsureSlots(qp, base + count)) break;
        eicWriteInlineWqe(qp, reinterpret_cast<const char*>(&data) + sent,
                          static_cast<uint32_t>(chunk), segment.address, segment.key, base);
        if (count == 2)
          eicWriteAtomicAddWqe(qp, op == pcclGinSignalInc ? 1 : value,
                              remoteSignal.address, remoteSignal.key, base + 1);
        eicSubmit(qp, base, base + count - 1, last && !(flags & pcclGinOptFlagsAggregateRequests));
        sent += chunk;
      }
    }
    coop.sync();
  }
};

template <>
struct pcclGinApi_Flush<PCCLX_NET_DEVICE_GIN_EIC> {
  template <typename Coop>
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, Coop coop, hggc::memory_order, uint32_t* abortFlag) {
    using namespace pccl::gin::eic;
    auto* qps = pccl::utility::loadConst(&getContext(ctx)->mainQps);
    for (int peer = coop.thread_rank(); peer < ctx.nRanks; peer += coop.size())
      eicQuiet(qps + peer, abortFlag);
    coop.sync();
  }
};

template <>
struct pcclGinApi_FlushAsync<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, uint32_t peer, pcclGinRequest_t* request, uint32_t) {
    using namespace pccl::gin::eic;
    auto* qp = pccl::utility::loadConst(&getContext(ctx)->mainQps) + peer;
    *reinterpret_cast<Request*>(request) = {flushAsync(qp), static_cast<int>(peer)};
  }
};

template <>
struct pcclGinApi_Wait<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinRequest_t& request, bool,
                                     pcclGinDescriptorSmem*, hggc::memory_order, uint32_t* abortFlag) {
    using namespace pccl::gin::eic;
    const auto& req = reinterpret_cast<const Request&>(request);
    if (req.ticket != UINT64_MAX) {
      auto* qp = pccl::utility::loadConst(&getContext(ctx)->mainQps) + req.peer;
      (void)eicPollCqAt(qp, req.ticket, abortFlag);
    }
  }
};

template <>
struct pcclGinApi_GetSignalPtr<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static uint64_t* call(pcclGinCtx ctx, pcclGinSignal_t signal) {
    return pccl::utility::loadConst(&pccl::gin::eic::getContext(ctx)->signals) + signal;
  }
};

template <>
struct pcclGinApi_ResetSignal<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinSignalDescriptor signal) {
    if (signal.type == PCCL_GIN_SIGNAL_TYPE_INDEXED) {
      *pcclGinApi_GetSignalPtr<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, signal.indexedSignal.signalId) = 0;
    } else if (signal.type == PCCL_GIN_SIGNAL_TYPE_VA) {
      auto segment = pccl::gin::eic::resolveSegment(
        static_cast<pcclxGinEicMemHandle*>(signal.vaSignal.signalWindow), signal.vaSignal.signalOffset, -1);
      if (segment.remaining < sizeof(uint64_t) || segment.address % alignof(uint64_t) != 0) __trap();
      *reinterpret_cast<uint64_t*>(segment.address) = 0;
    }
  }
};

template <>
struct pcclGinApi_GetCounterPtr<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static uint64_t* call(pcclGinCtx ctx, pcclGinCounter_t counter) {
    return pccl::utility::loadConst(&pccl::gin::eic::getContext(ctx)->counters) + counter;
  }
};

template <>
struct pcclGinApi_ResetCounter<PCCLX_NET_DEVICE_GIN_EIC> {
  PCCL_DEVICE_INLINE static void call(pcclGinCtx ctx, pcclGinCounter_t counter) {
    *pcclGinApi_GetCounterPtr<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, counter) = 0;
  }
};

#endif
