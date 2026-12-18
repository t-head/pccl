/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _PCCLX_DEVICE_GIN_EIC_DEVICE_HOST_COMMON_H_
#define _PCCLX_DEVICE_GIN_EIC_DEVICE_HOST_COMMON_H_

#include <stddef.h>
#include <stdint.h>

#define PCCLX_GIN_EIC_VERSION 102

// The stock SOE GPU MTT holds 16384 4 KiB pages. Allow for one extra
// page if the beginning of a memory registration is not page-aligned.
static constexpr size_t pcclxGinEicMrSegmentBytes = (16384u - 1) * 4096u;
// The EIC RDMA command supports at most 32 MiB per WQE.
static constexpr size_t pcclxGinEicMaxTransferBytes = 32u * 1024u * 1024u;

struct pcclxGinEicMrAddress {
  uint64_t base;
  uint32_t key;
  uint32_t localRkey;  // Used only in the local segment table.
};

struct pcclxGinEicMemHandle {
  const pcclxGinEicMrAddress* local;
  const pcclxGinEicMrAddress* remote;  // [peer][segment]
  size_t bytes;
  size_t segments;
  uint16_t target;  // Local memory only. Host = 0, device = owning ordinal + 1.
};

struct pcclxGinEicQp;

// The producer tags only application GETs. The poller owns the two independent
// masks, indexed by SQ ticket and physical CQ pair respectively.
struct pcclxGinEicGetSlot {
  uint64_t end;
  uint32_t rkey;
  uint16_t target;
  uint8_t doneMask;
  uint8_t seenMask;
};
static_assert(sizeof(pcclxGinEicGetSlot) == 16, "EIC completion slot stride");

struct pcclxGinEicReadTarget {
  uint64_t first;
  uint64_t address;
  uint32_t rkey;
  uint16_t target;
};

struct pcclxGinEicReadback {
  pcclxGinEicQp* self;
  pcclxGinEicGetSlot* slots;
  uint64_t hostByte;
  uint32_t hostLkey;
  int lock;
  // Under pollLock, one entry per destination, ordered by first retired GET.
  pcclxGinEicReadTarget* pending;
  uint32_t count;
  uint32_t capacity;
  uint16_t home;
  unsigned long long otherGetEnd;
  uint64_t last;
  // lock protects the outstanding self READ, including across an aborted wait.
  // Contending waiters may acquire-load its first GET ticket independently.
  uint64_t inFlightFirst;
  uint64_t inFlightLast;
  uint64_t ticket;
};

// One slot per issue QP. Only atomicResponse is a NOFETCH_ADD response SGE.
// The v100 host zeroed the last five words.
struct pcclxGinEicQpSink {
  uint64_t atomicResponse;
  unsigned long long requested;
  unsigned long long acknowledged;
  unsigned long long postedGetEnd;
  pcclxGinEicReadback* readback;
  unsigned long long visibleGetEnd;
  uint64_t trackedEnd;  // Under pollLock, high water mark for non-empty masks.
  uint64_t version;
};
static_assert(sizeof(pcclxGinEicQpSink) == 64, "EIC v100 QP sink stride");
static_assert(offsetof(pcclxGinEicQpSink, atomicResponse) == 0, "EIC atomic response offset");

struct pcclxGinEicQp {
  uint32_t qpn;
  uint32_t cqn;
  uint32_t nwqes;
  uint32_t ncqes;
  void* sqWqe;
  void* sqDoorbell;
  void* cqCqe;
  void* cqDoorbell;
  uint64_t* resvHead;
  uint64_t* readyHead;
  uint64_t* prodIdx;
  uint64_t* consIdx;
  uint64_t* cqTail;
  int* postLock;
  int* pollLock;
  uint64_t sinkAddr;
  uint32_t sinkLkey;
  // Older v100 plugins zero-initialize the entire descriptor, including this word.
  uint32_t dscpSelect;
};
static_assert(offsetof(pcclxGinEicQp, dscpSelect) == 116, "EIC v100 QP trailing word");
static_assert(sizeof(pcclxGinEicQp) == 120, "EIC v100 QP stride");

struct pcclxGinEicGPUContext {
  pcclxGinEicQp* mainQps;
  uint64_t* counters;
  uint64_t* signals;
  const pcclxGinEicMrAddress* remoteSignals;
  size_t signalOffset;
};

#endif
