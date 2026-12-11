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

#define PCCLX_GIN_EIC_VERSION 100

// The stock SOE GPU MTT holds 16384 4 KiB pages. Allow for one extra
// page if the beginning of a memory registration is not page-aligned.
static constexpr size_t pcclxGinEicMrSegmentBytes = (16384u - 1) * 4096u;
// The EIC RDMA command supports at most 32 MiB per WQE.
static constexpr size_t pcclxGinEicMaxTransferBytes = 32u * 1024u * 1024u;

struct pcclxGinEicMrAddress {
  uint64_t base;
  uint32_t key;
  uint32_t reserved;
};

struct pcclxGinEicMemHandle {
  const pcclxGinEicMrAddress* local;
  const pcclxGinEicMrAddress* remote;  // [peer][segment]
  size_t bytes;
  size_t segments;
};

// One zero-initialized slot per issue QP. The NOFETCH_ADD response SGE
// covers only atomicResponse. The two software frontiers last as long as the QP.
struct pcclxGinEicQpSink {
  uint64_t atomicResponse;
  unsigned long long requested;
  unsigned long long acknowledged;
  uint64_t reserved[5];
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
