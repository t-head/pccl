/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

#ifndef PCCL_DEVICE_FLOW__TYPES_H_
#define PCCL_DEVICE_FLOW__TYPES_H_

#include "core__types.h"

#if __cplusplus
// Each connection FIFO has pcclFlowFifoSlots fixed slots. Steps count those slots across FIFO wraps;
// nSlices groups them into slices of sliceSteps = pcclFlowFifoSlots/nSlices slots for processing and publication.
constexpr int pcclFlowFifoSlots = 8;

// Persistent state shared by the protocols and send/receive directions of one Flow connection index. step tracks
// shared transport credits and signals. LL uses a separate 32-bit slice sequence for FIFO selection and flags so
// Simple operations cannot skip an LL cleanup epoch. signalValue tracks the last readiness or credit value published,
// allowing additive GIN signals and batched receive credits to resume across operations.
// The Flow API is experimental. API signatures are not stable and may change.
struct alignas(64) pcclFlowConnState {
  uint64_t signal[2];
  uint64_t step[2];
  uint64_t signalValue[2];
  uint32_t ginContextId_plus_1[2];
  uint32_t llStep[2];
};
static_assert(sizeof(pcclFlowConnState) == 64, "pcclFlowConnState must occupy one cache line");
#endif

#if PCCL_CHECK_HGGCCC

constexpr int pcclFlowTypeRecv = 0;
constexpr int pcclFlowTypeSend = 1;
constexpr int pcclFlowTypeNone = -1;

enum pcclFlowProtocol {
  pcclFlowProtocolSimple,
  pcclFlowProtocolLL,
  pcclFlowProtocolCount
};

#endif

#endif // PCCL_DEVICE_FLOW__TYPES_H_
