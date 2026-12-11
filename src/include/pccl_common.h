/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2023-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_COMMON_H_
#define PCCL_COMMON_H_

#include <cstdint>
#include "pccl_plugin_log.h"

// NCCL core profiler callback for network defined events instrumentation
enum {
  ncclProfilerNetEventStart = 0,
  ncclProfilerNetEventStop,
  ncclProfilerNetEventUpdate,
  ncclProfilerNetEventUpdateAndStop,
};

#define NCCL_NUM_FUNCTIONS 5 // Send/Recv not included for now
#define NCCL_NUM_FUNCTIONS_WITH_P2P (NCCL_NUM_FUNCTIONS+1) // Send/Recv included
typedef enum {
  ncclFuncBroadcast = 0,
  ncclFuncReduce = 1,
  ncclFuncAllGather = 2,
  ncclFuncReduceScatter = 3,
  ncclFuncAllReduce = 4,
  ncclFuncSendRecv = 5,
  ncclFuncSend = 6,
  ncclFuncRecv = 7,
  ncclFuncAlltoAll = 8,
  ncclFuncScatter = 9,
  ncclFuncGather = 10,
  // One-sided (RMA) ops, kept at the tail so pre-existing indices stay stable.
  ncclFuncPutSignal = 11,
  ncclFuncSignal = 12,
  ncclFuncWaitSignal = 13,
  ncclNumFuncs = 14
} ncclFunc_t;

#define NCCL_NUM_ALGORITHMS 5 // Tree/Ring/reserved (CollNet removed)/FC/PAT; keep stable algorithm IDs
#define NCCL_ALGO_UNDEF -1
#define NCCL_ALGO_TREE 0
#define NCCL_ALGO_RING 1
#define NCCL_ALGO_COLLNET 2 // Reserved compatibility slot; no executable kernels
#define NCCL_ALGO_FC 3
#define NCCL_ALGO_PAT 4

#define NCCL_NUM_PROTOCOLS 7 // Simple/LL/LL128/Signal/SimpleBulk/SignalBulk/SimpleBulkAR
#define NCCL_PROTO_UNDEF -1
#define NCCL_PROTO_LL 0
#define NCCL_PROTO_LL128 1
#define NCCL_PROTO_SIMPLE 2
#define NCCL_PROTO_SIGNAL 3
#define NCCL_PROTO_SIMPLE_BULK 4
#define NCCL_PROTO_SIGNAL_BULK 5
#define NCCL_PROTO_SIMPLE_BULK_AR 6
typedef enum { ncclTuningDisable, ncclTuningEnable, ncclTuningCustomEnable} ncclTuningStatus_t;

#define PROTO_IS_SIMPLE_CLASS(p) \
  (p == NCCL_PROTO_SIMPLE || p == NCCL_PROTO_SIMPLE_BULK || p == NCCL_PROTO_SIGNAL || p == NCCL_PROTO_SIGNAL_BULK || p == NCCL_PROTO_SIMPLE_BULK_AR)

#define PROTO_DEPEND_ON_ICN(p) \
  (p == NCCL_PROTO_SIMPLE_BULK || p == NCCL_PROTO_SIGNAL || p == NCCL_PROTO_SIGNAL_BULK || p == NCCL_PROTO_SIMPLE_BULK_AR)

#endif
