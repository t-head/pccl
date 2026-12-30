/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_TUNER_V4_H_
#define PCCL_TUNER_V4_H_

#include "pccl.h"
#include "pccl_common.h"

#define PCCL_TUNER_PLUGIN_SYMBOL "pcclTunerPlugin_v4"
#define NCCL_ALGO_PROTO_IGNORE (-1.0f)

// Export a pcclTunerPlugin_v4 object with C linkage. Each successful init
// owns one context until destroy, possibly alongside other communicators.
typedef struct {
  const char* name;
  pcclResult_t (*init)(size_t nRanks, size_t nNodes, pcclDebugLogger_t logFunction, void** context);

  // As in NCCL v4, collCostTable points to contiguous float[numAlgo][numProto]
  // storage. Cast to float (*)[NCCL_NUM_PROTOCOLS] after checking numProto.
  // Only edit available entries. The lowest nonnegative cost wins. Leave
  // nChannels at zero for automatic selection. Errors discard all edits.
  // numPipeOps estimates operations per channel before scheduling, rounded up.
  // regBuff indicates local registration of both buffers or eligibility for graph registration.
  pcclResult_t (*getCollInfo)(void* context, ncclFunc_t collType, size_t nBytes, int numPipeOps,
                              float** collCostTable, int numAlgo, int numProto, int regBuff, int* nChannels);
  pcclResult_t (*destroy)(void* context);
} pcclTuner_v4_t;

typedef pcclTuner_v4_t pcclTuner_t;

#endif
