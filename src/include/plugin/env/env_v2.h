/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_ENV_V2_H_
#define PCCL_ENV_V2_H_

#include "pccl.h"
#include "pccl_common.h"

typedef struct {
  const char* name;
  // Initialize the environment plugin
  // Input
  //  - pcclMajor: PCCL major version number
  //  - pcclMinor: PCCL minor version number
  //  - pcclPatch: PCCL patch version number
  //  - suffix: PCCL version suffix string
  //  - logFunction: PCCL debug logging function for plugin diagnostics
  pcclResult_t (*init)(uint8_t pcclMajor, uint8_t pcclMinor, uint8_t pcclPatch, const char* suffix,
                       pcclDebugLogger_t logFunction);
  // Finalize the environment plugin
  pcclResult_t (*finalize)(void);
  // Get environment variable value
  // Calls may overlap, even for the same key. Synchronize shared mutable state.
  // Input
  //  - name: environment variable name
  // Output
  //  - returns: a borrowed string, or NULL if the key is absent. Keep the
  //             string valid and immutable until the next query for this key
  //             or finalize, and until all outstanding readers have finished.
  //             A same-key query can overlap a reader of the previous value.
  //             Use immutable storage through finalize if readers may overlap.
  const char* (*getEnv)(const char* name);
} pcclEnv_v2_t;

#endif
