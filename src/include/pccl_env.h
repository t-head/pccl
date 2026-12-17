/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_ENV_H_
#define PCCL_ENV_H_

#include "pccl.h"
#include "pccl_plugin_log.h"

#ifdef __cplusplus
extern "C" {
#endif

// Callbacks must not throw or call back into PCCL, apart from the supplied logger.
// Keep state used by callbacks alive until finalize finishes, including during
// process exit. C++ objects with automatic static destruction may be destroyed
// before finalize. Own their lifetime explicitly and release them in finalize.
// A successful init promises that the plugin name stays valid until finalize starts.
// Initialization is synchronous. On failure, init must release its own resources.
typedef struct {
  const char* name;
  pcclResult_t (*init)(uint8_t major, uint8_t minor, uint8_t patch, const char* suffix);
  pcclResult_t (*finalize)(void);
  // Return NULL for an absent key. Keep returned strings valid through finalization.
  const char* (*getEnv)(const char* name);
} pcclEnv_v1_t;

typedef struct {
  const char* name;
  pcclResult_t (*init)(uint8_t major, uint8_t minor, uint8_t patch, const char* suffix, pcclDebugLogger_t logger);
  pcclResult_t (*finalize)(void);
  // Return NULL for an absent key. Keep returned strings valid through finalization.
  const char* (*getEnv)(const char* name);
} pcclEnv_v2_t;

extern const pcclEnv_v1_t pcclEnvPlugin_v1;
extern const pcclEnv_v2_t pcclEnvPlugin_v2;

#ifdef __cplusplus
}
#endif

#endif
