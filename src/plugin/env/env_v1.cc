/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "debug.h"
#include "env.h"

static pcclEnv_v1_t* pcclEnv_v1;
static pcclEnv_t pcclEnv;

static pcclResult_t pcclEnvInit(uint8_t major, uint8_t minor, uint8_t patch, const char* suffix,
                                pcclDebugLogger_t logger) {
  (void)logger;
  return pcclEnv_v1->init(major, minor, patch, suffix);
}

pcclEnv_t* getPcclEnv_v1(void* library) {
  pcclEnv_v1 = static_cast<pcclEnv_v1_t*>(
      pcclEnvPluginSymbol(library, "pcclEnvPlugin_v1", sizeof(pcclEnv_v1_t)));
  if (!pcclEnv_v1 || pcclEnv_v1->name == nullptr ||
      pcclEnv_v1->init == nullptr || pcclEnv_v1->finalize == nullptr || pcclEnv_v1->getEnv == nullptr) {
    return nullptr;
  }
  pcclEnv.name = pcclEnv_v1->name;
  pcclEnv.init = pcclEnvInit;
  pcclEnv.finalize = pcclEnv_v1->finalize;
  pcclEnv.getEnv = pcclEnv_v1->getEnv;
  INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Using %s (v1)", pcclEnv_v1->name);
  return &pcclEnv;
}
