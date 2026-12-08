/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "debug.h"
#include "env.h"

pcclEnv_t* getPcclEnv_v2(void* library) {
  auto* plugin = static_cast<pcclEnv_v2_t*>(
      pcclEnvPluginSymbol(library, "pcclEnvPlugin_v2", sizeof(pcclEnv_v2_t)));
  if (!plugin || plugin->name == nullptr || plugin->init == nullptr ||
      plugin->finalize == nullptr || plugin->getEnv == nullptr) {
    return nullptr;
  }
  INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Using %s (v2)", plugin->name);
  return plugin;
}
