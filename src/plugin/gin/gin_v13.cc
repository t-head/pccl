/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "pccl_gin.h"
#include "comm.h"
#include "proxy.h"
#include <dlfcn.h>

ncclGin_v13_t* getNcclGin_v13(void* lib) {
  auto* ncclGin_v13 = static_cast<ncclGin_v13_t*>(dlsym(lib, "pcclGinPlugin_v13"));
  if (ncclGin_v13) {
    INFO(NCCL_INIT|NCCL_NET, "GIN/Plugin: Loaded GIN plugin %s (v13)", ncclGin_v13->name);
    return ncclGin_v13;
  }
  return nullptr;
}


