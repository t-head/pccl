/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_INT_ENV_H_
#define PCCL_INT_ENV_H_

#include <string>

#include "pccl_env.h"

// The latest environment ABI is the internal call shape. Older providers are
// adapted to this type by env_v1.cc before the main loader uses them.
typedef pcclEnv_v2_t pcclEnv_t;

pcclEnv_t* getPcclEnv_v1(void* library);
pcclEnv_t* getPcclEnv_v2(void* library);
extern pcclEnv_v2_t pcclIntEnv_v2;

pcclResult_t pcclEnvPluginInit(void);
const char* pcclEnvPluginGetEnv(const char* name, const char** source, std::string* storage,
                                pcclResult_t* result = nullptr);

#endif
