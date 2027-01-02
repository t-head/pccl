/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_INT_ENV_H_
#define PCCL_INT_ENV_H_

#include <stddef.h>
#include "pccl_env.h"

void* pcclEnvPluginSymbol(void* lib, const char* name, size_t size);

bool pcclEnvPluginInitBlocked();
pcclResult_t pcclEnvPluginInit();
void pcclEnvPluginFinalize();
const char* pcclEnvPluginGetEnv(const char* name, const char** source = nullptr);
pcclResult_t pcclInitEnv();

#endif
