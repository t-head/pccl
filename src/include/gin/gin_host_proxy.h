/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef GIN_HOST_PROXY_H_
#define GIN_HOST_PROXY_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <linux/types.h>
#include "pccl_internal.h"
#include "gin/gin_host.h"
#include "plugin/pccl_gin.h"

bool ncclGinIbProxyUsesSignalOffsets(ncclGin_v13_t* backend, void* collComm);
ncclResult_t ncclGinProxyConnect_v15(void* ctx, void* handles[], int nranks, int rank, void* listenComm,
                                     void** collComm, volatile uint32_t* abortFlag);
ncclResult_t ncclGinProxyCreateContext_v15(void* collComm, ncclGinConfig_v15_t* config, void** ginCtx,
                                           ncclNetDeviceHandle_v11_t** devHandle);
ncclResult_t ncclGinProxyInit(ncclGin_t** proxyGin, void** ginInstance);

#endif
