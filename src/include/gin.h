/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_INT_GIN_H_
#define NCCL_INT_GIN_H_

#include "pccl_gin.h"

ncclResult_t ncclGinInit(struct pcclComm* comm);
void* ncclGinOpenNetPlugin();
bool ncclGinIsBuiltinGdaki(int pluginIndex);
ncclResult_t ncclGinSetDefaultBackend(struct pcclComm* comm, uint64_t globalBitMask);
ncclResult_t ncclGinGetProperties(int pluginIndex, ncclGinProperties_t* props);
ncclResult_t ncclGinConnectWithAbort(int pluginIndex, ncclGin_v13_t* gin, void* ctx, void* handles[], int nranks,
                                     int rank, void* listenComm, void** collComm, volatile uint32_t* abortFlag);
ncclResult_t ncclGinCreateContext(int pluginIndex, ncclGin_v13_t* gin, void* collComm, ncclGinConfig_v15_t* config,
                                  void** ginCtx, ncclNetDeviceHandle_v11_t** devHandle);
ncclResult_t ncclGinGetDevCount(int ginPluginIndex, int* nPhysDev, int* nVirtDev);
ncclResult_t ncclGinFinalize(struct pcclComm* comm);

extern ncclGin_v13_t ncclGinIb;
extern ncclGin_v15_t ncclGinIbGdaki;
extern ncclGin_v13_t ncclGinIbProxy;
ncclResult_t ncclGinIbProxyConnect_v15(void* ctx, void* handles[], int nranks, int rank, void* listenComm,
                                       void** collComm, volatile uint32_t* abortFlag);
ncclResult_t ncclGinIbProxyCreateContext_v15(void* collComm, ncclGinConfig_v15_t* config,
                                             void** ginCtx, ncclNetDeviceHandle_v11_t** devHandle);

#endif
