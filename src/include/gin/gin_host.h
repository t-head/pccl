/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _PCCL_GIN_HOST_H_
#define _PCCL_GIN_HOST_H_

#include "allocator.h"
#include "pccl_internal.h"
#include "pccl_net_internal.h"
#include "pccl_gin.h"
#include "pccl_device/gin/gin_device_host_common.h"
#define NCCL_GIN_MAX_ACTIVE_BACKENDS 4

struct pcclGinStateDevComm {
  int backendIndex;
  int* devicePeers;
  void* ginCtx[NCCL_GIN_MAX_CONNECTIONS];
  ncclNetDeviceHandle_t* devHandles[NCCL_GIN_MAX_CONNECTIONS];
  struct pcclGinStateDevComm* next;
};

struct pcclGinBackendState {
  ncclGin_t* ncclGin;
  void* ginInstance;
  ncclGinType_t ginType;
  int ginVersion;
  int pluginIndex;
  bool supportsStrongSignals;
  bool supportsVASignals;
  ncclGinBarrierOptions_t barrierOptions;
  int ginCommCount;
  void* ginComms[NCCL_GIN_MAX_CONNECTIONS];
  ncclNetProperties_v12_t ginProps[NCCL_GIN_MAX_CONNECTIONS];
};

struct pcclGinState {
  int numActiveBackends;
  pcclGinBackendState backends[NCCL_GIN_MAX_ACTIVE_BACKENDS];
  bool connected;
  int proxyNthreads;
  struct pcclGinProgressState* progress;
  ncclResult_t asyncResult;
  struct pcclGinStateDevComm* devComms;
  ncclGinConnectionType_t ginConnectionType;
};

extern int64_t ncclParamGinType();

ncclResult_t setLocalGinType(struct pcclGinBackendState* backend);
// Get the GIN type from comm. ginType is set to the GIN type that can be used
// by the comm to communicate with other nodes.
ncclResult_t getGlobalGinType(struct pcclComm* comm, ncclGinType_t* ginType);
ncclResult_t getGlobalRailedGinType(struct pcclComm* comm, ncclGinType_t* ginType);

ncclResult_t ncclGinConnectOnce(struct pcclComm* comm);
ncclResult_t ncclGinHostFinalize(struct pcclComm* comm);
ncclResult_t ncclGinDevCommSetup(struct pcclComm* comm, struct ncclDevCommRequirements const* reqs, struct ncclDevComm* devComm);
ncclResult_t ncclGinDevCommFree(struct pcclComm* comm, struct ncclDevComm const* devComm);
ncclResult_t ncclGinRegister(struct pcclComm* comm, void* address, size_t size,
                             void* ginHostWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS],
                             ncclGinWindow_t ginDevWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS], int winFlags,
                             bool multiSegment = false, int memType = NCCL_PTR_HGGC);
ncclResult_t ncclGinDeregister(struct pcclComm* comm, void* ginHostWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS]);

ncclResult_t ncclGinQueryLastError(struct pcclGinState* ginState, bool* hasError);

#endif
