/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <pccl_net.h>

#define __hidden __attribute__ ((visibility("hidden")))

__hidden pcclResult_t pluginInit(void** ctx, uint64_t commId, pcclNetCommConfig_t* config, pcclDebugLogger_t logFunction, pcclProfilerCallback_t profFunction) { *ctx = NULL; return pcclSuccess; }
__hidden pcclResult_t pluginDevices(int* ndev) { *ndev = 0; return pcclSuccess; }
__hidden pcclResult_t pluginGetProperties(int dev, pcclNetProperties_t* props) { return pcclInternalError; }
__hidden pcclResult_t pluginListen(void* ctx, int dev, void* handle, void** listenComm) { return pcclInternalError; }
__hidden pcclResult_t pluginConnect(void* ctx, int dev, void* handle, void** sendComm, pcclNetDeviceHandle_v12_t** sendDevComm) { return pcclInternalError; }
__hidden pcclResult_t pluginAccept(void* listenComm, void** recvComm, pcclNetDeviceHandle_v12_t** recvDevComm) { return pcclInternalError; }
__hidden pcclResult_t pluginRegMr(void* comm, void* data, size_t size, int type, void** mhandle) { return pcclInternalError; }
__hidden pcclResult_t pluginDeregMr(void* comm, void* mhandle) { return pcclInternalError; }
__hidden pcclResult_t pluginIsend(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* phandle, void** request) { return pcclInternalError; }
__hidden pcclResult_t pluginIrecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** phandles, void** request) { return pcclInternalError; }
__hidden pcclResult_t pluginIflush(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request) { return pcclInternalError; }
__hidden pcclResult_t pluginTest(void* request, int* done, int* sizes) { return pcclInternalError; }
__hidden pcclResult_t pluginCloseSend(void* sendComm) { return pcclInternalError; }
__hidden pcclResult_t pluginCloseRecv(void* recvComm) { return pcclInternalError; }
__hidden pcclResult_t pluginCloseListen(void* listenComm) { return pcclInternalError; }
__hidden pcclResult_t pluginFinalize(void* ctx) { return pcclSuccess; }

pcclNet_t PCCL_NET_PLUGIN_SYMBOL = {
  .name = "Dummy",
  .init = pluginInit,
  .devices = pluginDevices,
  .getProperties = pluginGetProperties,
  .listen = pluginListen,
  .connect = pluginConnect,
  .accept = pluginAccept,
  .regMr = pluginRegMr,
  .regMrDmaBuf = NULL,
  .deregMr = pluginDeregMr,
  .isend = pluginIsend,
  .irecv = pluginIrecv,
  .iflush = pluginIflush,
  .test = pluginTest,
  .closeSend = pluginCloseSend,
  .closeRecv = pluginCloseRecv,
  .closeListen = pluginCloseListen,
  .getDeviceMr = NULL,
  .irecvConsumed = NULL,
  .makeVDevice = NULL,
  .finalize = pluginFinalize,
  .setNetAttr = NULL
};
