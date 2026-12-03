/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <pccl.h>
#include <pccl_net.h>

#define __hidden __attribute__ ((visibility("hidden")))

__hidden pcclResult_t pluginInit(pcclDebugLogger_t logFunction) { return pcclSuccess; }
__hidden pcclResult_t pluginDevices(int* ndev) { *ndev = 0; return pcclSuccess; }
__hidden pcclResult_t pluginGetProperties(int dev, pcclNetProperties_v6_t* props) { return pcclInternalError; }
__hidden pcclResult_t pluginListen(int dev, void* handle, void** listenComm) { return pcclInternalError; }
__hidden pcclResult_t pluginConnect(int dev, void* handle, void** sendComm) { return pcclInternalError; }
__hidden pcclResult_t pluginAccept(void* listenComm, void** recvComm) { return pcclInternalError; }
__hidden pcclResult_t pluginRegMr(void* comm, void* data, int size, int type, void** mhandle) { return pcclInternalError; }
__hidden pcclResult_t pluginRegMrDmaBuf(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle) { return pcclInternalError; }
__hidden pcclResult_t pluginDeregMr(void* comm, void* mhandle) { return pcclInternalError; }
__hidden pcclResult_t pluginIsend(void* sendComm, void* data, int size, int tag, void* mhandle, void** request) { return pcclInternalError; }
__hidden pcclResult_t pluginIrecv(void* recvComm, int n, void** data, int* sizes, int* tags, void** mhandles, void** request) { return pcclInternalError; }
__hidden pcclResult_t pluginIflush(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request) { return pcclInternalError; }
__hidden pcclResult_t pluginTest(void* request, int* done, int* sizes) { return pcclInternalError; }
__hidden pcclResult_t pluginCloseSend(void* sendComm) { return pcclInternalError; }
__hidden pcclResult_t pluginCloseRecv(void* recvComm) { return pcclInternalError; }
__hidden pcclResult_t pluginCloseListen(void* listenComm) { return pcclInternalError; }

pcclNet_v6_t PCCL_PLUGIN_SYMBOL = {
  "Dummy",
  pluginInit,
  pluginDevices,
  pluginGetProperties,
  pluginListen,
  pluginConnect,
  pluginAccept,
  pluginRegMr,
  pluginRegMrDmaBuf,
  pluginDeregMr,
  pluginIsend,
  pluginIrecv,
  pluginIflush,
  pluginTest,
  pluginCloseSend,
  pluginCloseRecv,
  pluginCloseListen
};
