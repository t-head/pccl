/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2024-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "net.h"
#include "comm.h"
#include "transport.h"
#include "param.h"
#include "u2mm.h"
#include "profiler.h"
#include "proxy.h"
// #include "checks.h"

#include <string.h>
#include <strings.h>
// #include <errno.h>
#include <dlfcn.h>
//#include <sys/types.h>
//#include <sys/stat.h>
//#include <unistd.h>

typedef ncclNet_t* getNcclNet_t(void* netPluginLib);

static ncclNet_t ncclNet_v6_as_v12;
static ncclNet_v6_t* ncclNet_v6;
static int ncclNet_v6_refCount;

static ncclResult_t ncclNet_v6_as_v12_getProperties(int dev, ncclNetProperties_t* props) {
  ncclNetProperties_v6_t p6;
  ncclResult_t ans = ncclNet_v6->getProperties(dev, &p6);
  if (ans != ncclSuccess) return ans;
  props->name = p6.name;
  props->pciPath = p6.pciPath;
  props->guid = p6.guid;
  props->ptrSupport = p6.ptrSupport;
  props->regIsGlobal = 0;
  props->forceFlush = 0;
  props->speed = p6.speed;
  props->port = p6.port;
  props->maxComms = p6.maxComms;
  props->maxRecvs = p6.maxRecvs;
  props->latency = p6.latency;
  props->netDeviceType = NCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  props->maxP2pBytes = MAX_NET_SIZE;
  props->maxCollBytes = MAX_COLLNET_SIZE;
  props->maxMultiRequestSize = 1;
  props->railId = NCCL_NET_ID_UNDEF;
  props->planeId = NCCL_NET_ID_UNDEF;
  return ncclSuccess;
}

static ncclResult_t ncclNet_v6_as_v12_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1ULL << 31) return ncclInternalError;
  return ncclNet_v6->regMr(comm, data, (int)size, type, mhandle);
}

static ncclResult_t ncclNet_v6_as_v12_listen(void* ctx __attribute__((unused)), int d, void* handle, void** listenComm) {
  return ncclNet_v6->listen(d, handle, listenComm);
}

static ncclResult_t ncclNet_v6_as_v12_connect(void* ctx __attribute__((unused)), int dev, void* handle, void** sendComm,
                                    ncclNetDeviceHandle_t** /*sendDevComm*/) {
  return ncclNet_v6->connect(dev, handle, sendComm);
}

static ncclResult_t ncclNet_v6_as_v12_accept(void* listenComm, void** recvComm, ncclNetDeviceHandle_t** /*recvDevComm*/) {
  return ncclNet_v6->accept(listenComm, recvComm);
}

static ncclResult_t ncclNet_v6_as_v12_isend(void* sendComm, void* data, size_t size, int tag, void* mhandle,
                                  void* pHandle __attribute__((unused)), void** request) {
  int sizeInt;
  if (size > MAX_NET_SIZE) return ncclInternalError;
  sizeInt = (int)size;
  ncclResult_t ans = ncclNet_v6->isend(sendComm, data, sizeInt, tag, mhandle, request);
  return ans;
}

static ncclResult_t ncclNet_v6_as_v12_irecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
                                  void** pHandles __attribute__((unused)), void** request) {
  int sizesInt[NCCL_PROXY_MAX_SUBS];
  // reset to nullptr if optional receive completion is set
  if (*request == (void*)NCCL_NET_OPTIONAL_RECV_COMPLETION) *request = nullptr;
  for (int i = 0; i < n; i++) {
    if (sizes[i] > MAX_NET_SIZE) return ncclInternalError;
    sizesInt[i] = (int)sizes[i];
  }
  ncclResult_t ans = ncclNet_v6->irecv(recvComm, n, data, sizesInt, tags, mhandles, request);
  return ans;
}

static ncclResult_t ncclNet_v6_as_v12_finalize(void* ctx __attribute__((unused))) {
  ncclNet_v6_refCount--;
  return ncclSuccess;
}

static ncclResult_t ncclNet_v6_as_v12_init(void** ctx __attribute__((unused)), uint64_t commId __attribute__((unused)),
                                 ncclNetCommConfig_t* config __attribute__((unused)), ncclDebugLogger_t logfn,
                                 ncclProfilerCallback_t proffn __attribute__((unused))) {
  // Legacy plugins initialize once while any communicator uses them.
  if (ncclNet_v6_refCount) goto exit;
  NCCLCHECK(ncclNet_v6->init(logfn));
  ncclNet_v6_as_v12.devices = ncclNet_v6->devices;
  ncclNet_v6_as_v12.getProperties = ncclNet_v6_as_v12_getProperties;
  ncclNet_v6_as_v12.listen = ncclNet_v6_as_v12_listen;
  ncclNet_v6_as_v12.connect = ncclNet_v6_as_v12_connect;
  ncclNet_v6_as_v12.accept = ncclNet_v6_as_v12_accept;
  ncclNet_v6_as_v12.regMr = ncclNet_v6_as_v12_regMr;
  ncclNet_v6_as_v12.regMrDmaBuf = ncclNet_v6->regMrDmaBuf;
  ncclNet_v6_as_v12.deregMr = ncclNet_v6->deregMr;
  ncclNet_v6_as_v12.isend = ncclNet_v6_as_v12_isend;
  ncclNet_v6_as_v12.irecv = ncclNet_v6_as_v12_irecv;
  ncclNet_v6_as_v12.iflush = ncclNet_v6->iflush;
  ncclNet_v6_as_v12.test = ncclNet_v6->test;
  ncclNet_v6_as_v12.closeSend = ncclNet_v6->closeSend;
  ncclNet_v6_as_v12.closeRecv = ncclNet_v6->closeRecv;
  ncclNet_v6_as_v12.closeListen = ncclNet_v6->closeListen;
  ncclNet_v6_as_v12.getDeviceMr = NULL;
  ncclNet_v6_as_v12.irecvConsumed = NULL;
  ncclNet_v6_as_v12.makeVDevice = NULL;
  ncclNet_v6_as_v12.finalize = ncclNet_v6_as_v12_finalize;
  ncclNet_v6_as_v12.setNetAttr = nullptr;
exit:
  ncclNet_v6_refCount++;
  return ncclSuccess;
}

ncclNet_t* getNcclNet_v6(void* lib) {
  ncclNet_v6 = (ncclNet_v6_t*)dlsym(lib, "pcclNetPlugin_v6");
  if (ncclNet_v6) {
    ncclNet_v6_as_v12.name = ncclNet_v6->name;
    ncclNet_v6_as_v12.init = ncclNet_v6_as_v12_init;
    INFO(NCCL_INIT | NCCL_NET, "NET/Plugin: Loaded net plugin %s (v6)", ncclNet_v6->name);
    return &ncclNet_v6_as_v12;
  }
  return nullptr;
}

static ncclNet_t ncclNet_v7_as_v12;
static ncclNet_v7_t* ncclNet_v7;
static int ncclNet_v7_refCount;

static ncclResult_t ncclNet_v7_as_v12_getProperties(int dev, ncclNetProperties_t* props) {
  ncclNetProperties_v7_t p7;
  ncclResult_t ans = ncclNet_v7->getProperties(dev, &p7);
  if (ans != ncclSuccess) return ans;
  props->name = p7.name;
  props->pciPath = p7.pciPath;
  props->guid = p7.guid;
  props->ptrSupport = p7.ptrSupport;
  props->regIsGlobal = 0;
  props->forceFlush = 0;
  props->speed = p7.speed;
  props->port = p7.port;
  props->maxComms = p7.maxComms;
  props->maxRecvs = p7.maxRecvs;
  props->latency = p7.latency;
  props->netDeviceType = p7.netDeviceType;
  props->netDeviceVersion = p7.netDeviceVersion;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  props->maxP2pBytes = MAX_NET_SIZE;
  props->maxCollBytes = MAX_COLLNET_SIZE;
  props->maxMultiRequestSize = 1;
  props->railId = NCCL_NET_ID_UNDEF;
  props->planeId = NCCL_NET_ID_UNDEF;
  return ncclSuccess;
}

static ncclResult_t ncclNet_v7_as_v12_listen(void* ctx __attribute__((unused)), int dev, void* handle, void** listenComm) {
  return ncclNet_v7->listen(dev, handle, listenComm);
}

static ncclResult_t ncclNet_v7_as_v12_connect(void* ctx __attribute__((unused)), int dev, void* handle, void** sendComm,
                                    ncclNetDeviceHandle_t** sendDevComm) {
  return ncclNet_v7->connect(dev, handle, sendComm, sendDevComm);
}

static ncclResult_t ncclNet_v7_as_v12_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1ULL << 31) return ncclInternalError;
  return ncclNet_v7->regMr(comm, data, (int)size, type, mhandle);
}

static ncclResult_t ncclNet_v7_as_v12_isend(void* sendComm, void* data, size_t size, int tag, void* mhandle,
                                  void* pHandle __attribute__((unused)), void** request) {
  int sizeInt;
  if (size > MAX_NET_SIZE) return ncclInternalError;
  sizeInt = (int)size;
  ncclResult_t ans = ncclNet_v7->isend(sendComm, data, sizeInt, tag, mhandle, request);
  return ans;
}

static ncclResult_t ncclNet_v7_as_v12_irecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
                                  void** pHandles __attribute__((unused)), void** request) {
  int sizesInt[NCCL_PROXY_MAX_SUBS];
  // reset to nullptr if optional receive completion is set
  if (*request == (void*)NCCL_NET_OPTIONAL_RECV_COMPLETION) *request = nullptr;
  for (int i = 0; i < n; i++) {
    if (sizes[i] > MAX_NET_SIZE) return ncclInternalError;
    sizesInt[i] = (int)sizes[i];
  }
  ncclResult_t ans = ncclNet_v7->irecv(recvComm, n, data, sizesInt, tags, mhandles, request);
  return ans;
}

static ncclResult_t ncclNet_v7_as_v12_finalize(void* ctx __attribute__((unused))) {
  ncclNet_v7_refCount--;
  return ncclSuccess;
}

static ncclResult_t ncclNet_v7_as_v12_init(void** ctx __attribute__((unused)), uint64_t commId __attribute__((unused)),
                                 ncclNetCommConfig_t* config __attribute__((unused)), ncclDebugLogger_t logfn,
                                 ncclProfilerCallback_t proffn __attribute__((unused))) {
  // Legacy plugins initialize once while any communicator uses them.
  if (ncclNet_v7_refCount) goto exit;
  NCCLCHECK(ncclNet_v7->init(logfn));
  ncclNet_v7_as_v12.devices = ncclNet_v7->devices;
  ncclNet_v7_as_v12.getProperties = ncclNet_v7_as_v12_getProperties;
  ncclNet_v7_as_v12.listen = ncclNet_v7_as_v12_listen;
  ncclNet_v7_as_v12.connect = ncclNet_v7_as_v12_connect;
  ncclNet_v7_as_v12.accept = ncclNet_v7->accept;
  ncclNet_v7_as_v12.regMr = ncclNet_v7_as_v12_regMr;
  ncclNet_v7_as_v12.regMrDmaBuf = ncclNet_v7->regMrDmaBuf;
  ncclNet_v7_as_v12.deregMr = ncclNet_v7->deregMr;
  ncclNet_v7_as_v12.isend = ncclNet_v7_as_v12_isend;
  ncclNet_v7_as_v12.irecv = ncclNet_v7_as_v12_irecv;
  ncclNet_v7_as_v12.iflush = ncclNet_v7->iflush;
  ncclNet_v7_as_v12.test = ncclNet_v7->test;
  ncclNet_v7_as_v12.closeSend = ncclNet_v7->closeSend;
  ncclNet_v7_as_v12.closeRecv = ncclNet_v7->closeRecv;
  ncclNet_v7_as_v12.closeListen = ncclNet_v7->closeListen;
  ncclNet_v7_as_v12.getDeviceMr = ncclNet_v7->getDeviceMr;
  ncclNet_v7_as_v12.irecvConsumed = ncclNet_v7->irecvConsumed;
  ncclNet_v7_as_v12.makeVDevice = NULL;
  ncclNet_v7_as_v12.finalize = ncclNet_v7_as_v12_finalize;
  ncclNet_v7_as_v12.setNetAttr = nullptr;
exit:
  ncclNet_v7_refCount++;
  return ncclSuccess;
}

ncclNet_t* getNcclNet_v7(void* lib) {
  ncclNet_v7 = (ncclNet_v7_t*)dlsym(lib, "pcclNetPlugin_v7");
  if (ncclNet_v7) {
    ncclNet_v7_as_v12.name = ncclNet_v7->name;
    ncclNet_v7_as_v12.init = ncclNet_v7_as_v12_init;
    INFO(NCCL_INIT | NCCL_NET, "NET/Plugin: Loaded net plugin %s (v7)", ncclNet_v7->name);
    return &ncclNet_v7_as_v12;
  }
  return nullptr;
}

static ncclNet_t ncclNet_v8_as_v12;
static ncclNet_v8_t* ncclNet_v8;
static int ncclNet_v8_refCount;

static ncclResult_t ncclNet_v8_as_v12_getProperties(int dev, ncclNetProperties_t* props) {
  ncclNetProperties_v8_t p8;
  ncclResult_t ans = ncclNet_v8->getProperties(dev, &p8);
  if (ans != ncclSuccess) return ans;
  props->name = p8.name;
  props->pciPath = p8.pciPath;
  props->guid = p8.guid;
  props->ptrSupport = p8.ptrSupport;
  props->regIsGlobal = p8.regIsGlobal;
  props->forceFlush = 0;
  props->speed = p8.speed;
  props->port = p8.port;
  props->maxComms = p8.maxComms;
  props->maxRecvs = p8.maxRecvs;
  props->latency = p8.latency;
  props->netDeviceType = p8.netDeviceType;
  props->netDeviceVersion = p8.netDeviceVersion;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  props->maxP2pBytes = MAX_NET_SIZE;
  props->maxCollBytes = MAX_COLLNET_SIZE;
  props->maxMultiRequestSize = 1;
  props->railId = NCCL_NET_ID_UNDEF;
  props->planeId = NCCL_NET_ID_UNDEF;
  return ncclSuccess;
}

static ncclResult_t ncclNet_v8_as_v12_listen(void* ctx __attribute__((unused)), int dev, void* handle, void** listenComm) {
  return ncclNet_v8->listen(dev, handle, listenComm);
}

static ncclResult_t ncclNet_v8_as_v12_connect(void* ctx __attribute__((unused)), int dev, void* handle, void** sendComm,
                                    ncclNetDeviceHandle_t** sendDevComm) {
  return ncclNet_v8->connect(dev, handle, sendComm, sendDevComm);
}

static ncclResult_t ncclNet_v8_as_v12_isend(void* sendComm, void* data, size_t size, int tag, void* mhandle,
                                  void* pHandle __attribute__((unused)), void** request) {
  int sizeInt;
  if (size > MAX_NET_SIZE) return ncclInternalError;
  sizeInt = (int)size;
  ncclResult_t ans = ncclNet_v8->isend(sendComm, data, sizeInt, tag, mhandle, request);
  return ans;
}

static ncclResult_t ncclNet_v8_as_v12_irecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
                                  void** pHandles __attribute__((unused)), void** request) {
  int sizesInt[NCCL_PROXY_MAX_SUBS];
  // reset to nullptr if optional receive completion is set
  if (*request == (void*)NCCL_NET_OPTIONAL_RECV_COMPLETION) *request = nullptr;
  for (int i = 0; i < n; i++) {
    if (sizes[i] > MAX_NET_SIZE) return ncclInternalError;
    sizesInt[i] = (int)sizes[i];
  }
  ncclResult_t ans = ncclNet_v8->irecv(recvComm, n, data, sizesInt, tags, mhandles, request);
  return ans;
}

static ncclResult_t ncclNet_v8_as_v12_finalize(void* ctx __attribute__((unused))) {
  ncclNet_v8_refCount--;
  return ncclSuccess;
}

static ncclResult_t ncclNet_v8_as_v12_init(void** ctx __attribute__((unused)), uint64_t commId __attribute__((unused)),
                                 ncclNetCommConfig_t* config __attribute__((unused)), ncclDebugLogger_t logfn,
                                 ncclProfilerCallback_t /*proffn*/) {
  // Legacy plugins initialize once while any communicator uses them.
  if (ncclNet_v8_refCount) goto exit;
  NCCLCHECK(ncclNet_v8->init(logfn));
  ncclNet_v8_as_v12.devices = ncclNet_v8->devices;
  ncclNet_v8_as_v12.getProperties = ncclNet_v8_as_v12_getProperties;
  ncclNet_v8_as_v12.listen = ncclNet_v8_as_v12_listen;
  ncclNet_v8_as_v12.connect = ncclNet_v8_as_v12_connect;
  ncclNet_v8_as_v12.accept = ncclNet_v8->accept;
  ncclNet_v8_as_v12.regMr = ncclNet_v8->regMr;
  ncclNet_v8_as_v12.regMrDmaBuf = ncclNet_v8->regMrDmaBuf;
  ncclNet_v8_as_v12.deregMr = ncclNet_v8->deregMr;
  ncclNet_v8_as_v12.isend = ncclNet_v8_as_v12_isend;
  ncclNet_v8_as_v12.irecv = ncclNet_v8_as_v12_irecv;
  ncclNet_v8_as_v12.iflush = ncclNet_v8->iflush;
  ncclNet_v8_as_v12.test = ncclNet_v8->test;
  ncclNet_v8_as_v12.closeSend = ncclNet_v8->closeSend;
  ncclNet_v8_as_v12.closeRecv = ncclNet_v8->closeRecv;
  ncclNet_v8_as_v12.closeListen = ncclNet_v8->closeListen;
  ncclNet_v8_as_v12.getDeviceMr = ncclNet_v8->getDeviceMr;
  ncclNet_v8_as_v12.irecvConsumed = ncclNet_v8->irecvConsumed;
  ncclNet_v8_as_v12.makeVDevice = NULL;
  ncclNet_v8_as_v12.finalize = ncclNet_v8_as_v12_finalize;
  ncclNet_v8_as_v12.setNetAttr = nullptr;
exit:
  ncclNet_v8_refCount++;
  return ncclSuccess;
}

ncclNet_t* getNcclNet_v8(void* lib) {
  ncclNet_v8 = (ncclNet_v8_t*)dlsym(lib, "pcclNetPlugin_v8");
  if (ncclNet_v8) {
    ncclNet_v8_as_v12.name = ncclNet_v8->name;
    ncclNet_v8_as_v12.init = ncclNet_v8_as_v12_init;
    INFO(NCCL_INIT | NCCL_NET, "NET/Plugin: Loaded net plugin %s (v8)", ncclNet_v8->name);
    return &ncclNet_v8_as_v12;
  }
  return nullptr;
}

static ncclNet_t ncclNet_v9_as_v12;
static ncclNet_v9_t* ncclNet_v9;
static int ncclNet_v9_refCount;

static ncclResult_t ncclNet_v9_as_v12_getProperties(int dev, ncclNetProperties_t* props) {
  ncclNetProperties_v9_t props_v9;
  NCCLCHECK(ncclNet_v9->getProperties(dev, &props_v9));
  props->name = props_v9.name;
  props->pciPath = props_v9.pciPath;
  props->guid = props_v9.guid;
  props->ptrSupport = props_v9.ptrSupport;
  props->regIsGlobal = props_v9.regIsGlobal;
  props->forceFlush = props_v9.forceFlush;
  props->speed = props_v9.speed;
  props->port = props_v9.port;
  props->latency = props_v9.latency;
  props->maxComms = props_v9.maxComms;
  props->maxRecvs = props_v9.maxRecvs;
  props->netDeviceType = props_v9.netDeviceType;
  props->netDeviceVersion = props_v9.netDeviceVersion;
  props->vProps.ndevs = props_v9.vProps.ndevs;
  for (int i = 0; i < props->vProps.ndevs; i++) {
    props->vProps.devs[i] = props_v9.vProps.devs[i];
  }
  props->maxP2pBytes = props_v9.maxP2pBytes;
  props->maxCollBytes = props_v9.maxCollBytes;
  props->maxMultiRequestSize = 1;
  props->railId = NCCL_NET_ID_UNDEF;
  props->planeId = NCCL_NET_ID_UNDEF;
  return ncclSuccess;
}

static ncclResult_t ncclNet_v9_as_v12_isend(void* sendComm, void* data, size_t size, int tag, void* mhandle,
                                  void* pHandle __attribute__((unused)), void** request) {
  return ncclNet_v9->isend(sendComm, data, size, tag, mhandle, request);
}

static ncclResult_t ncclNet_v9_as_v12_irecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
                                  void** pHandles __attribute__((unused)), void** request) {
  return ncclNet_v9->irecv(recvComm, n, data, sizes, tags, mhandles, request);
}

static ncclResult_t ncclNet_v9_as_v12_listen(void* ctx __attribute__((unused)), int dev, void* handle, void** listenComm) {
  return ncclNet_v9->listen(dev, handle, listenComm);
}

static ncclResult_t ncclNet_v9_as_v12_connect(void* ctx __attribute__((unused)), int dev, void* handle, void** sendComm,
                                    ncclNetDeviceHandle_t** sendDevComm) {
  return ncclNet_v9->connect(dev, handle, sendComm, sendDevComm);
}

static ncclResult_t ncclNet_v9_as_v12_makeVDevice(int* d, ncclNetVDeviceProps_t* props) {
  return ncclNet_v9->makeVDevice(d, (ncclNetVDeviceProps_v9_t*)props);
}

static ncclResult_t ncclNet_v9_as_v12_finalize(void* ctx __attribute__((unused))) {
  ncclNet_v9_refCount--;
  return ncclSuccess;
}

static ncclResult_t ncclNet_v9_as_v12_init(void** ctx __attribute__((unused)), uint64_t commId __attribute__((unused)),
                                 ncclNetCommConfig_t* config __attribute__((unused)), ncclDebugLogger_t logfn, ncclProfilerCallback_t /*proffn*/) {
  // Legacy plugins initialize once while any communicator uses them.
  if (ncclNet_v9_refCount) goto exit;
  NCCLCHECK(ncclNet_v9->init(logfn));
  ncclNet_v9_as_v12.devices = ncclNet_v9->devices;
  ncclNet_v9_as_v12.getProperties = ncclNet_v9_as_v12_getProperties;
  ncclNet_v9_as_v12.listen = ncclNet_v9_as_v12_listen;
  ncclNet_v9_as_v12.connect = ncclNet_v9_as_v12_connect;
  ncclNet_v9_as_v12.accept = ncclNet_v9->accept;
  ncclNet_v9_as_v12.regMr = ncclNet_v9->regMr;
  ncclNet_v9_as_v12.regMrDmaBuf = ncclNet_v9->regMrDmaBuf;
  ncclNet_v9_as_v12.deregMr = ncclNet_v9->deregMr;
  ncclNet_v9_as_v12.isend = ncclNet_v9_as_v12_isend;
  ncclNet_v9_as_v12.irecv = ncclNet_v9_as_v12_irecv;
  ncclNet_v9_as_v12.iflush = ncclNet_v9->iflush;
  ncclNet_v9_as_v12.test = ncclNet_v9->test;
  ncclNet_v9_as_v12.closeSend = ncclNet_v9->closeSend;
  ncclNet_v9_as_v12.closeRecv = ncclNet_v9->closeRecv;
  ncclNet_v9_as_v12.closeListen = ncclNet_v9->closeListen;
  ncclNet_v9_as_v12.getDeviceMr = ncclNet_v9->getDeviceMr;
  ncclNet_v9_as_v12.irecvConsumed = ncclNet_v9->irecvConsumed;
  ncclNet_v9_as_v12.makeVDevice = (ncclNet_v9->makeVDevice) ? ncclNet_v9_as_v12_makeVDevice : nullptr;
  ncclNet_v9_as_v12.finalize = ncclNet_v9_as_v12_finalize;
  ncclNet_v9_as_v12.setNetAttr = nullptr;
exit:
  ncclNet_v9_refCount++;
  return ncclSuccess;
}

ncclNet_t* getNcclNet_v9(void* lib) {
  ncclNet_v9 = (ncclNet_v9_t*)dlsym(lib, "pcclNetPlugin_v9");
  if (ncclNet_v9) {
    ncclNet_v9_as_v12.name = ncclNet_v9->name;
    ncclNet_v9_as_v12.init = ncclNet_v9_as_v12_init;
    INFO(NCCL_INIT | NCCL_NET, "NET/Plugin: Loaded net plugin %s (v9)", ncclNet_v9->name);
    return &ncclNet_v9_as_v12;
  }
  return nullptr;
}

static ncclNet_t ncclNet_v10_as_v12;
static ncclNet_v10_t* ncclNet_v10;
static int ncclNet_v10_refCount;

static ncclResult_t ncclNet_v10_as_v12_getProperties(int dev, ncclNetProperties_t* props) {
  ncclNetProperties_v10_t props_v10;
  NCCLCHECK(ncclNet_v10->getProperties(dev, &props_v10));
  props->name = props_v10.name;
  props->pciPath = props_v10.pciPath;
  props->guid = props_v10.guid;
  props->ptrSupport = props_v10.ptrSupport;
  props->regIsGlobal = props_v10.regIsGlobal;
  props->forceFlush = props_v10.forceFlush;
  props->speed = props_v10.speed;
  props->port = props_v10.port;
  props->latency = props_v10.latency;
  props->maxComms = props_v10.maxComms;
  props->maxRecvs = props_v10.maxRecvs;
  props->netDeviceType = props_v10.netDeviceType;
  props->netDeviceVersion = props_v10.netDeviceVersion;
  props->vProps.ndevs = props_v10.vProps.ndevs;
  for (int i = 0; i < props->vProps.ndevs; i++) {
    props->vProps.devs[i] = props_v10.vProps.devs[i];
  }
  props->maxP2pBytes = props_v10.maxP2pBytes;
  props->maxCollBytes = props_v10.maxCollBytes;
  props->maxMultiRequestSize = 1;
  props->railId = NCCL_NET_ID_UNDEF;
  props->planeId = NCCL_NET_ID_UNDEF;
  return ncclSuccess;
}

static ncclResult_t ncclNet_v10_as_v12_listen(void* ctx __attribute__((unused)), int dev, void* handle, void** listenComm) {
  return ncclNet_v10->listen(dev, handle, listenComm);
}

static ncclResult_t ncclNet_v10_as_v12_connect(void* ctx, int dev, void* handle, void** sendComm,
                                    ncclNetDeviceHandle_t** sendDevComm) {
  return ncclNet_v10->connect(dev, (ncclNetCommConfig_v10_t*)ctx, handle, sendComm, sendDevComm);
}

static ncclResult_t ncclNet_v10_as_v12_makeVDevice(int* d, ncclNetVDeviceProps_t* props) {
  return ncclNet_v10->makeVDevice(d, (ncclNetVDeviceProps_v10_t*)props);
}

static ncclResult_t ncclNet_v10_as_v12_finalize(void* ctx) {
  ncclNet_v10_refCount--;
  free(ctx);
  return ncclSuccess;
}

static ncclResult_t ncclNet_v10_as_v12_init(void** ctx, uint64_t commId __attribute__((unused)), ncclNetCommConfig_t* config,
                                 ncclDebugLogger_t logfn, ncclProfilerCallback_t proffn) {
  // Keep the per-communicator config for the v10 connect callback.
  ncclResult_t ret = ncclSuccess;
  ncclNetCommConfig_v10_t* config_v10 = nullptr;
  NCCLCHECKGOTO(ncclCalloc(&config_v10, 1), ret, fail);
  config_v10->trafficClass = config->trafficClass;
  // Legacy plugins initialize once while any communicator uses them.
  if (ncclNet_v10_refCount) goto success;
  NCCLCHECKGOTO(ncclNet_v10->init(logfn, proffn), ret, fail);
  ncclNet_v10_as_v12.devices = ncclNet_v10->devices;
  ncclNet_v10_as_v12.getProperties = ncclNet_v10_as_v12_getProperties;
  ncclNet_v10_as_v12.listen = ncclNet_v10_as_v12_listen;
  ncclNet_v10_as_v12.connect = ncclNet_v10_as_v12_connect;
  ncclNet_v10_as_v12.accept = ncclNet_v10->accept;
  ncclNet_v10_as_v12.regMr = ncclNet_v10->regMr;
  ncclNet_v10_as_v12.regMrDmaBuf = ncclNet_v10->regMrDmaBuf;
  ncclNet_v10_as_v12.deregMr = ncclNet_v10->deregMr;
  ncclNet_v10_as_v12.isend = ncclNet_v10->isend;
  ncclNet_v10_as_v12.irecv = ncclNet_v10->irecv;
  ncclNet_v10_as_v12.iflush = ncclNet_v10->iflush;
  ncclNet_v10_as_v12.test = ncclNet_v10->test;
  ncclNet_v10_as_v12.closeSend = ncclNet_v10->closeSend;
  ncclNet_v10_as_v12.closeRecv = ncclNet_v10->closeRecv;
  ncclNet_v10_as_v12.closeListen = ncclNet_v10->closeListen;
  ncclNet_v10_as_v12.getDeviceMr = ncclNet_v10->getDeviceMr;
  ncclNet_v10_as_v12.irecvConsumed = ncclNet_v10->irecvConsumed;
  ncclNet_v10_as_v12.makeVDevice = (ncclNet_v10->makeVDevice) ? ncclNet_v10_as_v12_makeVDevice : nullptr;
  ncclNet_v10_as_v12.finalize = ncclNet_v10_as_v12_finalize;
  ncclNet_v10_as_v12.setNetAttr = nullptr;
success:
  ncclNet_v10_refCount++;
exit:
  *ctx = config_v10;
  return ret;
fail:
  free(config_v10);
  config_v10 = nullptr;
  goto exit;
}

ncclNet_t* getNcclNet_v10(void* lib) {
  ncclNet_v10 = (ncclNet_v10_t*)dlsym(lib, "pcclNetPlugin_v10");
  if (ncclNet_v10) {
    ncclNet_v10_as_v12.name = ncclNet_v10->name;
    ncclNet_v10_as_v12.init = ncclNet_v10_as_v12_init;
    INFO(NCCL_INIT | NCCL_NET, "NET/Plugin: Loaded net plugin %s (v10)", ncclNet_v10->name);
    return &ncclNet_v10_as_v12;
  }
  return nullptr;
}

static ncclNet_t ncclNet_v11_as_v12;
static ncclNet_v11_t* ncclNet_v11;

static ncclResult_t ncclNet_v11_as_v12_getProperties(int dev, ncclNetProperties_t* props) {
  ncclNetProperties_v11_t props_v11;
  NCCLCHECK(ncclNet_v11->getProperties(dev, &props_v11));
  props->name = props_v11.name;
  props->pciPath = props_v11.pciPath;
  props->guid = props_v11.guid;
  props->ptrSupport = props_v11.ptrSupport;
  props->regIsGlobal = props_v11.regIsGlobal;
  props->forceFlush = props_v11.forceFlush;
  props->speed = props_v11.speed;
  props->port = props_v11.port;
  props->latency = props_v11.latency;
  props->maxComms = props_v11.maxComms;
  props->maxRecvs = props_v11.maxRecvs;
  props->netDeviceType = props_v11.netDeviceType;
  props->netDeviceVersion = props_v11.netDeviceVersion;
  props->vProps.ndevs = props_v11.vProps.ndevs;
  for (int i = 0; i < props_v11.vProps.ndevs; i++) props->vProps.devs[i] = props_v11.vProps.devs[i];
  props->maxP2pBytes = props_v11.maxP2pBytes;
  props->maxCollBytes = props_v11.maxCollBytes;
  props->maxMultiRequestSize = props_v11.maxMultiRequestSize;
  props->railId = NCCL_NET_ID_UNDEF;
  props->planeId = NCCL_NET_ID_UNDEF;
  return ncclSuccess;
}

static ncclResult_t ncclNet_v11_as_v12_makeVDevice(int* d, ncclNetVDeviceProps_t* props) {
  return ncclNet_v11->makeVDevice(d, (ncclNetVDeviceProps_v11_t*)props);
}

static ncclResult_t ncclNet_v11_as_v12_setNetAttr(void* ctx, ncclNetAttr_t* netAttr) {
  return ncclNet_v11->setNetAttr(ctx, (ncclNetAttr_v11_t*)netAttr);
}

static ncclResult_t ncclNet_v11_as_v12_init(void** ctx, uint64_t commId, ncclNetCommConfig_t* config,
                                 ncclDebugLogger_t logFunction, ncclProfilerCallback_t profFunction) {
  // Safe cast: ncclNetCommConfig_v11_t and ncclNetCommConfig_v12_t are binary identical.
  NCCLCHECK(ncclNet_v11->init(ctx, commId, (ncclNetCommConfig_v11_t*)config, logFunction, profFunction));
  ncclNet_v11_as_v12.devices = ncclNet_v11->devices;
  ncclNet_v11_as_v12.getProperties = ncclNet_v11_as_v12_getProperties;
  ncclNet_v11_as_v12.listen = ncclNet_v11->listen;
  ncclNet_v11_as_v12.connect = ncclNet_v11->connect;
  ncclNet_v11_as_v12.accept = ncclNet_v11->accept;
  ncclNet_v11_as_v12.regMr = ncclNet_v11->regMr;
  ncclNet_v11_as_v12.regMrDmaBuf = ncclNet_v11->regMrDmaBuf;
  ncclNet_v11_as_v12.deregMr = ncclNet_v11->deregMr;
  ncclNet_v11_as_v12.isend = ncclNet_v11->isend;
  ncclNet_v11_as_v12.irecv = ncclNet_v11->irecv;
  ncclNet_v11_as_v12.iflush = ncclNet_v11->iflush;
  ncclNet_v11_as_v12.test = ncclNet_v11->test;
  ncclNet_v11_as_v12.closeSend = ncclNet_v11->closeSend;
  ncclNet_v11_as_v12.closeRecv = ncclNet_v11->closeRecv;
  ncclNet_v11_as_v12.closeListen = ncclNet_v11->closeListen;
  ncclNet_v11_as_v12.getDeviceMr = ncclNet_v11->getDeviceMr;
  ncclNet_v11_as_v12.irecvConsumed = ncclNet_v11->irecvConsumed;
  ncclNet_v11_as_v12.makeVDevice = (ncclNet_v11->makeVDevice) ? ncclNet_v11_as_v12_makeVDevice : nullptr;
  ncclNet_v11_as_v12.finalize = ncclNet_v11->finalize;
  ncclNet_v11_as_v12.setNetAttr = (ncclNet_v11->setNetAttr) ? ncclNet_v11_as_v12_setNetAttr : nullptr;
  return ncclSuccess;
}

ncclNet_t* getNcclNet_v11(void* lib) {
  ncclNet_v11 = (ncclNet_v11_t*)dlsym(lib, "pcclNetPlugin_v11");
  if (ncclNet_v11) {
    ncclNet_v11_as_v12.name = ncclNet_v11->name;
    ncclNet_v11_as_v12.init = ncclNet_v11_as_v12_init;
    INFO(NCCL_INIT | NCCL_NET, "NET/Plugin: Loaded net plugin %s (v11)", ncclNet_v11->name);
    return &ncclNet_v11_as_v12;
  }
  return nullptr;
}

static ncclNet_v12_t* ncclNet_v12;

ncclNet_t* getNcclNet_v12(void* lib) {
  ncclNet_v12 = (ncclNet_v12_t*)dlsym(lib, "pcclNetPlugin_v12");
  if (ncclNet_v12) {
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v12)", ncclNet_v12->name);
    return ncclNet_v12;
  }
  return nullptr;
}

#define NCCL_NET_VERSION_COUNT 7
getNcclNet_t* getNcclNet[NCCL_NET_VERSION_COUNT] = {
  getNcclNet_v12, getNcclNet_v11, getNcclNet_v10, getNcclNet_v9,
  getNcclNet_v8, getNcclNet_v7, getNcclNet_v6
};

static pthread_mutex_t netPluginLock = PTHREAD_MUTEX_INITIALIZER;
// Each independent Net context retains the plugin library, including built-in networks.
// Plugin ABI flags can also be used outside the selected network's callbacks.
static int netPluginRefCount = 0;
static void* netPluginLib = NULL;
static ncclNet_t* ncclNets[3] = { nullptr, &ncclNetIb, &ncclNetSocket };

enum {
  ncclNetStateInit = 0,
  ncclNetStateEnabled = 1,
  ncclNetStateDisabled = 2,
};

static int ncclNetStates[3] = { ncclNetStateInit, ncclNetStateInit, ncclNetStateInit };

enum {
  netPluginLoadFailed  = -1,
  netPluginLoadReady   =  0,
  netPluginLoadSuccess =  1,
};

static int netPluginStatus = netPluginLoadReady;

PCCL_PARAM(NetPluginEnable, "NET_PLUGIN_ENABLE", 1);

// Called with netPluginLock held and no live communicator references.
static ncclResult_t ncclNetPluginUnload() {
  if (netPluginLib != nullptr) {
    INFO(NCCL_NET, "NET/Plugin: Unload net plugin");
    if (dlclose(netPluginLib) != 0) {
      WARN("NET/Plugin: Failed to unload net plugin: %s", dlerror());
      return ncclSystemError;
    }
    netPluginLib = nullptr;
  }
  ncclNets[0] = nullptr;
  for (int i = 0; i < 3; i++) {
    ncclNetStates[i] = ncclNetStateInit;
  }
  nccl_use_u2mm_host = nccl_use_u2mm_dev = 0;
  nccl_eic_gpu_offset = 0;
  netPluginStatus = netPluginLoadReady;
  return ncclSuccess;
}

// Loading and candidate initialization are serialized with communicator retain/release.
static ncclResult_t ncclNetPluginLoad() {
  ncclResult_t ret = ncclSuccess;
  ncclNet_t** net = &ncclNets[0];

  char ncclNetPluginName[128];
  const char* envPluginName = pcclGetEnvWithDualPrefix("PCCL_NET_PLUGIN");

  if (netPluginLoadFailed == netPluginStatus) {
    goto exit;
  }
  if (netPluginLoadSuccess == netPluginStatus) {
    goto exit;
  }

  if (envPluginName && strlen(envPluginName)) {
    INFO(NCCL_INIT, "Plugin name set by env to %s\n", envPluginName);
  } else {
    if (pcclParamNetPluginEnable() == 0) {
      INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: external plugin loading disabled by PCCL_NET_PLUGIN_ENABLE");
      goto fail;
    }
    envPluginName = "libpccl-net.so";
  }
  netPluginLib = dlopen(envPluginName, RTLD_NOW | RTLD_LOCAL);
  if (netPluginLib == nullptr && strchr(envPluginName, '/') == nullptr) {
    const char* suffix = strrchr(envPluginName, '.');
    if (strncmp(envPluginName, "lib", 3) != 0 || suffix == nullptr || strcmp(suffix, ".so") != 0) {
      snprintf(ncclNetPluginName, sizeof(ncclNetPluginName), "libpccl-net-%s.so", envPluginName);
      envPluginName = ncclNetPluginName;
      netPluginLib = dlopen(envPluginName, RTLD_NOW | RTLD_LOCAL);
    }
  }
  if (netPluginLib == nullptr) {
    // dlopen does not guarantee to set errno, but dlerror only gives us a
    // string, so checking errno doesn't hurt to try to provide a better
    // error message
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin : Plugin (%s) load returned %d : %s, using internal implementation", envPluginName, errno, dlerror());
    goto fail;
  }

  for (int i = 0; i < NCCL_NET_VERSION_COUNT; i++) {
    *net = getNcclNet[i](netPluginLib);
    if (*net) break;
  }
  if (*net == nullptr) goto fail;

  netPluginStatus = netPluginLoadSuccess;

exit:
  return ret;

fail:
  ret = ncclNetPluginUnload();
  netPluginStatus = netPluginLoadFailed;
  goto exit;
}

static ncclResult_t ncclNetCheckDeviceVersion(ncclNet_t* net, int dev) {
  ncclNetProperties_t props;

  NCCLCHECK(net->getProperties(dev, &props));
  ncclNetDeviceType type = props.netDeviceType;
  switch (type) {
  case NCCL_NET_DEVICE_HOST:
    break;
  default:
    WARN("NET/Plugin: Unsupported device type %d for plugin %s", type, net->name);
    return ncclInternalError;
  }

  return ncclSuccess;
}

ncclResult_t ncclNetInit(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  const char* netName = comm->config.netName;
  ncclNetCommConfig_t commConfig = {};
  commConfig.trafficClass = comm->config.trafficClass == NCCL_CONFIG_UNDEF_INT ?
    NCCL_NET_TRAFFIC_CLASS_UNDEF : comm->config.trafficClass;
  pthread_mutex_lock(&netPluginLock);
  if (comm->netPluginRetained) goto exit;
  comm->ncclNet = nullptr;
  NCCLCHECKGOTO(ncclNetPluginLoad(), ret, exit);

  for (int i = 0; i < 3; i++) {
    if (ncclNets[i] == nullptr) continue;
    if (netName && strcasecmp(netName, ncclNets[i]->name) != 0) continue;
    if (ncclNetStates[i] == ncclNetStateDisabled) continue;

    comm->netContext = nullptr;
    if (ncclNets[i]->init(&comm->netContext, comm->commHash, &commConfig,
                         ncclDebugLogForPlugin, ncclProfilerCallback) != ncclSuccess) {
      ncclNetStates[i] = ncclNetStateDisabled;
      continue;
    }

    if (ncclNetStates[i] == ncclNetStateInit) {
      int ndev = 0;
      ncclNetStates[i] = ncclNetStateDisabled;
      if (ncclNets[i]->devices(&ndev) == ncclSuccess && ndev > 0) {
        if (ncclEicNet(ncclNets[i]) && nccl_u2mm_init() != ncclSuccess) {
          WARN("NET/%s: u2mm initialization failed; disabling network backend", ncclNets[i]->name);
        } else {
          ncclNetStates[i] = ncclNetStateEnabled;
        }
      }
    }
    if (ncclNetStates[i] != ncclNetStateEnabled ||
        ncclNetCheckDeviceVersion(ncclNets[i], 0) != ncclSuccess) {
      NCCLCHECKGOTO(ncclNets[i]->finalize(comm->netContext), ret, exit);
      comm->netContext = nullptr;
      continue;
    }

    comm->ncclNet = ncclNets[i];
    comm->useU2mmHost = ncclEicNet(comm->ncclNet) ? nccl_use_u2mm_host : 0;
    comm->useU2mmDev = ncclEicNet(comm->ncclNet) ? nccl_use_u2mm_dev : 0;
    netPluginRefCount++;
    comm->netPluginRetained = true;
    goto exit;
  }

  WARN("Error: network %s not found.", netName ? netName : "");
  ret = ncclInvalidUsage;
  if (netPluginRefCount == 0) NCCLCHECKIGNORE(ncclNetPluginUnload(), ret);
exit:
  pthread_mutex_unlock(&netPluginLock);
  return ret;
}

ncclResult_t ncclNetInitFromParent(ncclComm_t comm, ncclComm_t parent) {
  comm->ncclNet = parent->ncclNet;
  comm->netContext = parent->netContext;
  comm->useU2mmHost = parent->useU2mmHost;
  comm->useU2mmDev = parent->useU2mmDev;
  if (comm->config.netName && strcasecmp(comm->config.netName, parent->ncclNet->name) != 0) {
    WARN("Split shares resources, but parent comm netName %s is different from child comm netName %s",
         parent->ncclNet->name, comm->config.netName);
    return ncclInvalidUsage;
  }
  if (comm->config.trafficClass != NCCL_CONFIG_UNDEF_INT && comm->config.trafficClass != parent->config.trafficClass) {
    INFO(NCCL_INIT, "Comm config trafficClass (%d) does not match the parent (%d)", comm->config.trafficClass,
         parent->config.trafficClass);
  }
  return ncclSuccess;
}

ncclResult_t ncclNetFinalize(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  pthread_mutex_lock(&netPluginLock);
  if (comm->netPluginRetained) {
    NCCLCHECKGOTO(comm->ncclNet->finalize(comm->netContext), ret, exit);
    comm->netContext = nullptr;
    comm->ncclNet = nullptr;
    comm->netPluginRetained = false;
    if (--netPluginRefCount == 0) ret = ncclNetPluginUnload();
  }
exit:
  pthread_mutex_unlock(&netPluginLock);
  return ret;
}

ncclResult_t ncclGpuGdrSupport(int* gdrSupport) {
  // In CUDA 11.3 and later we can now query the cudaDevAttrGPUDirectRDMASupported attribute
  int hggcDev, attr = 0;
  HGGCCHECK(hggcGetDevice(&hggcDev));
  HGGCCHECK(hggcDeviceGetAttribute(&attr, hggcDevAttrGPUDirectRDMASupported, hggcDev));
  *gdrSupport = attr;
  return ncclSuccess;
}

bool ncclEicNet(ncclNet_t* net) {
  return net && strcmp(net->name, EIC_PLUGIN_NAME) == 0;
}
