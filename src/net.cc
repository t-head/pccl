/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2024-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "net.h"
#include "comm.h"
#include "transport.h"
#include "param.h"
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

static ncclNet_t ncclNet_v6_as_v10;
static ncclNet_v6_t* ncclNet_v6;

static ncclResult_t ncclNet_v6_as_v10_getProperties(int dev, ncclNetProperties_t* props) {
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
  return ncclSuccess;
}

static ncclResult_t ncclNet_v6_as_v10_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1UL<<31) return ncclInternalError;
  return ncclNet_v6->regMr(comm, data, (int) size, type, mhandle);
}

static ncclResult_t ncclNet_v6_as_v10_connect(int dev, ncclNetCommConfig_t* config, void* handle, void** sendComm,
    ncclNetDeviceHandle_t** /*sendDevComm*/) {
  return ncclNet_v6->connect(dev, handle, sendComm);
}

static ncclResult_t ncclNet_v6_as_v10_accept(void* listenComm, void** recvComm, ncclNetDeviceHandle_t** /*recvDevComm*/) {
  return ncclNet_v6->accept(listenComm, recvComm);
}

static ncclResult_t ncclNet_v6_as_v10_isend(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* pHandle,
    void** request) {
  int sizeInt;
  if (size > MAX_NET_SIZE) return ncclInternalError;
  sizeInt = (int)size;
  ncclResult_t ans = ncclNet_v6->isend(sendComm, data, sizeInt, tag, mhandle, request);
  return ans;
}

static ncclResult_t ncclNet_v6_as_v10_irecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
    void** pHandles, void** request) {
  int sizesInt[NCCL_PROXY_MAX_SUBS];
  if (*request == (void *)NCCL_NET_OPTIONAL_RECV_COMPLETION) *request = nullptr;
  for (int i=0; i<n; i++) {
    if (sizes[i] > MAX_NET_SIZE) return ncclInternalError;
    sizesInt[i] = (int) sizes[i];
  }
  ncclResult_t ans = ncclNet_v6->irecv(recvComm, n, data, sizesInt, tags, mhandles, request);
  return ans;
}

static ncclResult_t ncclNet_v6_as_v10_init(ncclDebugLogger_t logfn, ncclProfilerCallback_t proffn) {
  NCCLCHECK(ncclNet_v6->init(logfn));
  ncclNet_v6_as_v10.name = ncclNet_v6->name;
  ncclNet_v6_as_v10.devices = ncclNet_v6->devices;
  ncclNet_v6_as_v10.getProperties = ncclNet_v6_as_v10_getProperties;
  ncclNet_v6_as_v10.listen = ncclNet_v6->listen;
  ncclNet_v6_as_v10.connect = ncclNet_v6_as_v10_connect;
  ncclNet_v6_as_v10.accept =  ncclNet_v6_as_v10_accept;
  ncclNet_v6_as_v10.regMr = ncclNet_v6_as_v10_regMr;
  ncclNet_v6_as_v10.regMrDmaBuf = ncclNet_v6->regMrDmaBuf;
  ncclNet_v6_as_v10.deregMr = ncclNet_v6->deregMr;
  ncclNet_v6_as_v10.isend = ncclNet_v6_as_v10_isend;
  ncclNet_v6_as_v10.irecv = ncclNet_v6_as_v10_irecv;
  ncclNet_v6_as_v10.iflush = ncclNet_v6->iflush;
  ncclNet_v6_as_v10.test = ncclNet_v6->test;
  ncclNet_v6_as_v10.closeSend = ncclNet_v6->closeSend;
  ncclNet_v6_as_v10.closeRecv = ncclNet_v6->closeRecv;
  ncclNet_v6_as_v10.closeListen = ncclNet_v6->closeListen;
  ncclNet_v6_as_v10.getDeviceMr = NULL;
  ncclNet_v6_as_v10.irecvConsumed = NULL;
  ncclNet_v6_as_v10.makeVDevice  = NULL;
  return ncclSuccess;
}

ncclNet_t* getNcclNet_v6(void* lib) {
  ncclNet_v6 = (ncclNet_v6_t*)dlsym(lib, "pcclNetPlugin_v6");
  if (ncclNet_v6) {
    ncclNet_v6_as_v10.name = ncclNet_v6->name;
    ncclNet_v6_as_v10.init = ncclNet_v6_as_v10_init;
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v6)", ncclNet_v6->name);
    return &ncclNet_v6_as_v10;
  }
  INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find pcclNetPlugin_v6 symbol.");
  return nullptr;
}

static ncclNet_t ncclNet_v7_as_v10;
static ncclNet_v7_t* ncclNet_v7;

static ncclResult_t ncclNet_v7_as_v10_getProperties(int dev, ncclNetProperties_t* props) {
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
  return ncclSuccess;
}

static ncclResult_t ncclNet_v7_as_v10_connect(int dev, ncclNetCommConfig_t* config, void* handle, void** sendComm,
    ncclNetDeviceHandle_t** sendDevComm) {
  return ncclNet_v7->connect(dev, handle, sendComm, sendDevComm);
}

static ncclResult_t ncclNet_v7_as_v10_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1UL<<31) return ncclInternalError;
  return ncclNet_v7->regMr(comm, data, (int) size, type, mhandle);
}

static ncclResult_t ncclNet_v7_as_v10_isend(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* pHandle,
    void** request) {
  int sizeInt;
  if (size > MAX_NET_SIZE) return ncclInternalError;
  sizeInt = (int)size;
  ncclResult_t ans = ncclNet_v7->isend(sendComm, data, sizeInt, tag, mhandle, request);
  return ans;
}

static ncclResult_t ncclNet_v7_as_v10_irecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
    void** pHandles, void** request) {
  int sizesInt[NCCL_PROXY_MAX_SUBS];
  if (*request == (void *)NCCL_NET_OPTIONAL_RECV_COMPLETION) *request = nullptr;
  for (int i=0; i<n; i++) {
    if (sizes[i] > MAX_NET_SIZE) return ncclInternalError;
    sizesInt[i] = (int) sizes[i];
  }
  ncclResult_t ans = ncclNet_v7->irecv(recvComm, n, data, sizesInt, tags, mhandles, request);
  return ans;
}

static ncclResult_t ncclNet_v7_as_v10_init(ncclDebugLogger_t logfn, ncclProfilerCallback_t proffn) {
  NCCLCHECK(ncclNet_v7->init(logfn));
  ncclNet_v7_as_v10.name = ncclNet_v7->name;
  ncclNet_v7_as_v10.devices = ncclNet_v7->devices;
  ncclNet_v7_as_v10.getProperties = ncclNet_v7_as_v10_getProperties;
  ncclNet_v7_as_v10.listen = ncclNet_v7->listen;
  ncclNet_v7_as_v10.connect = ncclNet_v7_as_v10_connect;
  ncclNet_v7_as_v10.accept =  ncclNet_v7->accept;
  ncclNet_v7_as_v10.regMr = ncclNet_v7_as_v10_regMr;
  ncclNet_v7_as_v10.regMrDmaBuf = ncclNet_v7->regMrDmaBuf;
  ncclNet_v7_as_v10.deregMr = ncclNet_v7->deregMr;
  ncclNet_v7_as_v10.isend = ncclNet_v7_as_v10_isend;
  ncclNet_v7_as_v10.irecv = ncclNet_v7_as_v10_irecv;
  ncclNet_v7_as_v10.iflush = ncclNet_v7->iflush;
  ncclNet_v7_as_v10.test = ncclNet_v7->test;
  ncclNet_v7_as_v10.closeSend = ncclNet_v7->closeSend;
  ncclNet_v7_as_v10.closeRecv = ncclNet_v7->closeRecv;
  ncclNet_v7_as_v10.closeListen = ncclNet_v7->closeListen;
  ncclNet_v7_as_v10.getDeviceMr = ncclNet_v7->getDeviceMr;
  ncclNet_v7_as_v10.irecvConsumed = ncclNet_v7->irecvConsumed;
  ncclNet_v7_as_v10.makeVDevice  = NULL;
  return ncclSuccess;
}

ncclNet_t* getNcclNet_v7(void* lib) {
  ncclNet_v7 = (ncclNet_v7_t*)dlsym(lib, "pcclNetPlugin_v7");
  if (ncclNet_v7) {
    ncclNet_v7_as_v10.name = ncclNet_v7->name;
    ncclNet_v7_as_v10.init = ncclNet_v7_as_v10_init;
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v7)", ncclNet_v7->name);
    return &ncclNet_v7_as_v10;
  }
  INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find pcclNetPlugin_v7 symbol.");
  return nullptr;
}

static ncclNet_t ncclNet_v8_as_v10;
static ncclNet_v8_t* ncclNet_v8;

static ncclResult_t ncclNet_v8_as_v10_getProperties(int dev, ncclNetProperties_t* props) {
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
  return ncclSuccess;
}

static ncclResult_t ncclNet_v8_as_v10_connect(int dev, ncclNetCommConfig_t* config, void* handle, void** sendComm,
    ncclNetDeviceHandle_t** sendDevComm) {
  return ncclNet_v8->connect(dev, handle, sendComm, sendDevComm);
}

static ncclResult_t ncclNet_v8_as_v10_isend(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* pHandle,
    void** request) {
  int sizeInt;
  if (size > MAX_NET_SIZE) return ncclInternalError;
  sizeInt = (int)size;
  ncclResult_t ans = ncclNet_v8->isend(sendComm, data, sizeInt, tag, mhandle, request);
  return ans;
}

static ncclResult_t ncclNet_v8_as_v10_irecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
    void** pHandles, void** request) {
  int sizesInt[NCCL_PROXY_MAX_SUBS];
  if (*request == (void *)NCCL_NET_OPTIONAL_RECV_COMPLETION) *request = nullptr;
  for (int i=0; i<n; i++) {
    if (sizes[i] > MAX_NET_SIZE) return ncclInternalError;
    sizesInt[i] = (int) sizes[i];
  }
  ncclResult_t ans = ncclNet_v8->irecv(recvComm, n, data, sizesInt, tags, mhandles, request);
  return ans;
}

static ncclResult_t ncclNet_v8_as_v10_init(ncclDebugLogger_t logfn, ncclProfilerCallback_t proffn) {
  NCCLCHECK(ncclNet_v8->init(logfn));
  ncclNet_v8_as_v10.name = ncclNet_v8->name;
  ncclNet_v8_as_v10.devices = ncclNet_v8->devices;
  ncclNet_v8_as_v10.getProperties = ncclNet_v8_as_v10_getProperties;
  ncclNet_v8_as_v10.listen = ncclNet_v8->listen;
  ncclNet_v8_as_v10.connect = ncclNet_v8_as_v10_connect;
  ncclNet_v8_as_v10.accept =  ncclNet_v8->accept;
  ncclNet_v8_as_v10.regMr = ncclNet_v8->regMr;
  ncclNet_v8_as_v10.regMrDmaBuf = ncclNet_v8->regMrDmaBuf;
  ncclNet_v8_as_v10.deregMr = ncclNet_v8->deregMr;
  ncclNet_v8_as_v10.isend = ncclNet_v8_as_v10_isend;
  ncclNet_v8_as_v10.irecv = ncclNet_v8_as_v10_irecv;
  ncclNet_v8_as_v10.iflush = ncclNet_v8->iflush;
  ncclNet_v8_as_v10.test = ncclNet_v8->test;
  ncclNet_v8_as_v10.closeSend = ncclNet_v8->closeSend;
  ncclNet_v8_as_v10.closeRecv = ncclNet_v8->closeRecv;
  ncclNet_v8_as_v10.closeListen = ncclNet_v8->closeListen;
  ncclNet_v8_as_v10.getDeviceMr = ncclNet_v8->getDeviceMr;
  ncclNet_v8_as_v10.irecvConsumed = ncclNet_v8->irecvConsumed;
  ncclNet_v8_as_v10.makeVDevice   = NULL;
  return ncclSuccess;
}

ncclNet_t* getNcclNet_v8(void* lib) {
  ncclNet_v8 = (ncclNet_v8_t*)dlsym(lib, "pcclNetPlugin_v8");
  if (ncclNet_v8) {
    ncclNet_v8_as_v10.name = ncclNet_v8->name;
    ncclNet_v8_as_v10.init = ncclNet_v8_as_v10_init;
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v8)", ncclNet_v8->name);
    return &ncclNet_v8_as_v10;
  }
  INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find pcclNetPlugin_v8 symbol.");
  return nullptr;
}

static ncclNet_t ncclNet_v9_as_v10;
static ncclNet_v9_t* ncclNet_v9;

static ncclResult_t ncclNet_v9_as_v10_getProperties(int dev, ncclNetProperties_t* props) {
  return ncclNet_v9->getProperties(dev, (ncclNetProperties_v9_t *)props);
}

static ncclResult_t ncclNet_v9_as_v10_isend(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* pHandle,
    void** request) {
  return ncclNet_v9->isend(sendComm, data, size, tag, mhandle, request);
}

static ncclResult_t ncclNet_v9_as_v10_irecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
    void** pHandles, void** request) {
  return ncclNet_v9->irecv(recvComm, n, data, sizes, tags, mhandles, request);
}

static ncclResult_t ncclNet_v9_as_v10_connect(int dev, ncclNetCommConfig_t* config, void* handle, void** sendComm,
    ncclNetDeviceHandle_t** sendDevComm) {
  return ncclNet_v9->connect(dev, handle, sendComm, sendDevComm);
}

static ncclResult_t ncclNet_v9_as_v10_makeVDevice(int* d, ncclNetVDeviceProps_t* props) {
  return ncclNet_v9->makeVDevice(d, (ncclNetVDeviceProps_v9_t*)props);
}

static ncclResult_t ncclNet_v9_as_v10_init(ncclDebugLogger_t logfn, ncclProfilerCallback_t proffn) {
  NCCLCHECK(ncclNet_v9->init(logfn));
  ncclNet_v9_as_v10.name = ncclNet_v9->name;
  ncclNet_v9_as_v10.devices = ncclNet_v9->devices;
  ncclNet_v9_as_v10.getProperties = ncclNet_v9_as_v10_getProperties;
  ncclNet_v9_as_v10.listen = ncclNet_v9->listen;
  ncclNet_v9_as_v10.connect = ncclNet_v9_as_v10_connect;
  ncclNet_v9_as_v10.accept = ncclNet_v9->accept;
  ncclNet_v9_as_v10.regMr = ncclNet_v9->regMr;
  ncclNet_v9_as_v10.regMrDmaBuf = ncclNet_v9->regMrDmaBuf;
  ncclNet_v9_as_v10.deregMr = ncclNet_v9->deregMr;
  ncclNet_v9_as_v10.isend = ncclNet_v9_as_v10_isend;
  ncclNet_v9_as_v10.irecv = ncclNet_v9_as_v10_irecv;
  ncclNet_v9_as_v10.iflush = ncclNet_v9->iflush;
  ncclNet_v9_as_v10.test = ncclNet_v9->test;
  ncclNet_v9_as_v10.closeSend = ncclNet_v9->closeSend;
  ncclNet_v9_as_v10.closeRecv = ncclNet_v9->closeRecv;
  ncclNet_v9_as_v10.closeListen = ncclNet_v9->closeListen;
  ncclNet_v9_as_v10.getDeviceMr = ncclNet_v9->getDeviceMr;
  ncclNet_v9_as_v10.irecvConsumed = ncclNet_v9->irecvConsumed;
  ncclNet_v9_as_v10.makeVDevice = (ncclNet_v9->makeVDevice) ? ncclNet_v9_as_v10_makeVDevice : nullptr;
  return ncclSuccess;
}

ncclNet_t* getNcclNet_v9(void* lib) {
  ncclNet_v9 = (ncclNet_v9_t*)dlsym(lib, "pcclNetPlugin_v9");
  if (ncclNet_v9) {
    ncclNet_v9_as_v10.name = ncclNet_v9->name;
    ncclNet_v9_as_v10.init = ncclNet_v9_as_v10_init;
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v9)", ncclNet_v9->name);
    return &ncclNet_v9_as_v10;
  }
  INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find pcclNetPlugin_v9 symbol.");
  return nullptr;
}

static ncclNet_v10_t* ncclNet_v10;

ncclNet_t* getNcclNet_v10(void* lib) {
  ncclNet_v10 = (ncclNet_v10_t*)dlsym(lib, "pcclNetPlugin_v10");
  if (ncclNet_v10) {
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v10)", ncclNet_v10->name);
    return ncclNet_v10;
  }
  INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find pcclNetPlugin_v10 symbol.");
  return nullptr;
}

#define NCCL_NET_VERSION_COUNT 5
getNcclNet_t* getNcclNet[NCCL_NET_VERSION_COUNT] = {
  getNcclNet_v10, getNcclNet_v9, getNcclNet_v8,
  getNcclNet_v7, getNcclNet_v6
};

static pthread_mutex_t netPluginLock = PTHREAD_MUTEX_INITIALIZER;
// All live communicators retain the plugin library, including users of built-in networks.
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
    if (strchr(envPluginName, '/') == nullptr) {
      snprintf(ncclNetPluginName, 128, "libpccl-net-%s.so", envPluginName);
      envPluginName = ncclNetPluginName;
    }
    INFO(NCCL_INIT, "Plugin name set by env to %s\n", envPluginName);
  } else {
    if (pcclParamNetPluginEnable() == 0) {
      INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: external plugin loading disabled by PCCL_NET_PLUGIN_ENABLE");
      goto fail;
    }
    envPluginName = "libpccl-net.so";
  }
  netPluginLib = dlopen(envPluginName, RTLD_NOW | RTLD_LOCAL);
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

ncclResult_t ncclNetInit(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  const char* netName = comm->config.netName;
  pthread_mutex_lock(&netPluginLock);
  if (comm->netPluginRetained) goto exit;
  comm->ncclNet = nullptr;
  NCCLCHECKGOTO(ncclNetPluginLoad(), ret, exit);

  for (int i = 0; i < 3; i++) {
    if (ncclNets[i] == nullptr) continue;
    if (netName && strcasecmp(netName, ncclNets[i]->name) != 0) continue;

    if (ncclNetStates[i] == ncclNetStateInit) {
      int ndev = 0;
      ncclNetStates[i] = ncclNetStateDisabled;
      if (ncclNets[i]->init(ncclDebugLogForPlugin, ncclProfilerCallback) == ncclSuccess &&
          ncclNets[i]->devices(&ndev) == ncclSuccess && ndev > 0) {
        ncclNetStates[i] = ncclNetStateEnabled;
      }
    }
    if (ncclNetStates[i] != ncclNetStateEnabled) continue;

    comm->ncclNet = ncclNets[i];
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

ncclResult_t ncclNetFinalize(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  pthread_mutex_lock(&netPluginLock);
  comm->ncclNet = nullptr;
  if (comm->netPluginRetained) {
    comm->netPluginRetained = false;
    if (--netPluginRefCount == 0) ret = ncclNetPluginUnload();
  }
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
