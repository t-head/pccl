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
#include "u2mm.h"
// #include "checks.h"

#include <string.h>
#include <strings.h>
// #include <errno.h>
#include <dlfcn.h>
//#include <sys/types.h>
//#include <sys/stat.h>
//#include <unistd.h>

static ncclNet_v6_t ncclNet_v4_as_v6;
static ncclNet_v6_t ncclNet_v5_as_v6;
static ncclNet_v4_t *ncclNet_v4;
static ncclNet_v5_t *ncclNet_v5;

static ncclResult_t ncclNet_v4_as_v6_getProperties(int dev, ncclNetProperties_v6_t* props) {
  ncclNetProperties_v4_t p4;
  ncclResult_t ans = ncclNet_v4->getProperties(dev, &p4);
  if (ans != ncclSuccess) return ans;
  props->name = p4.name;
  props->pciPath = p4.pciPath;
  props->guid = p4.guid;
  props->ptrSupport = p4.ptrSupport;
  props->speed = p4.speed;
  props->port = p4.port;
  props->maxComms = p4.maxComms;
  props->maxRecvs = 1;
  props->latency = 0;
  return ncclSuccess;
}

static ncclResult_t ncclNet_v4_as_v6_isend(void* sendComm, void* data, int size, int tag, void* mhandle, void** request) {
  return ncclNet_v4->isend(sendComm, data, size, mhandle, request);
}

static ncclResult_t ncclNet_v4_as_v6_irecv(void* recvComm, int n, void** data, int* sizes, int* tags, void** mhandles, void** request) {
  if (n == 0) return ncclSuccess;
  if (n != 1) return ncclInvalidArgument;
  return ncclNet_v4->irecv(recvComm, data[0], sizes[0], mhandles[0], request);
}

static ncclResult_t ncclNet_v4_as_v6_iflush(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request) {
  if (n == 0) return ncclSuccess;
  if (n != 1) return ncclInvalidArgument;
  return ncclNet_v4->iflush(recvComm, data[0], sizes[0], mhandles[0], request);
}

// We use a wrapper around the v4 init to copy over the struct contents
// post-init since they may not be initialized before hand.
static ncclResult_t ncclNet_v4_as_v6_init(ncclDebugLogger_t logfn) {
  NCCLCHECK(ncclNet_v4->init(logfn));
  ncclNet_v4_as_v6.name = ncclNet_v4->name;
  ncclNet_v4_as_v6.devices = ncclNet_v4->devices;
  ncclNet_v4_as_v6.getProperties = ncclNet_v4_as_v6_getProperties;
  ncclNet_v4_as_v6.listen = ncclNet_v4->listen;
  ncclNet_v4_as_v6.connect = ncclNet_v4->connect;
  ncclNet_v4_as_v6.accept = ncclNet_v4->accept;
  ncclNet_v4_as_v6.regMr = ncclNet_v4->regMr;
  ncclNet_v4_as_v6.regMrDmaBuf = NULL;
  ncclNet_v4_as_v6.deregMr = ncclNet_v4->deregMr;
  ncclNet_v4_as_v6.isend = ncclNet_v4_as_v6_isend;
  ncclNet_v4_as_v6.irecv = ncclNet_v4_as_v6_irecv;
  ncclNet_v4_as_v6.iflush = ncclNet_v4_as_v6_iflush;
  ncclNet_v4_as_v6.test = ncclNet_v4->test;
  ncclNet_v4_as_v6.closeSend = ncclNet_v4->closeSend;
  ncclNet_v4_as_v6.closeRecv = ncclNet_v4->closeRecv;
  ncclNet_v4_as_v6.closeListen = ncclNet_v4->closeListen;
  return ncclSuccess;
}

// We use a wrapper around the v5 init to copy over the struct contents
// post-init since they may not be initialized before hand.
static ncclResult_t ncclNet_v5_as_v6_init(ncclDebugLogger_t logfn) {
  NCCLCHECK(ncclNet_v5->init(logfn));
  ncclNet_v5_as_v6.name = ncclNet_v5->name;
  ncclNet_v5_as_v6.devices = ncclNet_v5->devices;
  ncclNet_v5_as_v6.getProperties = ncclNet_v5->getProperties;
  ncclNet_v5_as_v6.listen = ncclNet_v5->listen;
  ncclNet_v5_as_v6.connect = ncclNet_v5->connect;
  ncclNet_v5_as_v6.accept = ncclNet_v5->accept;
  ncclNet_v5_as_v6.regMr = ncclNet_v5->regMr;
  ncclNet_v5_as_v6.regMrDmaBuf = NULL;
  ncclNet_v5_as_v6.deregMr = ncclNet_v5->deregMr;
  ncclNet_v5_as_v6.isend = ncclNet_v5->isend;
  ncclNet_v5_as_v6.irecv = ncclNet_v5->irecv;
  ncclNet_v5_as_v6.iflush = ncclNet_v5->iflush;
  ncclNet_v5_as_v6.test = ncclNet_v5->test;
  ncclNet_v5_as_v6.closeSend = ncclNet_v5->closeSend;
  ncclNet_v5_as_v6.closeRecv = ncclNet_v5->closeRecv;
  ncclNet_v5_as_v6.closeListen = ncclNet_v5->closeListen;
  return ncclSuccess;
}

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
static ncclResult_t ncclNetDependencyErrors[3] = { ncclSuccess, ncclSuccess, ncclSuccess };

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
  ncclNet_v4 = nullptr;
  ncclNet_v5 = nullptr;
  memset(&ncclNet_v4_as_v6, 0, sizeof(ncclNet_v4_as_v6));
  memset(&ncclNet_v5_as_v6, 0, sizeof(ncclNet_v5_as_v6));
  for (int i = 0; i < 3; i++) {
    ncclNetStates[i] = ncclNetStateInit;
    ncclNetDependencyErrors[i] = ncclSuccess;
  }
  nccl_use_u2mm_host = nccl_use_u2mm_dev = 0;
  nccl_eic_gpu_offset = 0;
  netPluginStatus = netPluginLoadReady;
  return ncclSuccess;
}

// Loading and candidate initialization are serialized with communicator retain/release.
static ncclResult_t ncclNetPluginLoad() {
  ncclResult_t ret = ncclSuccess;
  ncclNet_v6_t** net = &ncclNets[0];

  char ncclNetPluginName[128];
  const char* envPluginName = pcclGetEnvWithDualPrefix("PCCL_NET_PLUGIN");

  if (netPluginLoadFailed == netPluginStatus) {
    goto exit;
  }
  if (netPluginLoadSuccess == netPluginStatus) {
    goto exit;
  }

  if (envPluginName && strlen(envPluginName)) {
    snprintf(ncclNetPluginName, 128, "libpccl-net-%s.so", envPluginName);
    INFO(NCCL_INIT, "Plugin name set by env to %s\n", ncclNetPluginName);
  } else {
    if (pcclParamNetPluginEnable() == 0) {
      INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: external plugin loading disabled by PCCL_NET_PLUGIN_ENABLE");
      goto fail;
    }
    sprintf(ncclNetPluginName, "libpccl-net.so");
  }
  netPluginLib = dlopen(ncclNetPluginName, RTLD_NOW | RTLD_LOCAL);
  if (netPluginLib == nullptr) {
    // dlopen does not guarantee to set errno, but dlerror only gives us a
    // string, so checking errno doesn't hurt to try to provide a better
    // error message
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin : Plugin (%s) load returned %d : %s, using internal implementation", ncclNetPluginName, errno, dlerror());
    goto fail;
  }

  *net = (ncclNet_v6_t*)dlsym(netPluginLib, "pcclNetPlugin_v6");
  if (*net == nullptr) {
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find pcclNetPlugin_v6 symbol.");
    // Try v5 plugin
    ncclNet_v5 = (ncclNet_v5_t*)dlsym(netPluginLib, "pcclNetPlugin_v5");
    if (ncclNet_v5 == nullptr) {
      ncclNet_v4 = (ncclNet_v4_t*)dlsym(netPluginLib, "pcclNetPlugin_v4");
      if (ncclNet_v4 == nullptr) {
        INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find pcclNetPlugin symbol (v4 or v5).");
        goto fail;
      }
      *net = &ncclNet_v4_as_v6;
      ncclNet_v4_as_v6.init = ncclNet_v4_as_v6_init;
      // Set the name right away to allow for NCCL_NET=... to work
      ncclNet_v4_as_v6.name = ncclNet_v4->name;
      INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v4)", (*net)->name);
    } else {
      *net = &ncclNet_v5_as_v6;
      ncclNet_v5_as_v6.init = ncclNet_v5_as_v6_init;
      // Set the name right away to allow for NCCL_NET=... to work
      ncclNet_v5_as_v6.name = ncclNet_v5->name;
      INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v5)", (*net)->name);
    }
  } else {
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v6)", (*net)->name);
  }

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
      if (ncclNets[i]->init(ncclDebugLogForPlugin) == ncclSuccess &&
          ncclNets[i]->devices(&ndev) == ncclSuccess && ndev > 0) {
        if (ncclEicNet(ncclNets[i])) ncclNetDependencyErrors[i] = nccl_u2mm_init();
        if (ncclNetDependencyErrors[i] == ncclSuccess) ncclNetStates[i] = ncclNetStateEnabled;
      }
    }
    if (ncclNetDependencyErrors[i] != ncclSuccess) {
      if (netName || ncclParamBootstrapNetEnable()) {
        WARN("NET/%s: u2mm initialization failed (%d); select an available PCCL_NET on all ranks",
             ncclNets[i]->name, ncclNetDependencyErrors[i]);
        ret = ncclNetDependencyErrors[i];
        goto fail;
      }
      WARN("NET/%s: u2mm initialization failed (%d); trying another network. All ranks must use the same backend",
           ncclNets[i]->name, ncclNetDependencyErrors[i]);
      continue;
    }
    if (ncclNetStates[i] != ncclNetStateEnabled) continue;

    comm->ncclNet = ncclNets[i];
    comm->useU2mmHost = ncclEicNet(comm->ncclNet) ? nccl_use_u2mm_host : 0;
    comm->useU2mmDev = ncclEicNet(comm->ncclNet) ? nccl_use_u2mm_dev : 0;
    netPluginRefCount++;
    comm->netPluginRetained = true;
    goto exit;
  }

  WARN("Error: network %s not found.", netName ? netName : "");
  ret = ncclInvalidUsage;
fail:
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

int ncclNetVersion(ncclComm_t comm) {
  return (comm->ncclNet == &ncclNet_v4_as_v6) ? 4 : ((comm->ncclNet == &ncclNet_v5_as_v6) ? 5 : 6);
}

bool ncclEicNet(ncclNet_t* net) {
  return net && strcmp(net->name, EIC_PLUGIN_NAME) == 0;
}
