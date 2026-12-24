//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#include <dlfcn.h>
#include <errno.h>
#include <stdlib.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "core.h"
#include "bootstrap.h"
#include "transport.h"
#include "ext_kernel_plugin.h"

pthread_mutex_t extKernelPluginLock = PTHREAD_MUTEX_INITIALIZER;
static int extKernelPluginRefCount;
static void* extKernelPluginLib = NULL;
static struct pcclExtKernel extKernelPlugin;

template <typename Plugin>
static void setExtKernelCallbacks(const Plugin* plugin) {
  extKernelPlugin.name = plugin->name;
  extKernelPlugin.kernelPluginInit = plugin->kernelPluginInit;
  extKernelPlugin.kernelPluginConfigWorkspace = plugin->kernelPluginConfigWorkspace;
  extKernelPlugin.kernelPluginExecute = plugin->kernelPluginExecute;
  extKernelPlugin.kernelPluginDump = plugin->kernelPluginDump;
  extKernelPlugin.kernelPluginDestroy = plugin->kernelPluginDestroy;
}

PCCL_PARAM(EnableExtKernel, "ENABLE_EXT_KERNEL", 1);

#define MAX_STR_LEN 255
static void* tryOpenLib(char* name, int* err, char* errStr) {
  *err = 0;
  if (NULL == name || strlen(name) == 0) {
    return NULL;
  }

  if (strncasecmp(name, "STATIC_PLUGIN", strlen(name)) == 0) {
    name = NULL;
  }

  void *handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
  if (NULL == handle) {
    strncpy(errStr, dlerror(), MAX_STR_LEN);
    errStr[MAX_STR_LEN] = '\0';
    if (strstr(errStr, name) && strstr(errStr, "No such file or directory")) {
      *err = ENOENT;
    }
  }
  return handle;
}

static char* tryOpenLibCheck(int openErr, char* openErrStr, char* nameList, int *nameListLen, char* name) {
  if (openErr == ENOENT) {
    snprintf(nameList, *nameListLen, " %s", name);
    nameList += strlen(name) + 1;
    *nameListLen -= strlen(name) + 1;
    return nameList;
  }
  INFO(NCCL_INIT|NCCL_EXT, "ExtKernel/Plugin: %s", openErrStr);
  return nameList;
}

static void* openExtKernelPluginLib(char* couldNotFindNames, int len) {
  int openErr;
  void *pluginLib;
  char extKernelPluginLibName[PATH_MAX];
  char openErrStr[MAX_STR_LEN + 1] = { 0 };
  const char *envExtKernelPluginName = pcclGetEnvWithDualPrefix("PCCL_EXT_KERNEL_PLUGIN");
  if (envExtKernelPluginName && strlen(envExtKernelPluginName)) {
    snprintf(extKernelPluginLibName, PATH_MAX, "%s", envExtKernelPluginName);
    pluginLib = tryOpenLib(extKernelPluginLibName, &openErr, openErrStr);
    if (pluginLib) {
      INFO(NCCL_INIT|NCCL_EXT, "ExtKernel/Plugin: Plugin name set by env to %s", extKernelPluginLibName);
      return pluginLib;
    }
    couldNotFindNames = tryOpenLibCheck(openErr, openErrStr, couldNotFindNames, &len, extKernelPluginLibName);
  } else {
    snprintf(extKernelPluginLibName, PATH_MAX, "libpccl-ext-kernel.so");
    pluginLib = tryOpenLib(extKernelPluginLibName, &openErr, openErrStr);
    if (pluginLib) {
      return pluginLib;
    }
    couldNotFindNames = tryOpenLibCheck(openErr, openErrStr, couldNotFindNames, &len, extKernelPluginLibName);
  }
  return NULL;
}

enum {
  extKernelPluginLoadFailed  = -1,
  extKernelPluginLoadReady   =  0,
  extKernelPluginLoadSuccess =  1,
};

// for ext kernel, MAX_PLUGIN_LOAD=2 just used to protect the snprintf
#define MAX_PLUGIN_LOAD 2

static int extKernelPluginStatus = extKernelPluginLoadReady;
static void loadExtKernelPlugin(ncclComm_t comm) {
  if (pcclParamEnableExtKernel() == 0) return;
  const char* algoStr = pcclGetEnvWithDualPrefix("PCCL_ALGO");
  const char* protoStr = pcclGetEnvWithDualPrefix("PCCL_PROTO");
  if (algoStr != NULL || protoStr != NULL) {
    INFO(NCCL_EXT, "Skip ext kernel init due to PCCL_ALGO or PCCL_PROTO set");
    return;
  }

  if (!comm->globalIcnP2pSupport) {
    INFO(NCCL_EXT, "Skip ext kernel init due to not fully icn connection");
    return;
  }

  char couldNotFindNames[MAX_PLUGIN_LOAD*PATH_MAX] = { 0 };
  pthread_mutex_lock(&extKernelPluginLock);
  if (extKernelPluginLoadFailed == extKernelPluginStatus) goto exit;
  if (extKernelPluginLoadSuccess == extKernelPluginStatus) {
    comm->extKernel = &extKernelPlugin;
    ++extKernelPluginRefCount;
    goto exit;
  }

  extKernelPluginLib = openExtKernelPluginLib(couldNotFindNames, MAX_PLUGIN_LOAD*PATH_MAX);
  if (extKernelPluginLib == NULL) {
    if (strlen(couldNotFindNames)) {
      INFO(NCCL_INIT|NCCL_EXT, "ExtKernel/Plugin: Could not find:%s. Using default pccl kernel.", couldNotFindNames);
    } else {
      INFO(NCCL_INIT|NCCL_EXT, "ExtKernel/Plugin: Using default pccl kernel.");
    }
    goto fail;
  }

  extKernelPlugin.v2 = static_cast<const pcclExtKernel_v2_t*>(
      dlsym(extKernelPluginLib, PCCL_EXT_KERNEL_PLUGIN_SYMBOL_V2));
  if (extKernelPlugin.v2 != NULL) {
    setExtKernelCallbacks(extKernelPlugin.v2);
  } else {
    extKernelPlugin.v1 = static_cast<const pcclExtKernel_v1_t*>(
        dlsym(extKernelPluginLib, PCCL_EXT_KERNEL_PLUGIN_SYMBOL_V1));
    if (extKernelPlugin.v1 == NULL) {
      INFO(NCCL_INIT|NCCL_EXT, "ExtKernel/Plugin: No v2 or v1 symbol found. Using default pccl kernel.");
      goto fail;
    }
    setExtKernelCallbacks(extKernelPlugin.v1);
  }

  VERBOSE(NCCL_EXT, "ExtKernel/Plugin: Using extKernel plugin %s (v%d)",
      extKernelPlugin.name, extKernelPlugin.v2 ? 2 : 1);
  comm->extKernel = &extKernelPlugin;
  ++extKernelPluginRefCount;
  extKernelPluginStatus = extKernelPluginLoadSuccess;

exit:
  pthread_mutex_unlock(&extKernelPluginLock);
  return;

fail:
  if (extKernelPluginLib) dlclose(extKernelPluginLib);
  extKernelPluginLib = NULL;
  extKernelPluginStatus = extKernelPluginLoadFailed;
  goto exit;
}

ncclResult_t pcclExtKernelPluginLoad(ncclComm_t comm) {
  comm->extKernel = NULL;
  if (comm->nNodes > 1) {
    INFO(NCCL_EXT, "Skip ext kernel init due to nNodes(%d)>1", comm->nNodes);
    return ncclSuccess;
  }
  if (comm->nRanks != 2 && comm->nRanks != 4 && comm->nRanks != 8 && comm->nRanks != 16 && comm->nRanks != 32) {
    INFO(NCCL_EXT, "Skip ext kernel init due to nRanks(%d) not 2/4/8/16/32", comm->nRanks);
    return ncclSuccess;
  }

  loadExtKernelPlugin(comm);
  const int version = comm->extKernel == NULL ? 0 : (comm->extKernel->v2 ? 2 : 1);
  int versions[NCCL_MAX_LOCAL_RANKS] = {};
  versions[comm->rank] = version;
  ncclResult_t res = bootstrapAllGather(comm->bootstrap, versions, sizeof(versions[0]));
  if (res != ncclSuccess) {
    NCCLCHECK(pcclExtKernelPluginUnload(comm));
    return res;
  }
  for (int peer = 0; peer < comm->nRanks; ++peer) {
    if (versions[peer] != version) {
      INFO(NCCL_INIT|NCCL_EXT, "ExtKernel/Plugin: ABI differs across ranks. Using default pccl kernel.");
      NCCLCHECK(pcclExtKernelPluginUnload(comm));
      break;
    }
  }
  return ncclSuccess;
}

ncclResult_t pcclExtKernelPluginUnload(ncclComm_t comm) {
  if (comm->extKernel == NULL) return ncclSuccess;
  pthread_mutex_lock(&extKernelPluginLock);
  comm->extKernel = NULL;
  if (--extKernelPluginRefCount == 0) {
    VERBOSE(NCCL_EXT, "Closing extKernel: '%s'", extKernelPlugin.name);
    dlclose(extKernelPluginLib);
    extKernelPluginLib = NULL;
    extKernelPlugin = {};
    extKernelPluginStatus = extKernelPluginLoadReady;
  }
  pthread_mutex_unlock(&extKernelPluginLock);
  return ncclSuccess;
}
