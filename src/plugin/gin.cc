/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "gin.h"
#include "bootstrap.h"
#include "checks.h"
#include "plugin.h"
#include "pccl_gin.h"

#include <string.h>
#include <errno.h>
#include <mutex>

typedef ncclGin_t* getNcclGin_t(void* ginPluginLib);

extern getNcclGin_t getNcclGin_v13;
extern getNcclGin_t getNcclGin_v11;
extern getNcclGin_t getNcclGin_v12;
extern getNcclGin_t getNcclGin_v13;
extern getNcclGin_t getNcclRma_v13;
NCCL_PARAM(GinPluginRefCount, "GIN_PLUGIN_REF_COUNT", 0);
#define NCCL_GIN_VERSION_COUNT 3
int ncclGinVersion[NCCL_GIN_VERSION_COUNT] = {13, 12, 11};
getNcclGin_t* getNcclGin[NCCL_GIN_VERSION_COUNT] = {getNcclGin_v13, getNcclGin_v12, getNcclGin_v11};
getNcclGin_t* getNcclRma[NCCL_GIN_VERSION_COUNT] = {getNcclRma_v13, getNcclGin_v12, getNcclGin_v11};

#define NCCL_GIN_NUM_INTERNAL_PLUGINS 1

typedef enum ncclGinPluginState {
  ncclGinPluginStateDisabled        = -2,       // Plugin library failed to initialize
  ncclGinPluginStateLoadFailed      = -1,       // Plugin library failed to load
  ncclGinPluginStateLoadReady       = 0,        // Plugin library is ready to be loaded
  ncclGinPluginStateInitReady       = 1,        // Plugin library is loaded and ready to be initialized
  ncclGinPluginStateEnabled         = 2,        // Plugin library is loaded and initialized
} ncclGinPluginState_t;

#define MAX_STR_LEN 255
typedef struct ginPluginLib {
  char name[MAX_STR_LEN];                       // Name of the plugin library
  void* dlHandle;                               // Handle to the plugin library
  ncclGin_t* ncclGin;                           // Pointer to the ncclGin_t structure
  int ncclGinVersion;                           // Version of the nccl gin plugin
  ncclGinPluginState_t ncclGinPluginState;      // State of the nccl gin plugin
  ncclGin_t* ncclRma;                           // Pointer to the ncclGin_t structure for RMA
  ncclGinPluginState_t ncclRmaPluginState;      // State of the nccl gin rma plugin
  int ncclGinPluginRefCount;                    // Reference count for the nccl gin plugin
  int ginPhysDevs;                              // pcclGin - number of physical devices
} ginPluginLib_t;

static int pluginCount = 0;
static ginPluginLib_t ginPluginLibs[NCCL_GIN_MAX_PLUGINS] = { 0 };
static std::mutex ginPluginMutex;
static std::once_flag initPluginLibsOnceFlag;

static ncclResult_t ncclGinPluginUnload(ginPluginLib_t* pluginLib) {
  if (pluginLib->dlHandle && pluginLib->ncclGinPluginRefCount == 0) {
    INFO(NCCL_DESTROY|NCCL_NET, "Unloading plugin %s", pluginLib->name);
    NCCLCHECK(ncclClosePluginLib(pluginLib->dlHandle, ncclPluginTypeGin));

    // Reset fields but preserve name, to be reused when reloading
    pluginLib->dlHandle = NULL;
    pluginLib->ncclGin = NULL;
    pluginLib->ncclGinPluginState = ncclGinPluginStateLoadReady;
    pluginLib->ncclRma = NULL;
    pluginLib->ncclRmaPluginState = ncclGinPluginStateLoadReady;
    pluginLib->ncclGinPluginRefCount = 0;
    pluginLib->ginPhysDevs = 0;
  }
  return ncclSuccess;
}

static ncclResult_t ncclGinPluginUnloadUnused(ginPluginLib_t* pluginLib) {
  ncclGinPluginState_t ginState = pluginLib->ncclGinPluginState;
  ncclGinPluginState_t rmaState = pluginLib->ncclRmaPluginState;
  NCCLCHECK(ncclGinPluginUnload(pluginLib));
  if (ginState < ncclGinPluginStateLoadReady) pluginLib->ncclGinPluginState = ginState;
  if (rmaState < ncclGinPluginStateLoadReady) pluginLib->ncclRmaPluginState = rmaState;
  return ncclSuccess;
}

static ncclResult_t ncclGinPluginLoad(ginPluginLib_t* pluginLib) {
  bool ginDisabled = pluginLib->ncclGinPluginState == ncclGinPluginStateDisabled;
  // Open library. NET plugin dlHandle should be already set.
  if (pluginLib->dlHandle == NULL) {
    pluginLib->dlHandle = ncclOpenGinPluginLib(pluginLib->name);
    if (pluginLib->dlHandle == nullptr) goto fail;
  }

  // Keep a dedicated RMA plugin while probing older GIN versions.
  pluginLib->ncclGinVersion = 0;
  pluginLib->ncclRma = nullptr;
  for (int i = 0; i < NCCL_GIN_VERSION_COUNT; i++) {
    bool legacyInUse = false;
    if (ncclGinVersion[i] < 13) {
      for (int p = 0; p < pluginCount; p++) {
        if (&ginPluginLibs[p] != pluginLib && ginPluginLibs[p].dlHandle != nullptr &&
            ginPluginLibs[p].ncclGinVersion == ncclGinVersion[i] && ginPluginLibs[p].ncclGin != nullptr) {
          legacyInUse = true;
          break;
        }
      }
    }
    if (legacyInUse) continue;
    pluginLib->ncclGin = getNcclGin[i](pluginLib->dlHandle);
    if (pluginLib->ncclRma == nullptr) {
      // Before v13, RMA shares the GIN shim.
      pluginLib->ncclRma = ncclGinVersion[i] < 13 ? pluginLib->ncclGin : getNcclRma[i](pluginLib->dlHandle);
    }
    if (pluginLib->ncclGin) {
      pluginLib->ncclGinVersion = ncclGinVersion[i];
      break;
    }
  }

  if (ginDisabled)
    pluginLib->ncclGinPluginState = ncclGinPluginStateDisabled;
  else if (pluginLib->ncclGin == nullptr)
    pluginLib->ncclGinPluginState = ncclGinPluginStateLoadFailed;
  else
    pluginLib->ncclGinPluginState = ncclGinPluginStateInitReady;
  pluginLib->ncclRmaPluginState = pluginLib->ncclRma ? ncclGinPluginStateInitReady : ncclGinPluginStateLoadFailed;

  INFO(NCCL_INIT|NCCL_NET, "Successfully loaded external gin plugin %s",
       (ncclPluginLibPaths[ncclPluginTypeGin] ? ncclPluginLibPaths[ncclPluginTypeGin] : pluginLib->name));
exit:
  return ncclSuccess;
fail:
  if (pluginLib->dlHandle) {
    NCCLCHECK(ncclClosePluginLib(pluginLib->dlHandle, ncclPluginTypeGin));
  }
  pluginLib->dlHandle = nullptr;
  pluginLib->ncclGinPluginState = ncclGinPluginStateLoadFailed;
  pluginLib->ncclRmaPluginState = ncclGinPluginStateLoadFailed;
  goto exit;
}

static ncclResult_t ncclGinPluginInit(struct pcclComm* comm, ginPluginLib_t* pluginLib) {
  int ndev;
  // Init must be called for each new comm to set the right context
  if (pluginLib->ncclGinPluginState >= ncclGinPluginStateInitReady && pluginLib->ncclGin) {
    if (pluginLib->ncclGin->init(&comm->ginContext, comm->commHash, ncclDebugLogForPlugin) != ncclSuccess) {
      pluginLib->ncclGinPluginState = ncclGinPluginStateDisabled;
      comm->ginContext = nullptr;
    }
  }
  if (pluginLib->ncclGinPluginState == ncclGinPluginStateInitReady && pluginLib->ncclGin) {
    if (pluginLib->ncclGin->devices(&ndev) != ncclSuccess || ndev <= 0) {
      pluginLib->ncclGinPluginState = ncclGinPluginStateDisabled;
      NCCLCHECK(pluginLib->ncclGin->finalize(comm->ginContext));
      comm->ginContext = nullptr;
    }
    else {
      pluginLib->ginPhysDevs = ndev;
      pluginLib->ncclGinPluginState = ncclGinPluginStateEnabled;
    }
  }

  return ncclSuccess;
}

static ncclResult_t ncclRmaPluginInit(struct pcclComm* comm, ginPluginLib_t* pluginLib, bool* usable) {
  *usable = false;
  if (pluginLib->ncclRmaPluginState < ncclGinPluginStateInitReady || !pluginLib->ncclRma) return ncclSuccess;
  // Keep probe failures local to this communicator so later communicators can retry.
  if (pluginLib->ncclRma->init(&comm->rmaGinContext, comm->commHash, ncclDebugLogForPlugin) != ncclSuccess) {
    comm->rmaGinContext = nullptr;
    return ncclSuccess;
  }

  int ndev = 0;
  ncclNetProperties_v12_t props = {};
  if (pluginLib->ncclRma->devices(&ndev) != ncclSuccess || ndev <= 0 ||
      pluginLib->ncclRma->getProperties(0, &props) != ncclSuccess ||
      props.netDeviceType != NCCL_NET_DEVICE_GIN_PROXY) {
    void* context = comm->rmaGinContext;
    comm->rmaGinContext = nullptr;
    return pluginLib->ncclRma->finalize(context);
  }
  pluginLib->ncclRmaPluginState = ncclGinPluginStateEnabled;
  *usable = true;
  return ncclSuccess;
}

static ncclResult_t ncclGinPluginAssignToComm(struct pcclComm* comm, int pluginIndex, bool* isAssigned) {
  *isAssigned = false;

  if (ginPluginLibs[pluginIndex].ncclGinPluginState >= ncclGinPluginStateEnabled) {
    INFO(NCCL_INIT|NCCL_NET, "Assigned GIN plugin %s to comm", ginPluginLibs[pluginIndex].ncclGin->name);
    comm->sharedRes->ginState.ncclGin = ginPluginLibs[pluginIndex].ncclGin;
    comm->sharedRes->ginState.ginVersion = ginPluginLibs[pluginIndex].ncclGinVersion;
    comm->ginPluginIndex = pluginIndex;
    ginPluginLibs[pluginIndex].ncclGinPluginRefCount++;
    NCCLCHECK(setLocalGinType(comm));
    *isAssigned = true;
  }
  return ncclSuccess;
}

static ncclResult_t ncclGinPluginDisableOtherExternal(int pluginIndex) {
  // Only if an external plugin is enabled, disable other external plugins
  if (pluginIndex >= (pluginCount - NCCL_GIN_NUM_INTERNAL_PLUGINS)) return ncclSuccess;
  char names[MAX_STR_LEN*(NCCL_GIN_MAX_PLUGINS - NCCL_GIN_NUM_INTERNAL_PLUGINS)] = { 0 };
  for (int i = 0; i < (pluginCount - NCCL_GIN_NUM_INTERNAL_PLUGINS); i++) {
    if (i != pluginIndex) {
      // Append all disabled plugin names to a string
      snprintf(names+strlen(names), sizeof(names)-strlen(names), (strlen(names) == 0) ? "%s" : ", %s", ginPluginLibs[i].name);
      ginPluginLibs[i].ncclGinPluginState = ncclGinPluginStateDisabled;
    }
  }
  if(strlen(names) > 0) {
    INFO(NCCL_INIT|NCCL_NET, "Disabling external plugins: %s", names);
  }
  return ncclSuccess;
}

static void initPluginLibsOnceFunc() {
  char* ginPluginName = nullptr;
  const char* defaultGinPlugins[] = {"libpccl-gin.so", "libpccl-gin-troce.so", "libpccl-gin-eic.so"};
  const char* envGinPlugin = nullptr;
  char* envGinPluginList = nullptr;
  char* savePtr = nullptr;
  int pluginCounter = 0;

  memset(ginPluginLibs, 0, NCCL_GIN_MAX_PLUGINS * sizeof(ginPluginLib_t));
  envGinPlugin = ncclGetEnv("PCCL_GIN_PLUGIN");
  if (envGinPlugin) {
    INFO(NCCL_ENV|NCCL_NET, "PCCL_GIN_PLUGIN set by environment to %s", envGinPlugin);
    if (strcasecmp(envGinPlugin, "none") == 0)
      envGinPlugin = "";
    envGinPluginList = strdup(envGinPlugin);
    // Iterate over list until the list is empty
    ginPluginName = strtok_r(envGinPluginList, ",", &savePtr);
    while(ginPluginName) {
      // So, we can have at most( NCCL_GIN_MAX_PLUGINS - (NCCL_GIN_NUM_INTERNAL_PLUGINS)) in the PCCL_GIN_PLUGIN list
      if (pluginCounter >= (NCCL_GIN_MAX_PLUGINS - (NCCL_GIN_NUM_INTERNAL_PLUGINS))) {
        INFO(NCCL_NET|NCCL_ENV,"PCCL_GIN_PLUGIN list contains more than %d plugins, ignoring the rest", (NCCL_GIN_MAX_PLUGINS - (NCCL_GIN_NUM_INTERNAL_PLUGINS + 1)));
        break;
      }
      // need to leave space for the name + "\n"
      if ((strlen(ginPluginName)+1) <= MAX_STR_LEN) {
        ginPluginLibs[pluginCounter].ncclGinPluginState = ncclGinPluginStateLoadReady;
        ginPluginLibs[pluginCounter].ncclGinPluginRefCount = ncclParamGinPluginRefCount();
        strcpy(ginPluginLibs[pluginCounter].name, ginPluginName);
        pluginCounter++;
      } else {
        INFO(NCCL_NET|NCCL_ENV,"PCCL_GIN_PLUGIN list contains a plugin name %s longer than %d characters, ignoring it.", ginPluginName, MAX_STR_LEN);
      }
      ginPluginName = strtok_r(nullptr, ",", &savePtr);
    }
    if (envGinPluginList) free(envGinPluginList);
  } else {
    // Add default gin plugins
    for (const char* name : defaultGinPlugins) {
      ginPluginLibs[pluginCounter].ncclGinPluginState = ncclGinPluginStateLoadReady;
      ginPluginLibs[pluginCounter].ncclGinPluginRefCount = ncclParamGinPluginRefCount();
      strcpy(ginPluginLibs[pluginCounter++].name, name);
    }
  }

  // Also check if the NET plugin has GIN support
  if (pluginCounter < NCCL_GIN_MAX_PLUGINS - NCCL_GIN_NUM_INTERNAL_PLUGINS &&
      (ginPluginLibs[pluginCounter].dlHandle = ncclGetNetPluginLib(ncclPluginTypeGin)) != NULL) {
    ginPluginLibs[pluginCounter].ncclGinPluginState = ncclGinPluginStateLoadReady;
    if (ncclPluginLibPaths[ncclPluginTypeGin]) {
      snprintf(ginPluginLibs[pluginCounter].name, MAX_STR_LEN, "%s", ncclPluginLibPaths[ncclPluginTypeGin]);
    }
    pluginCounter++;
  }

  // Add internal ib plugin
  ginPluginLibs[pluginCounter].ncclGin = &ncclGinIb;
  ginPluginLibs[pluginCounter].ncclGinPluginState = ncclGinPluginStateInitReady;
  ginPluginLibs[pluginCounter].ncclGinVersion = ncclGinVersion[0];
  ginPluginLibs[pluginCounter].ncclRma = &ncclGinIbProxy;
  ginPluginLibs[pluginCounter].ncclRmaPluginState = ncclGinPluginStateInitReady;
  pluginCounter++;

  pluginCount = pluginCounter;
}

static ncclResult_t ncclGinPluginFinalize(int* pluginIndex, void** context, bool rma) {
  int index = *pluginIndex;
  if (index < 0 || index >= pluginCount) return ncclSuccess;
  ginPluginLib_t* pluginLib = &ginPluginLibs[index];
  ncclGin_t* plugin = rma ? pluginLib->ncclRma : pluginLib->ncclGin;
  NCCLCHECK(plugin->finalize(*context));
  *context = nullptr;
  *pluginIndex = -1;
  pluginLib->ncclGinPluginRefCount--;
  if (index < (pluginCount - NCCL_GIN_NUM_INTERNAL_PLUGINS)) {
    NCCLCHECK(ncclGinPluginUnload(pluginLib));
  }
  return ncclSuccess;
}

ncclResult_t ncclGinInit(struct pcclComm* comm) {
  bool ncclGinPluginInitialized = false;
  comm->ginPluginIndex = -1;
  comm->rmaPluginIndex = -1;
  std::call_once(initPluginLibsOnceFlag, initPluginLibsOnceFunc);
  std::lock_guard<std::mutex> lock(ginPluginMutex);
  for (int pluginIndex = 0; pluginIndex < pluginCount; pluginIndex++) {
    if (pluginIndex < (pluginCount - NCCL_GIN_NUM_INTERNAL_PLUGINS) && ginPluginLibs[pluginIndex].ncclGinPluginState == ncclGinPluginStateLoadReady) {
      NCCLCHECK(ncclGinPluginLoad(&ginPluginLibs[pluginIndex]));
    }
    if (ginPluginLibs[pluginIndex].ncclGinPluginState >= ncclGinPluginStateInitReady) {
      // plugin init must be done by all comms to setup the context, therefore we use ">="
      NCCLCHECK(ncclGinPluginInit(comm, &ginPluginLibs[pluginIndex]));
      if (ginPluginLibs[pluginIndex].ncclGinPluginState == ncclGinPluginStateEnabled) {
        bool isAssigned = false;
        NCCLCHECK(ncclGinPluginAssignToComm(comm, pluginIndex, &isAssigned));
        if (isAssigned) {
          ncclGinPluginInitialized = true;
          break;
        } else {
          NCCLCHECK(ncclGinPluginFinalize(&comm->ginPluginIndex, &comm->ginContext, false));
        }
      }
    }
    ginPluginLib_t* pluginLib = &ginPluginLibs[pluginIndex];
    if (pluginLib->ncclGinVersion < 13 && pluginLib->ncclGinPluginState == ncclGinPluginStateDisabled) {
      NCCLCHECK(ncclGinPluginUnloadUnused(pluginLib));
    }
  }
  if (!ncclGinPluginInitialized) INFO(NCCL_INIT|NCCL_NET, "Failed to initialize any GIN plugin");

  for (int pluginIndex = 0; pluginIndex < pluginCount; pluginIndex++) {
    ginPluginLib_t* pluginLib = &ginPluginLibs[pluginIndex];
    if (pluginIndex < (pluginCount - NCCL_GIN_NUM_INTERNAL_PLUGINS) &&
        pluginLib->ncclRmaPluginState == ncclGinPluginStateLoadReady) {
      NCCLCHECK(ncclGinPluginLoad(pluginLib));
    }
    if (pluginLib->ncclRmaPluginState >= ncclGinPluginStateInitReady) {
      bool usable = false;
      NCCLCHECK(ncclRmaPluginInit(comm, pluginLib, &usable));
      if (usable) {
        INFO(NCCL_INIT|NCCL_NET, "Assigned RMA plugin %s to comm", pluginLib->ncclRma->name);
        comm->rmaState.rmaProxyState.ncclGin = pluginLib->ncclRma;
        comm->rmaPluginIndex = pluginIndex;
        pluginLib->ncclGinPluginRefCount++;
        break;
      }
    }
    if (pluginLib->ncclGinVersion < 13) NCCLCHECK(ncclGinPluginUnloadUnused(pluginLib));
  }
  if (comm->rmaPluginIndex < 0) INFO(NCCL_INIT|NCCL_NET, "Failed to initialize any RMA plugin");
  for (int pluginIndex = 0; pluginIndex < (pluginCount - NCCL_GIN_NUM_INTERNAL_PLUGINS); pluginIndex++) {
    NCCLCHECK(ncclGinPluginUnloadUnused(&ginPluginLibs[pluginIndex]));
  }
  if (ncclGinPluginInitialized) NCCLCHECK(ncclGinPluginDisableOtherExternal(comm->ginPluginIndex));
  return ncclSuccess;
}

ncclResult_t ncclGinInitFromParent(struct pcclComm* comm, struct pcclComm* parent) {
  comm->ginContext = parent->ginContext;
  comm->rmaGinContext = parent->rmaGinContext;
  comm->ginPluginIndex = parent->ginPluginIndex;
  comm->rmaPluginIndex = parent->rmaPluginIndex;
  comm->rmaState.rmaProxyState.ncclGin = parent->rmaState.rmaProxyState.ncclGin;
  return ncclSuccess;
}

ncclResult_t ncclGinFinalize(struct pcclComm* comm) {
  std::lock_guard<std::mutex> lock(ginPluginMutex);
  NCCLCHECK(ncclGinPluginFinalize(&comm->rmaPluginIndex, &comm->rmaGinContext, true));
  NCCLCHECK(ncclGinPluginFinalize(&comm->ginPluginIndex, &comm->ginContext, false));
  return ncclSuccess;
}

ncclResult_t ncclGinGetDevCount(int ginPluginIndex, int* nPhysDevs, int* nVirtDevs) {
  if (ginPluginLibs[ginPluginIndex].ncclGinPluginState != ncclGinPluginStateEnabled ||
     ginPluginLibs[ginPluginIndex].ginPhysDevs == 0) goto fail;
  // lock not needed as it's called within a lock already in ncclTopoGetSystem
  *nPhysDevs = ginPluginLibs[ginPluginIndex].ginPhysDevs;
  return ncclSuccess;
fail:
  WARN("%s: trying to access the number of devices of an uninitialized ginPlugin[%d]", __func__, ginPluginIndex);
  return ncclInternalError;
}
