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
#include "net.h"
#include "plugin.h"
#include "pccl_gin.h"
#include "gin/gin_host_proxy.h"

#include <algorithm>
#include <string.h>
#include <dlfcn.h>
#include <mutex>

extern ncclGin_v13_t* getNcclGin_v13(void* lib);
NCCL_PARAM(GinPluginRefCount, "GIN_PLUGIN_REF_COUNT", 0);

#define NCCL_GIN_NUM_INTERNAL_PLUGINS 2
extern int64_t ncclParamGinEnable();

typedef enum ncclGinPluginState {
  ncclGinPluginStateLoadFailed      = -1,       // Plugin library failed to load
  ncclGinPluginStateLoadReady       = 0,        // Plugin library is ready to be loaded
  ncclGinPluginStateInitReady       = 1,        // Plugin library is loaded and ready to be initialized
  ncclGinPluginStateEnabled         = 2,        // Plugin library is loaded and initialized
} ncclGinPluginState_t;

#define MAX_STR_LEN 255
typedef struct ginPluginLib {
  char name[MAX_STR_LEN];                       // Name of the plugin library
  void* dlHandle;                               // Handle to the plugin library
  ncclGin_v13_t* ncclGin;                       // Direct v13 table or common callbacks below
  // v14+ no longer supply v13's proxy callbacks. Keep the common callbacks
  // per library and dispatch the version-specific calls through the native ABI.
  ncclGin_v13_t common;
  const ncclGin_v14_t* v14;
  const ncclGin_v15_t* v15;
  int ncclGinVersion;                           // Version of the nccl gin plugin
  ncclGinPluginState_t ncclGinPluginState;      // State of the nccl gin plugin
  int ncclGinPluginRefCount;                    // Reference count for the nccl gin plugin
  int ginPhysDevs;                              // pcclGin - number of physical devices
} ginPluginLib_t;

static int pluginCount = 0;
static ginPluginLib_t ginPluginLibs[NCCL_GIN_MAX_PLUGINS] = { 0 };
static std::mutex ginPluginMutex;
static std::once_flag initPluginLibsOnceFlag;

bool ncclGinIsBuiltinGdaki(int pluginIndex) {
  return ginPluginLibs[pluginIndex].v15 == &ncclGinIbGdaki;
}

template <typename Plugin>
static void bindGinCallbacks(ginPluginLib_t* lib, const Plugin* api, int version) {
  auto& gin = lib->common;
  gin.name = api->name;
  gin.init = api->init;
  gin.devices = api->devices;
  gin.getProperties = api->getProperties;
  gin.listen = api->listen;
  gin.regMrSym = api->regMrSym;
  gin.regMrSymDmaBuf = api->regMrSymDmaBuf;
  gin.deregMrSym = api->deregMrSym;
  gin.destroyContext = api->destroyContext;
  gin.closeColl = api->closeColl;
  gin.closeListen = api->closeListen;
  gin.ginProgress = api->ginProgress;
  gin.queryLastError = api->queryLastError;
  gin.finalize = api->finalize;
  lib->ncclGin = &gin;
  lib->ncclGinVersion = version;
  INFO(NCCL_INIT|NCCL_NET, "GIN/Plugin: Loaded GIN plugin %s (v%d)", gin.name, version);
}

ncclResult_t ncclGinGetProperties(int pluginIndex, ncclGinProperties_t* props) {
  const auto& lib = ginPluginLibs[pluginIndex];
  *props = {};
  if (lib.v15) return lib.v15->getGinProperties(props);
  if (lib.v14) {
    ncclGinProperties_v14_t legacy = {};
    NCCLCHECK(lib.v14->getGinProperties(&legacy));
    props->supportsStrongSignals = legacy.supportsStrongSignals;
    props->supportsVASignals = legacy.supportsVASignals;
  } else {
    props->supportsStrongSignals = true;
    props->supportsVASignals = true;
  }
  props->barrierOptions = NCCL_GIN_BARRIER_DEFAULT;
  return ncclSuccess;
}

ncclResult_t ncclGinConnectWithAbort(int pluginIndex, ncclGin_v13_t* gin, void* ctx, void* handles[], int nranks,
                                     int rank, void* listenComm, void** collComm, volatile uint32_t* abortFlag) {
  const auto& lib = ginPluginLibs[pluginIndex];
  if (lib.v15) return lib.v15->connect(ctx, handles, nranks, rank, listenComm, collComm, abortFlag);
  if (lib.v14) return lib.v14->connect(ctx, handles, nranks, rank, listenComm, collComm);
  if (lib.ncclGin == &ncclGinIbProxy) {
    return ncclGinProxyConnect_v15(ctx, handles, nranks, rank, listenComm, collComm, abortFlag);
  }
  return gin->connect(ctx, handles, nranks, rank, listenComm, collComm);
}

ncclResult_t ncclGinCreateContext(int pluginIndex, ncclGin_v13_t* gin, void* collComm, ncclGinConfig_v15_t* config,
                                  void** ginCtx, ncclNetDeviceHandle_v11_t** devHandle) {
  const auto& lib = ginPluginLibs[pluginIndex];
  if (lib.v15) return lib.v15->createContext(collComm, config, ginCtx, devHandle);
  if (lib.v14) {
    ncclGinConfig_v14_t legacy = {config->nSignals, config->nCounters, config->nContexts, config->queueDepth,
                                   config->trafficClass, config->backendVersion, /*rankStride=*/1};
    return lib.v14->createContext(collComm, &legacy, ginCtx, devHandle);
  }
  if (lib.ncclGin == &ncclGinIbProxy) {
    return ncclGinProxyCreateContext_v15(collComm, config, ginCtx, devHandle);
  }
  ncclGinConfig_v13_t legacy = {config->nSignals, config->nCounters, config->nContexts, config->queueDepth,
                                config->trafficClass};
  return gin->createContext(collComm, &legacy, ginCtx, devHandle);
}

// Each GIN provider owns a separate dlopen reference, including providers obtained from NET.
static ncclResult_t closeGinLibrary(ginPluginLib_t* pluginLib) {
  if (dlclose(pluginLib->dlHandle) != 0) {
    WARN("GIN/Plugin: failed to unload plugin: %s", dlerror());
    return ncclSystemError;
  }
  pluginLib->dlHandle = nullptr;
  pluginLib->ncclGin = nullptr;
  pluginLib->common = {};
  pluginLib->v14 = nullptr;
  pluginLib->v15 = nullptr;
  return ncclSuccess;
}

static ncclResult_t ncclGinPluginUnload(ginPluginLib_t* pluginLib) {
  if (pluginLib->dlHandle && pluginLib->ncclGinPluginRefCount == 0) {
    INFO(NCCL_DESTROY|NCCL_NET, "Unloading plugin %s", pluginLib->name);
    NCCLCHECK(closeGinLibrary(pluginLib));

    // Reset fields but preserve name, to be reused when reloading
    pluginLib->ncclGinPluginState = ncclGinPluginStateLoadReady;
    pluginLib->ncclGinPluginRefCount = 0;
    pluginLib->ginPhysDevs = 0;
  }
  return ncclSuccess;
}

static ncclResult_t ncclGinPluginLoad(ginPluginLib_t* pluginLib) {
  // Acquire the NET plugin reference only if we reach that candidate.
  if (pluginLib->dlHandle == NULL) {
    pluginLib->dlHandle = pluginLib->name[0] ? ncclOpenGinPluginLib(pluginLib->name)
                                              : ncclGinOpenNetPlugin();
    if (pluginLib->dlHandle == nullptr) goto fail;
    // The same DSO can be named in PCCL_GIN_PLUGIN and also expose NET.
    for (int i = 0; i < pluginCount; i++) {
      auto& other = ginPluginLibs[i];
      if (&other != pluginLib && other.dlHandle == pluginLib->dlHandle) goto fail;
    }
  }

  pluginLib->v15 = static_cast<const ncclGin_v15_t*>(dlsym(pluginLib->dlHandle, "pcclGinPlugin_v15"));
  if (pluginLib->v15) {
    bindGinCallbacks(pluginLib, pluginLib->v15, 15);
  } else {
    pluginLib->v14 = static_cast<const ncclGin_v14_t*>(dlsym(pluginLib->dlHandle, "pcclGinPlugin_v14"));
    if (pluginLib->v14) bindGinCallbacks(pluginLib, pluginLib->v14, 14);
  }
  if (!pluginLib->ncclGin) {
    pluginLib->ncclGinVersion = 13;
    pluginLib->ncclGin = getNcclGin_v13(pluginLib->dlHandle);
  }

  if (!pluginLib->ncclGin || !pluginLib->ncclGin->init) goto fail;
  pluginLib->ncclGinPluginState = ncclGinPluginStateInitReady;

  INFO(NCCL_INIT|NCCL_NET, "Successfully loaded external gin plugin %s",
       pluginLib->ncclGin->name);
exit:
  return ncclSuccess;
fail:
  if (pluginLib->dlHandle) {
    NCCLCHECK(closeGinLibrary(pluginLib));
  }
  pluginLib->ncclGinPluginState = ncclGinPluginStateLoadFailed;
  goto exit;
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
      if (pluginCounter >= NCCL_GIN_MAX_PLUGINS - NCCL_GIN_NUM_INTERNAL_PLUGINS) {
        INFO(NCCL_NET|NCCL_ENV,"PCCL_GIN_PLUGIN list contains more than %d plugins, ignoring the rest",
             NCCL_GIN_MAX_PLUGINS - NCCL_GIN_NUM_INTERNAL_PLUGINS);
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
  if (pluginCounter < NCCL_GIN_MAX_PLUGINS - NCCL_GIN_NUM_INTERNAL_PLUGINS) {
    ginPluginLibs[pluginCounter].ncclGinPluginState = ncclGinPluginStateLoadReady;
    pluginCounter++;
  }

  auto& gdaki = ginPluginLibs[pluginCounter++];
  gdaki.v15 = &ncclGinIbGdaki;
  bindGinCallbacks(&gdaki, gdaki.v15, 15);
  gdaki.ncclGinPluginState = ncclGinPluginStateInitReady;

  // The host proxy uses the transport's v13 operation callbacks. Its built-in
  // connect and context paths also accept the v15 abort flag and peer list.
  auto& proxy = ginPluginLibs[pluginCounter++];
  proxy.ncclGin = &ncclGinIbProxy;
  proxy.ncclGinVersion = 13;
  proxy.ncclGinPluginState = ncclGinPluginStateInitReady;
  pluginCount = pluginCounter;
}

static ncclResult_t releaseBackend(pcclGinBackendState* backend) {
  auto& lib = ginPluginLibs[backend->pluginIndex];
  ncclResult_t ret = ncclSuccess;
  if (backend->ncclGin->finalize) ret = backend->ncclGin->finalize(backend->ginInstance);
  lib.ncclGinPluginRefCount--;
  NCCLCHECKIGNORE(ncclGinPluginUnload(&lib), ret);
  *backend = {};
  return ret;
}

static bool hasBackend(const pcclGinState& state, ncclGinType_t type) {
  for (int i = 0; i < state.numActiveBackends; i++) {
    if (state.backends[i].ginType == type) return true;
  }
  return false;
}

// Adding a second transport must not make a working extension backend depend
// on an unrelated IB adapter. The proxy uses NET ordinals directly.
static bool coversNetDevices(pcclComm* comm, const pcclGinBackendState& backend, int ndevs) {
  int netCount = 0;
  if (comm->ncclNet->devices(&netCount) != ncclSuccess || netCount == 0) return false;
  for (int net = 0; net < netCount; net++) {
    ncclNetProperties_t props = {};
    if (comm->ncclNet->getProperties(net, &props) != ncclSuccess || !props.pciPath) return false;
    bool found = false;
    for (int dev = 0; dev < ndevs; dev++) {
      if (backend.ginType == NCCL_GIN_TYPE_PROXY && dev != net) continue;
      ncclNetProperties_v12_t candidate = {};
      if (backend.ncclGin->getProperties(dev, &candidate) != ncclSuccess) return false;
      if (candidate.guid == props.guid && candidate.port == props.port && candidate.pciPath &&
          strcmp(candidate.pciPath, props.pciPath) == 0) {
        found = true;
        break;
      }
    }
    if (!found) return false;
  }
  return true;
}

static bool hasGinCallbacks(const ginPluginLib_t& lib) {
  const auto* gin = lib.ncclGin;
  if (!gin->getProperties || !gin->listen || !gin->closeListen || !gin->closeColl ||
      !gin->destroyContext || !gin->regMrSym || !gin->deregMrSym) return false;
  if (lib.v15) return lib.v15->getGinProperties && lib.v15->connect && lib.v15->createContext;
  if (lib.v14) return lib.v14->getGinProperties && lib.v14->connect && lib.v14->createContext;
  return gin->connect && gin->createContext;
}

static ncclResult_t probeBackend(pcclComm* comm, int index) {
  auto& state = comm->ginState;
  auto& lib = ginPluginLibs[index];
  if (lib.ncclGinPluginState == ncclGinPluginStateLoadReady) NCCLCHECK(ncclGinPluginLoad(&lib));
  if (lib.ncclGinPluginState < ncclGinPluginStateInitReady) return ncclSuccess;
  pcclGinBackendState backend = {};
  backend.pluginIndex = index;
  backend.ncclGin = lib.ncclGin;
  backend.ginVersion = lib.ncclGinVersion;
  if (backend.ncclGin->init(&backend.ginInstance, comm->commHash, ncclDebugLogForPlugin) != ncclSuccess) {
    return ncclGinPluginUnload(&lib);
  }
  lib.ncclGinPluginRefCount++;
  int ndevs = 0;
  if (!backend.ncclGin->devices || backend.ncclGin->devices(&ndevs) != ncclSuccess || ndevs <= 0) {
    return releaseBackend(&backend);
  }
  if (!hasGinCallbacks(lib) || setLocalGinType(&backend) != ncclSuccess) {
    INFO(NCCL_INIT|NCCL_NET, "GIN/Plugin: Skipping unsupported plugin %s", lib.ncclGin->name);
    return releaseBackend(&backend);
  }

  // v13 proxy plugins are wrapped by PCCL's host proxy. Native external
  // proxy contexts cannot be used with the built-in proxy's device queues.
  if (backend.ginType == NCCL_GIN_TYPE_PROXY &&
      (backend.ginVersion >= 14 || !lib.ncclGin->iput || !lib.ncclGin->iputSignal || !lib.ncclGin->test)) {
    INFO(NCCL_INIT|NCCL_NET, "GIN/Plugin: Skipping incompatible proxy %s v%d", lib.ncclGin->name, backend.ginVersion);
    return releaseBackend(&backend);
  }
  const int64_t requested = ncclParamGinType();
  const bool supported = backend.ginType == NCCL_GIN_TYPE_GDAKI || backend.ginType == NCCL_GIN_TYPE_PROXY ||
                         backend.ginType == PCCLX_GIN_TYPE_EIC || backend.ginType == PCCLX_GIN_TYPE_TROCE;
  if (!supported || (requested != -1 && backend.ginType != requested) ||
      hasBackend(state, backend.ginType)) {
    return releaseBackend(&backend);
  }
  if (index >= pluginCount - NCCL_GIN_NUM_INTERNAL_PLUGINS &&
      (hasBackend(state, PCCLX_GIN_TYPE_TROCE) || hasBackend(state, PCCLX_GIN_TYPE_EIC)) &&
      !coversNetDevices(comm, backend, ndevs)) {
    return releaseBackend(&backend);
  }
  lib.ginPhysDevs = ndevs;
  lib.ncclGinPluginState = ncclGinPluginStateEnabled;
  state.backends[state.numActiveBackends++] = backend;
  INFO(NCCL_INIT|NCCL_NET, "GIN/Plugin: Assigned %s v%d type %d to comm", lib.ncclGin->name,
       backend.ginVersion, backend.ginType);
  return ncclSuccess;
}

ncclResult_t ncclGinInit(struct pcclComm* comm) {
  if (!ncclParamGinEnable()) return ncclSuccess;
  std::call_once(initPluginLibsOnceFlag, initPluginLibsOnceFunc);
  std::lock_guard<std::mutex> lock(ginPluginMutex);
  for (int i = 0; i < pluginCount && comm->ginState.numActiveBackends < NCCL_GIN_MAX_ACTIVE_BACKENDS; i++) {
    if (i >= pluginCount - NCCL_GIN_NUM_INTERNAL_PLUGINS) {
      const auto type = ncclGinIsBuiltinGdaki(i) ? NCCL_GIN_TYPE_GDAKI : NCCL_GIN_TYPE_PROXY;
      if ((ncclParamGinType() != -1 && ncclParamGinType() != type) || hasBackend(comm->ginState, type)) continue;
    }
    NCCLCHECK(probeBackend(comm, i));
  }
  return ncclSuccess;
}

ncclResult_t ncclGinFinalize(struct pcclComm* comm) {
  std::lock_guard<std::mutex> lock(ginPluginMutex);
  auto& state = comm->ginState;
  ncclResult_t ret = ncclSuccess;
  while (state.numActiveBackends > 0) {
    NCCLCHECKIGNORE(releaseBackend(&state.backends[--state.numActiveBackends]), ret);
  }
  return ret;
}

static int backendPriority(ncclGinType_t type) {
  switch (type) {
    case PCCLX_GIN_TYPE_TROCE: return 0;
    case PCCLX_GIN_TYPE_EIC: return 1;
    case NCCL_GIN_TYPE_GDAKI: return 2;
    case NCCL_GIN_TYPE_PROXY: return 3;
    default: return 4;
  }
}

ncclResult_t ncclGinSetDefaultBackend(struct pcclComm* comm, uint64_t globalBitMask) {
  std::lock_guard<std::mutex> lock(ginPluginMutex);
  auto& state = comm->ginState;
  ncclResult_t ret = ncclSuccess;
  int kept = 0;
  for (int i = 0; i < state.numActiveBackends; i++) {
    auto& backend = state.backends[i];
    if ((globalBitMask & (uint64_t{1} << backend.ginType)) == 0) {
      NCCLCHECKIGNORE(releaseBackend(&backend), ret);
    } else {
      if (kept != i) {
        state.backends[kept] = backend;
        backend = {};
      }
      kept++;
    }
  }
  state.numActiveBackends = kept;
  std::sort(state.backends, state.backends + kept, [](const pcclGinBackendState& a, const pcclGinBackendState& b) {
    return backendPriority(a.ginType) < backendPriority(b.ginType);
  });
  return ret;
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
