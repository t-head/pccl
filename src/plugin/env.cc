/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <string>
#include <strings.h>
#include <unordered_set>

#include "debug.h"
#include "env.h"
#include "param.h"
#include "plugin.h"

struct EnvPlugin {
  pcclResult_t (*finalize)();
  const char* (*getEnv)(const char* name);
  bool internal;
};

static EnvPlugin loadedPlugin;
static std::atomic<const EnvPlugin*> activePlugin{nullptr};
static void* envPluginLibrary = nullptr;

struct EnvPluginLookups {
  std::mutex lifecycle;
  std::shared_timed_mutex callbacks;
  std::mutex valuesMutex;
  std::unordered_set<std::string> values;
};

static EnvPluginLookups& pluginLookups() {
  // Callers may retain returned pointers after the provider has finalized.
  // Keep their copies and the shutdown synchronization alive until process exit.
  alignas(EnvPluginLookups) static unsigned char storage[sizeof(EnvPluginLookups)];
  static auto* lookups = new (storage) EnvPluginLookups;
  return *lookups;
}

static void closeEnvPlugin(void* library) {
  if (ncclClosePluginLib(library, ncclPluginTypeEnv) != ncclSuccess) {
    INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Could not close environment plugin");
  }
}

static void finalizeEnvPlugin() {
  auto& lookups = pluginLookups();
  const EnvPlugin* plugin;
  {
    std::lock_guard<std::mutex> lock(lookups.lifecycle);
    plugin = activePlugin.exchange(nullptr, std::memory_order_acq_rel);
  }
  if (plugin == nullptr) return;
  {
    // Drain callbacks that passed the active check. New lookups use getenv.
    std::unique_lock<std::shared_timed_mutex> drain(lookups.callbacks);
  }
  const pcclResult_t result = plugin->finalize();
  if (result != pcclSuccess) {
    INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Finalization failed (error %d)", result);
  }
  closeEnvPlugin(envPluginLibrary);
}

pcclResult_t pcclEnvPluginInit() {
  const char* selection = std::getenv("PCCL_ENV_PLUGIN");
  void* library = nullptr;
  pcclEnv_t* selected = &pcclIntEnv_v2;
  int version = 2;

  if (selection == nullptr || strcasecmp(selection, "none") != 0) {
    library = ncclOpenEnvPluginLib(selection);
    if (library != nullptr) {
      selected = getPcclEnv_v2(library);
      if (selected == nullptr) {
        selected = getPcclEnv_v1(library);
        version = 1;
      }
      if (selected == nullptr) {
        const char* path = ncclPluginLibPaths[ncclPluginTypeEnv];
        INFO(NCCL_INIT | NCCL_ENV, "External env plugin %s is unsupported",
             path ? path : "loaded library");
        closeEnvPlugin(library);
        library = nullptr;
        selected = &pcclIntEnv_v2;
        version = 2;
      }
    }
  }

  const EnvPlugin plugin = {selected->finalize, selected->getEnv, selected == &pcclIntEnv_v2};
  // Serialize the exit handler with initialization and logging of plugin-owned data.
  std::lock_guard<std::mutex> initialize(pluginLookups().lifecycle);
  if (std::atexit(finalizeEnvPlugin) != 0) {
    INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Could not register finalization (v%d)", version);
    closeEnvPlugin(library);
    return pcclSuccess;
  }

  const pcclResult_t result = selected->init(PCCL_MAJOR, PCCL_MINOR, PCCL_PATCH, PCCL_SUFFIX, ncclDebugLogForPlugin);
  if (result != pcclSuccess) {
    INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Initialization failed (v%d, error %d)", version, result);
    closeEnvPlugin(library);
    // This ABI has no asynchronous completion callback.
    return result == pcclInProgress ? pcclInvalidUsage : result;
  }

  envPluginLibrary = library;
  loadedPlugin = plugin;
  activePlugin.store(&loadedPlugin, std::memory_order_release);
  return pcclSuccess;
}

const char* pcclEnvPluginGetEnv(const char* name, const char** source, std::string* storage, pcclResult_t* result) {
  if (activePlugin.load(std::memory_order_acquire) == nullptr) return pcclGetBootstrapEnv(name, source);

  auto& lookups = pluginLookups();
  std::shared_lock<std::shared_timed_mutex> call(lookups.callbacks);
  const auto* plugin = activePlugin.load(std::memory_order_acquire);
  if (plugin == nullptr) return pcclGetBootstrapEnv(name, source);

  // Both aliases and the result copy belong to one provider, even during exit.
  const char* value = pcclLookupEnv(name, plugin->getEnv, source);
  // The built-in provider returns process-environment strings; no copy is needed.
  if (value == nullptr || plugin->internal) return value;
  try {
    // Parsers can own a consumed value without keeping each historical result.
    if (storage != nullptr) return storage->assign(value).c_str();
    std::lock_guard<std::mutex> lock(lookups.valuesMutex);
    return lookups.values.emplace(value).first->c_str();
  } catch (const std::bad_alloc&) {
    if (source != nullptr) *source = nullptr;
    if (result != nullptr) *result = pcclSystemError;
    return nullptr;
  }
}
