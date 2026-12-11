/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#if defined(__ELF__) && defined(__GLIBC__)
#include <link.h>
#endif
#include <mutex>
#include <new>
#include <shared_mutex>
#include <string>
#include <strings.h>
#include <unordered_set>

#include "debug.h"
#include "pccl_env.h"
#include "plugin.h"

struct EnvPlugin {
  pcclResult_t (*finalize)();
  const char* (*getEnv)(const char* name);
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

template <typename Plugin>
static const Plugin* findPlugin(void* library, const char* symbol) {
#if defined(__ELF__) && defined(__GLIBC__)
  const auto* plugin = static_cast<const Plugin*>(dlsym(library, symbol));
  Dl_info info;
  void* entry = nullptr;
  if (plugin == nullptr || dladdr1(plugin, &info, &entry, RTLD_DL_SYMENT) == 0 || entry == nullptr) return nullptr;
  const auto* elfSymbol = static_cast<const ElfW(Sym)*>(entry);
  if (ELF64_ST_TYPE(elfSymbol->st_info) != STT_OBJECT || elfSymbol->st_size < sizeof(Plugin)) return nullptr;
  return (plugin->name && plugin->init && plugin->finalize && plugin->getEnv) ? plugin : nullptr;
#else
  // Without object metadata, the export cannot be read safely as a callback table.
  (void)library;
  (void)symbol;
  return nullptr;
#endif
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

void pcclEnvPluginInit() {
  const char* selection = std::getenv("PCCL_ENV_PLUGIN");
  if (selection && strcasecmp(selection, "none") == 0) return;

  void* library = ncclOpenEnvPluginLib(selection);
  if (library == nullptr) return;

  const auto* v2 = findPlugin<pcclEnv_v2_t>(library, "pcclEnvPlugin_v2");
  const auto* v1 = v2 ? nullptr : findPlugin<pcclEnv_v1_t>(library, "pcclEnvPlugin_v1");
  if (v2 == nullptr && v1 == nullptr) {
    const char* path = ncclPluginLibPaths[ncclPluginTypeEnv];
    INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: No supported environment plugin interface in %s",
         path ? path : "loaded library");
    closeEnvPlugin(library);
    return;
  }

  const EnvPlugin plugin = v2 ? EnvPlugin{v2->finalize, v2->getEnv} : EnvPlugin{v1->finalize, v1->getEnv};
  const int version = v2 ? 2 : 1;
  // Serialize the exit handler with initialization and logging of plugin-owned data.
  std::lock_guard<std::mutex> initialize(pluginLookups().lifecycle);
  if (std::atexit(finalizeEnvPlugin) != 0) {
    INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Could not register finalization (v%d)", version);
    closeEnvPlugin(library);
    return;
  }

  const pcclResult_t result = v2 ? v2->init(PCCL_MAJOR, PCCL_MINOR, PCCL_PATCH, PCCL_SUFFIX, ncclDebugLogForPlugin)
                                : v1->init(PCCL_MAJOR, PCCL_MINOR, PCCL_PATCH, PCCL_SUFFIX);
  if (result != pcclSuccess) {
    INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Initialization failed (v%d, error %d), using the process environment",
         version, result);
    closeEnvPlugin(library);
    return;
  }

  envPluginLibrary = library;
  loadedPlugin = plugin;
  activePlugin.store(&loadedPlugin, std::memory_order_release);
  INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Using %s (v%d)", v2 ? v2->name : v1->name, version);
}

const char* pcclEnvPluginGetEnv(const char* name, std::string* storage, pcclResult_t* result) {
  if (activePlugin.load(std::memory_order_acquire) == nullptr) return std::getenv(name);

  auto& lookups = pluginLookups();
  std::shared_lock<std::shared_timed_mutex> call(lookups.callbacks);
  const auto* plugin = activePlugin.load(std::memory_order_acquire);
  if (plugin == nullptr) return std::getenv(name);

  const char* value = plugin->getEnv(name);
  if (value == nullptr) return nullptr;
  try {
    // Parsers can own a consumed value without keeping each historical result.
    if (storage != nullptr) return storage->assign(value).c_str();
    std::lock_guard<std::mutex> lock(lookups.valuesMutex);
    return lookups.values.emplace(value).first->c_str();
  } catch (const std::bad_alloc&) {
    if (result != nullptr) *result = pcclSystemError;
    return nullptr;
  }
}
