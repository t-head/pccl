/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <shared_mutex>
#include <strings.h>
#if defined(__ELF__) && defined(__GLIBC__)
#include <link.h>
#endif

#include "checks.h"
#include "debug.h"
#include "env.h"
#include "param.h"
#include "plugin.h"

extern pcclEnv_t* getPcclEnv_v2(void* lib);
extern pcclEnv_t* getPcclEnv_v1(void* lib);
extern pcclEnv_v2_t pcclIntEnv_v2;

static void* envPluginLib = nullptr;
static std::atomic<pcclEnv_t*> envPlugin{nullptr};
static std::mutex lifecycle;
static std::shared_timed_mutex callbacks;

namespace {
thread_local bool inCallback = false;

// exit() does not unwind the callback stack, so exit handlers on this thread
// can recognize an interrupted provider even if they run before our handler.
struct EnvCallbackScope {
  EnvCallbackScope() { inCallback = true; }
  ~EnvCallbackScope() { inCallback = false; }
};
} // namespace

bool pcclEnvPluginInCallback() {
  return inCallback;
}

// Reject a function or truncated table before dereferencing its fields.
// Other loaders can still use the regular symbol and callback checks.
void* pcclEnvPluginSymbol(void* lib, const char* name, size_t size) {
  void* symbol = dlsym(lib, name);
#if defined(__ELF__) && defined(__GLIBC__)
  Dl_info info;
  void* entry = nullptr;
  if (symbol && dladdr1(symbol, &info, &entry, RTLD_DL_SYMENT) && entry) {
    const auto* sym = static_cast<const ElfW(Sym)*>(entry);
    if (ELF64_ST_TYPE(sym->st_info) != STT_OBJECT || sym->st_size < size) return nullptr;
  }
#else
  (void)size;
#endif
  return symbol;
}

static pcclEnv_t* pcclEnvPluginLoad() {
  const char* name = std::getenv("PCCL_ENV_PLUGIN");
  if (name && strcasecmp(name, "none") == 0) return &pcclIntEnv_v2;
  envPluginLib = ncclOpenEnvPluginLib(name);
  if (!envPluginLib) return &pcclIntEnv_v2;

  pcclEnv_t* plugin = getPcclEnv_v2(envPluginLib);
  if (!plugin) plugin = getPcclEnv_v1(envPluginLib);
  if (plugin) return plugin;

  INFO(NCCL_INIT | NCCL_ENV, "External env plugin %s is unsupported", name ? name : "libpccl-env.so");
  ncclClosePluginLib(envPluginLib, ncclPluginTypeEnv);
  envPluginLib = nullptr;
  return &pcclIntEnv_v2;
}

pcclResult_t pcclEnvPluginInit() {
  NCCLCHECK(initEnvFiles());
  EnvCallbackScope scope;
  pcclEnv_t* plugin = pcclEnvPluginLoad();
  // Exit may begin inside init. Publish only after synchronous success.
  std::lock_guard<std::mutex> lock(lifecycle);
  if (std::atexit(pcclEnvPluginFinalize) != 0) {
    ncclClosePluginLib(envPluginLib, ncclPluginTypeEnv);
    envPluginLib = nullptr;
    return pcclSystemError;
  }
  pcclResult_t result = plugin->init(PCCL_MAJOR, PCCL_MINOR, PCCL_PATCH, PCCL_SUFFIX, ncclDebugLogForPlugin);
  if (result != pcclSuccess) {
    INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Initialization failed (error %d)", result);
    ncclClosePluginLib(envPluginLib, ncclPluginTypeEnv);
    envPluginLib = nullptr;
    return result == pcclInProgress ? pcclInvalidUsage : result;
  }
  envPlugin.store(plugin, std::memory_order_release);
  return pcclSuccess;
}

void pcclEnvPluginFinalize() {
  if (inCallback) {
    // A suspended init/getEnv cannot return or release its lock during exit.
    // Detach the provider and leave its code and state to process teardown.
    envPlugin.store(nullptr, std::memory_order_release);
    return;
  }
  pcclEnv_t* plugin;
  {
    std::lock_guard<std::mutex> lock(lifecycle);
    plugin = envPlugin.exchange(nullptr, std::memory_order_acq_rel);
  }
  if (!plugin) return;
  if (plugin != &pcclIntEnv_v2) {
    // Wait for both spellings of any in-flight lookup before unloading.
    std::unique_lock<std::shared_timed_mutex> drain(callbacks);
  }
  pcclResult_t result = plugin->finalize();
  if (result != pcclSuccess)
    INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Finalization failed (error %d)", result);
  ncclClosePluginLib(envPluginLib, ncclPluginTypeEnv);
  envPluginLib = nullptr;
}

const char* pcclEnvPluginGetEnv(const char* name, const char** source) {
  auto* plugin = envPlugin.load(std::memory_order_acquire);
  if (!plugin || plugin == &pcclIntEnv_v2) return pcclLookupEnvWithDualPrefix(name, pcclIntEnv_v2.getEnv, source);
  std::shared_lock<std::shared_timed_mutex> lock(callbacks);
  plugin = envPlugin.load(std::memory_order_acquire);
  if (!plugin) return pcclLookupEnvWithDualPrefix(name, pcclIntEnv_v2.getEnv, source);
  EnvCallbackScope scope;
  return pcclLookupEnvWithDualPrefix(name, plugin->getEnv, source);
}
