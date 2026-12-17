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

#include <dlfcn.h>
#if defined(__ELF__) && defined(__GLIBC__)
#include <link.h>
#endif

#include "debug.h"
#include "env.h"

static bool validEnvObject(const void* symbol, size_t size) {
#if defined(__ELF__) && defined(__GLIBC__)
  Dl_info info;
  void* entry = nullptr;
  if (symbol == nullptr || dladdr1(symbol, &info, &entry, RTLD_DL_SYMENT) == 0 || entry == nullptr) return false;
  const auto* elfSymbol = static_cast<const ElfW(Sym)*>(entry);
  return ELF64_ST_TYPE(elfSymbol->st_info) == STT_OBJECT && elfSymbol->st_size >= size;
#else
  (void)symbol;
  (void)size;
  return false;
#endif
}

pcclEnv_t* getPcclEnv_v2(void* library) {
  auto* plugin = static_cast<pcclEnv_v2_t*>(dlsym(library, "pcclEnvPlugin_v2"));
  if (!validEnvObject(plugin, sizeof(*plugin)) || plugin->name == nullptr || plugin->init == nullptr ||
      plugin->finalize == nullptr || plugin->getEnv == nullptr) {
    return nullptr;
  }
  INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Using %s (v2)", plugin->name);
  return plugin;
}
