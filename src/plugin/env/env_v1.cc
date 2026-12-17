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

#include "checks.h"
#include "debug.h"
#include "env.h"

static pcclEnv_v1_t* pcclEnv_v1;
static pcclEnv_t pcclEnv;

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

static pcclResult_t pcclEnvInit(uint8_t major, uint8_t minor, uint8_t patch, const char* suffix,
                                pcclDebugLogger_t logger) {
  (void)logger;
  NCCLCHECK(pcclEnv_v1->init(major, minor, patch, suffix));
  return pcclSuccess;
}

pcclEnv_t* getPcclEnv_v1(void* library) {
  pcclEnv_v1 = static_cast<pcclEnv_v1_t*>(dlsym(library, "pcclEnvPlugin_v1"));
  if (!validEnvObject(pcclEnv_v1, sizeof(*pcclEnv_v1)) || pcclEnv_v1->name == nullptr ||
      pcclEnv_v1->init == nullptr || pcclEnv_v1->finalize == nullptr || pcclEnv_v1->getEnv == nullptr) {
    return nullptr;
  }
  pcclEnv.name = pcclEnv_v1->name;
  pcclEnv.init = pcclEnvInit;
  pcclEnv.finalize = pcclEnv_v1->finalize;
  pcclEnv.getEnv = pcclEnv_v1->getEnv;
  INFO(NCCL_INIT | NCCL_ENV, "ENV/Plugin: Using %s (v1)", pcclEnv_v1->name);
  return &pcclEnv;
}
