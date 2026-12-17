/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_PARAM_H_
#define NCCL_PARAM_H_

#include <stdint.h>
#include <string>
#include "pccl.h"

const char* userHomeDir();
pcclResult_t setEnvFile(const char* fileName);
pcclResult_t initEnv();
pcclResult_t initEnvFiles();
const char *ncclGetEnv(const char *name);
const char* pcclGetEnvWithDualPrefix(const char* name);
const char* pcclGetEnvWithDualPrefix(const char* name, const char** source, std::string* storage = nullptr);
pcclResult_t pcclGetEnvValue(const char* name, std::string& storage, bool* found);
const char* pcclGetBootstrapEnv(const char* name, const char** source = nullptr);
const char* pcclLookupEnv(const char* name, const char* (*getValue)(const char*), const char** source);

int64_t ncclLoadParam(char const* env, int64_t deftVal, int64_t uninitialized, int64_t* cache, int8_t* noCache);

#define NCCL_PARAM(name, env, deftVal) \
  int64_t ncclParam##name() { \
    constexpr int64_t uninitialized = INT64_MIN; \
    static int8_t noCache = /*uninitialized*/ -1; \
    static_assert(deftVal != uninitialized, "default value cannot be the uninitialized value."); \
    static int64_t cache = uninitialized; \
    if (__builtin_expect(__atomic_load_n(&cache, __ATOMIC_RELAXED) == uninitialized, false)) { \
      return ncclLoadParam("PCCL_" env, deftVal, uninitialized, &cache, &noCache); \
    } \
    return cache; \
  }

#define PCCL_PARAM(name, env, deftVal) \
  int64_t pcclParam##name() { \
    constexpr int64_t uninitialized = INT64_MIN; \
    static int8_t noCache = /*uninitialized*/ -1; \
    static_assert(deftVal != uninitialized, "default value cannot be the uninitialized value."); \
    static int64_t cache = uninitialized; \
    if (__builtin_expect(__atomic_load_n(&cache, __ATOMIC_RELAXED) == uninitialized, false)) { \
      return ncclLoadParam("PCCL_" env, deftVal, uninitialized, &cache, &noCache); \
    } \
    return cache; \
  }

#endif
