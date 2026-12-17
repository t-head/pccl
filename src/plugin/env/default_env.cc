/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <cstdlib>

#include "pccl_env.h"

static pcclResult_t pcclEnvInit(uint8_t major, uint8_t minor, uint8_t patch, const char* suffix,
                                pcclDebugLogger_t logger) {
  (void)major;
  (void)minor;
  (void)patch;
  (void)suffix;
  (void)logger;
  return pcclSuccess;
}

static pcclResult_t pcclEnvFinalize(void) {
  return pcclSuccess;
}

static const char* pcclEnvGetEnv(const char* name) {
  return std::getenv(name);
}

pcclEnv_v2_t pcclIntEnv_v2 = {
  "pcclEnvDefault",
  pcclEnvInit,
  pcclEnvFinalize,
  pcclEnvGetEnv,
};
