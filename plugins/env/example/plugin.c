/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <stdlib.h>
#include <string.h>

#include "pccl_env.h"

static pcclResult_t init(uint8_t major, uint8_t minor, uint8_t patch, const char* suffix, pcclDebugLogger_t logger) {
  logger(PCCL_LOG_INFO, PCCL_ENV, __FILE__, __LINE__, "ENV/Plugin: example initialized for PCCL %u.%u.%u%s",
         (unsigned)major, (unsigned)minor, (unsigned)patch, suffix);
  return pcclSuccess;
}

static pcclResult_t finalize(void) {
  return pcclSuccess;
}

static const char* getEnv(const char* name) {
  if (strcmp(name, "PCCL_SOCKET_IFNAME") == 0) {
    const char* iface = getenv("PCCL_ENV_EXAMPLE_SOCKET_IFNAME");
    if (iface) return iface;
  }
  return getenv(name);
}

const pcclEnv_v2_t pcclEnvPlugin_v2 = {"example", init, finalize, getEnv};
