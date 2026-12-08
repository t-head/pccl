/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "pccl_env.h"

static pcclDebugLogger_t logFunction = NULL;

/**
 * Initialize the environment plugin
 *
 * This function is called by PCCL during initialization to set up the plugin.
 * It receives PCCL version information and a logging function for debug output.
 */
static pcclResult_t pcclEnvInit(uint8_t pcclMajor, uint8_t pcclMinor, uint8_t pcclPatch, const char* suffix, pcclDebugLogger_t logFn) {
  logFunction = logFn;
  if (logFunction) {
    logFunction(PCCL_LOG_INFO, PCCL_ENV, __FILE__, __LINE__,
                "ENV/Plugin: pcclEnvExample initialized for PCCL %d.%d.%d%s",
                pcclMajor, pcclMinor, pcclPatch, suffix ? suffix : "");
  }
  return pcclSuccess;
}

/**
 * Finalize the environment plugin
 *
 * This function is called by PCCL during finalization to clean up plugin resources.
 */
static pcclResult_t pcclEnvFinalize(void) {
  logFunction = NULL;
  return pcclSuccess;
}

/**
 * Get environment variable value
 *
 * This function is called by PCCL whenever it needs to retrieve an environment variable.
 * It delegates to the system getenv function and provides optional logging.
 *
 * @param name The name of the environment variable to retrieve
 * @return Pointer to the environment variable value string, or NULL if not found
 */
static const char* pcclEnvGetEnv(const char* name) {
  return getenv(name);
}

/**
 * Export the plugin structure
 *
 * This structure must be exported with the correct symbol name for PCCL to find it.
 * The symbol name must match the pcclEnvPlugin_v2 declaration in pccl_env.h.
 */
const pcclEnv_v2_t pcclEnvPlugin_v2 = {
  .name = "pcclEnvExample",
  .init = pcclEnvInit,
  .finalize = pcclEnvFinalize,
  .getEnv = pcclEnvGetEnv,
};
