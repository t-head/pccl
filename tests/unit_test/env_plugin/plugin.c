/* SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "pccl.h"
#include "pccl/env.h"

#ifdef TEST_SHUTDOWN
static const char retainedValue[] = "retained";
#endif
#ifdef TEST_NUMERIC
static char numericValues[4096][32];
static int nextNumericValue;
#endif

static void record(const char* operation) {
  FILE* trace = fopen(getenv("ENV_TEST_TRACE"), "a");
  assert(trace);
  fprintf(trace, "%s\n", operation);
  assert(fclose(trace) == 0);
}

static void checkVersion(uint8_t major, uint8_t minor, uint8_t patch, const char* suffix) {
  assert(major == PCCL_MAJOR && minor == PCCL_MINOR && patch == PCCL_PATCH);
  assert(strcmp(suffix, PCCL_SUFFIX) == 0);
}

#if defined(TEST_V1) || defined(TEST_DUAL)
static pcclResult_t initV1(uint8_t major, uint8_t minor, uint8_t patch, const char* suffix) {
  checkVersion(major, minor, patch, suffix);
  record("init-v1");
#if defined(TEST_ASYNC_INIT)
  return pcclInProgress;
#elif defined(FAIL_INIT)
  return pcclInvalidUsage;
#else
  return pcclSuccess;
#endif
}
#endif

#ifndef TEST_V1
static pcclResult_t initV2(uint8_t major, uint8_t minor, uint8_t patch, const char* suffix, pcclDebugLogger_t logger) {
  checkVersion(major, minor, patch, suffix);
  assert(logger);
  logger(PCCL_LOG_INFO, PCCL_ENV, __FILE__, __LINE__, "ENV/Plugin: v2 test logger called");
  record("init-v2");
#ifdef TEST_EXIT_IN_INIT
  exit(0);
#endif
#ifdef TEST_INIT_SHUTDOWN
  char signal = 'x';
  record("init-enter");
  assert(write(atoi(getenv("ENV_TEST_ENTERED_FD")), &signal, 1) == 1);
  assert(read(atoi(getenv("ENV_TEST_RESUME_FD")), &signal, 1) == 1);
  record("init-exit");
#endif
#ifdef TEST_NUMERIC
  for (int i = 0; i < 4096; ++i) snprintf(numericValues[i], sizeof(numericValues[i]), "%d", i);
#endif
#ifdef TEST_ASYNC_INIT
  return pcclInProgress;
#elif defined(FAIL_INIT)
  return pcclInvalidUsage;
#else
  return pcclSuccess;
#endif
}
#endif

static pcclResult_t finalize(void) {
  record("finalize");
  return pcclSuccess;
}

#if !defined(INVALID_V2) || defined(TEST_DUAL)
static const char* lookup(const char* key) {
#ifdef TEST_EXIT_IN_GET
  if (strcmp(key, "PCCL_ENV_PROBE") == 0) {
    record("exit-in-get");
    exit(0);
  }
#endif
#ifdef TEST_SHUTDOWN
  if (strcmp(key, "PCCL_ENV_RETAINED") == 0) return retainedValue;
  if (strcmp(key, "PCCL_ENV_IN_FLIGHT") == 0) {
    char signal = 'x';
    record("lookup-enter");
    assert(write(atoi(getenv("ENV_TEST_ENTERED_FD")), &signal, 1) == 1);
    assert(read(atoi(getenv("ENV_TEST_RESUME_FD")), &signal, 1) == 1);
    record("lookup-exit");
    return NULL;
  }
  if (strcmp(key, "NCCL_ENV_IN_FLIGHT") == 0) {
    record("lookup-alias");
    return retainedValue;
  }
#endif
  if (strcmp(key, "PCCL_ENV_PROBE") == 0) return "plugin";
  if (strcmp(key, "NCCL_ENV_PROBE") == 0) return "wrong-alias";
  if (strcmp(key, "NCCL_ENV_ALIAS") == 0) return "plugin-alias";
  if (strcmp(key, "PCCL_ENV_EMPTY") == 0) return "";
  if (strcmp(key, "PCCL_ENV_BLOCKED") == 0) return NULL;
  if (strcmp(key, "PCCL_NO_CACHE") == 0) return "PCCL_BUFFSIZE,NCCL_PROTO";
#ifdef TEST_NUMERIC
  if (strcmp(key, "PCCL_BUFFSIZE") == 0) {
    assert(nextNumericValue < 4096);
    return numericValues[nextNumericValue++];
  }
#else
  if (strcmp(key, "PCCL_BUFFSIZE") == 0) return "524288";
#endif
  return getenv(key);
}
#endif

#if defined(TEST_V1) || defined(TEST_DUAL)
const pcclEnv_v1_t pcclEnvPlugin_v1 = {"test-v1", initV1, finalize, lookup};
#endif

#ifndef TEST_V1
const pcclEnv_v2_t pcclEnvPlugin_v2 = {
    "test-v2", initV2, finalize,
#ifdef INVALID_V2
    NULL,
#else
    lookup,
#endif
};
#endif
