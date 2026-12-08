/* SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>
#include <vector>

#include "pccl.h"

extern "C" const char* pcclParamEnvGet(const char*, const char**);
extern int64_t ncclLoadParam(const char*, int64_t, int64_t, int64_t*, int8_t*);
extern const char* ncclSymkKernelEnv();
extern const char* pcclGetBootstrapEnv(const char*, const char**);

static void expect(const char* key, const char* expected, const char* expectedSource) {
  const char* source = nullptr;
  const char* value = pcclParamEnvGet(key, &source);
  if (expected == nullptr) {
    assert(value == nullptr && source == nullptr);
  } else {
    assert(value && std::strcmp(value, expected) == 0);
    assert(source && std::strcmp(source, expectedSource) == 0);
  }
}

static const char* retainedValue = nullptr;
static int exitStarted[2];

static void checkRetainedValue() {
  assert(retainedValue && std::strcmp(retainedValue, "retained") == 0);
  expect("PCCL_ENV_RETAINED", nullptr, nullptr);
}

static void signalExitStarted() {
  assert(write(exitStarted[1], "x", 1) == 1);
}

static void testShutdown(bool duringInit) {
  int entered[2], resume[2];
  assert(pipe(entered) == 0 && pipe(resume) == 0 && pipe(exitStarted) == 0);
  char fd[32];
  std::snprintf(fd, sizeof(fd), "%d", entered[1]);
  assert(setenv("ENV_TEST_ENTERED_FD", fd, 1) == 0);
  std::snprintf(fd, sizeof(fd), "%d", resume[0]);
  assert(setenv("ENV_TEST_RESUME_FD", fd, 1) == 0);

  if (!duringInit) {
    // Registered before the plugin to observe the borrowed value after finalization.
    assert(std::atexit(checkRetainedValue) == 0);
    retainedValue = pcclParamEnvGet("PCCL_ENV_RETAINED", nullptr);
    assert(retainedValue && std::strcmp(retainedValue, "retained") == 0);
  }

  std::thread([duringInit]() {
    if (duringInit) pcclParamEnvGet("PCCL_ENV_PROBE", nullptr);
    else expect("PCCL_ENV_IN_FLIGHT", "retained", "EnvNccl");
  }).detach();
  char signal;
  assert(read(entered[0], &signal, 1) == 1);
  assert(std::atexit(signalExitStarted) == 0);
  std::thread([duringInit, resumeFd = resume[1]]() {
    char signal;
    assert(read(exitStarted[0], &signal, 1) == 1);
    if (duringInit) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    } else {
      // Wait for teardown to redirect new lookups before the first alias misses.
      while (pcclParamEnvGet("PCCL_ENV_RETAINED", nullptr)) std::this_thread::yield();
    }
    assert(write(resumeFd, "x", 1) == 1);
  }).detach();
  std::exit(0);
}

static void testInitError(pcclResult_t expected) {
  const char* value = nullptr;
  int len = 0;
  assert(pcclParamGetParameter("NCCL_NO_CACHE", &value, &len) == expected);
  pcclParamHandle_t* handle = nullptr;
  assert(pcclParamBind(&handle, "PCCL_NO_CACHE") == pcclSuccess);
  assert(pcclParamGetStr(handle, &value) == expected);
  char buffer[128];
  assert(pcclParamGet(handle, buffer, sizeof(buffer), &len) == expected);
  const char** keys = nullptr;
  assert(pcclParamGetAllParameterKeys(&keys, &len) == expected);
  assert(pcclParamEnvGet("PCCL_ENV_PROBE", nullptr) == nullptr);
  int64_t cache = INT64_MIN;
  int8_t noCache = -1;
  assert(ncclLoadParam("PCCL_BUFFSIZE", 42, INT64_MIN, &cache, &noCache) == 42);
  assert(cache == INT64_MIN && noCache == -1);
  pcclUniqueId id;
  assert(pcclGetUniqueId(&id) == expected);
  assert(pcclParamGetParameter("PCCL_NO_CACHE", &value, &len) == expected);
}

int main(int argc, char** argv) {
  assert(argc == 2);
  assert(pcclParamEnvGet(nullptr, nullptr) == nullptr);
  assert(pcclGetBootstrapEnv(nullptr, nullptr) == nullptr);
  if (std::strcmp(argv[1], "config-error") == 0) {
    testInitError(pcclSystemError);
    return 0;
  }
  if (std::strcmp(argv[1], "init-error") == 0) {
    testInitError(pcclInvalidUsage);
    return 0;
  }
  if (std::strcmp(argv[1], "shutdown") == 0) testShutdown(false);
  if (std::strcmp(argv[1], "init-shutdown") == 0) testShutdown(true);
  if (std::strcmp(argv[1], "early-log") == 0) {
    int version;
    assert(pcclGetVersion(&version) == pcclSuccess && version == PCCL_VERSION_CODE);
    return 0;
  }
  if (std::strcmp(argv[1], "numeric") == 0) {
    int64_t cache = INT64_MIN;
    int8_t noCache = -1;
    for (int i = 0; i < 4096; ++i) {
      assert(ncclLoadParam("PCCL_BUFFSIZE", 42, INT64_MIN, &cache, &noCache) == i);
      assert(std::strcmp(ncclSymkKernelEnv(), "test-kernel") == 0);
    }
    assert(cache == INT64_MIN && noCache == 1);
    return 0;
  }
  if (std::strcmp(argv[1], "kernel-snapshot") == 0) {
    char setting[] = "PCCL_SYM_KERNEL=process-kernel";
    assert(putenv(setting) == 0);
    const char* selected = ncclSymkKernelEnv();
    assert(selected && std::strcmp(selected, "process-kernel") == 0);
    assert(unsetenv("PCCL_SYM_KERNEL") == 0);
    setting[sizeof("PCCL_SYM_KERNEL=") - 1] = 'X';
    assert(std::strcmp(ncclSymkKernelEnv(), "process-kernel") == 0);
    return 0;
  }
  const bool pluginActive = std::strcmp(argv[1], "plugin") == 0;
  std::vector<std::thread> queries;
  for (int i = 0; i < 16; ++i) {
    queries.emplace_back([pluginActive]() {
      const char* value = nullptr;
      int len = 0;
      assert(pcclParamGetParameter("NCCL_NO_CACHE", &value, &len) == pcclSuccess);
      assert(value && std::strcmp(value, pluginActive ? "PCCL_BUFFSIZE,NCCL_PROTO" : "PCCL_TEST") == 0);
      for (int attempt = 0; attempt < 1000; ++attempt) {
        expect("NCCL_ENV_PROBE", pluginActive ? "plugin" : "process", "EnvPccl");
      }
    });
  }
  for (auto& query : queries) query.join();

  expect("PCCL_ENV_ALIAS", pluginActive ? "plugin-alias" : "process-alias", "EnvNccl");
  expect("PCCL_ENV_EMPTY", pluginActive ? "" : "nonempty-alias", pluginActive ? "EnvPccl" : "EnvNccl");
  expect("PCCL_ENV_UNSET", nullptr, nullptr);
  expect("PCCL_ENV_BLOCKED", pluginActive ? nullptr : "visible", "EnvPccl");
  expect("RAW_ENV_PROBE", "raw", "EnvRaw");
  expect("PCCL_ENV_LOADED_FROM_FILE", "file", "EnvPccl");
  expect("PCCL_ENV_CONF_PRECEDENCE", "process", "EnvPccl");
  expect("PCCL_ENV_CONF_PROCESS_NCCL", "process", "EnvNccl");
  expect("NCCL_ENV_CONF_PROCESS_PCCL", "process", "EnvPccl");
  expect("PCCL_ENV_CONF_PROCESS_EMPTY", "", "EnvNccl");
  expect("PCCL_ENV_CONF_BOTH", "file", "EnvPccl");
  expect("PCCL_ENV_CONF_DUPLICATE", "first", "EnvPccl");

  const char* typedValue = nullptr;
  int typedLength = 0;
  assert(pcclParamGetParameter("NCCL_NO_CACHE", &typedValue, &typedLength) == pcclSuccess);
  const char* expected = pluginActive ? "PCCL_BUFFSIZE,NCCL_PROTO" : "PCCL_TEST";
  assert(typedValue && std::strcmp(typedValue, expected) == 0);
  assert(typedLength == (int)std::strlen(expected));
  std::printf("provider=%s, 16000 concurrent lookups and typed registry passed\n", argv[1]);
}
