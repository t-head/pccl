/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "param.h"
#include "param/param.h"
#include "debug.h"
#include "env.h"
#include "plugin.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>
#include <pthread.h>
#include <pwd.h>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

const char* userHomeDir() {
  struct passwd *pwUser = getpwuid(getuid());
  return pwUser == NULL ? NULL : pwUser->pw_dir;
}

pcclResult_t setEnvFile(const char* fileName) {
  FILE * file = fopen(fileName, "r");
  if (file == nullptr) return errno == ENOMEM ? pcclSystemError : pcclSuccess;

  char *line = NULL;
  size_t n = 0;
  std::vector<std::pair<std::string, std::string>> defaults;
  pcclResult_t result = pcclSuccess;
  try {
    while (true) {
      errno = 0;
      ssize_t length = getline(&line, &n, file);
      if (length < 0) {
        if (errno == ENOMEM || ferror(file)) result = pcclSystemError;
        break;
      }
      if (line[0] == '#') continue;
      if (length > 0 && line[length - 1] == '\n') line[--length] = '\0';
      if (length > 0 && line[length - 1] == '\r') line[--length] = '\0';
      char* value = strchr(line, '=');
      if (value == nullptr || value == line) continue;
      *value++ = '\0';
      // Inspect higher-priority sources before applying any entries from this file.
      // The two libraries choose their env plugins independently.
      if (strcmp(line, "PCCL_ENV_PLUGIN") == 0 || strcmp(line, "NCCL_ENV_PLUGIN") == 0 ||
          pcclGetBootstrapEnv(line) == nullptr) {
        defaults.emplace_back(line, value);
      }
    }
  } catch (const std::bad_alloc&) {
    result = pcclSystemError;
  }
  free(line);
  fclose(file);
  if (result != pcclSuccess) return result;

  // Both spellings may come from this file. Lookup still prefers PCCL_.
  for (const auto& entry : defaults) {
    if (setenv(entry.first.c_str(), entry.second.c_str(), 0) != 0 && errno == ENOMEM) return pcclSystemError;
  }
  return pcclSuccess;
}

static pcclResult_t readEnvFiles() {
  pcclResult_t result = pcclSuccess;
  const char* userFile = pcclGetBootstrapEnv("PCCL_CONF_FILE");
  if (userFile && *userFile) {
    result = setEnvFile(userFile);
  } else if (const char* userDir = userHomeDir()) {
    try {
      const std::string userConf = std::string(userDir) + "/.pccl.conf";
      result = setEnvFile(userConf.c_str());
    } catch (const std::bad_alloc&) {
      return pcclSystemError;
    }
  }
  return result == pcclSuccess ? setEnvFile("/etc/pccl.conf") : result;
}

pcclResult_t initEnvFiles() {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  static pcclResult_t result;
  // Logging also calls this function. Leave diagnostics to the caller of initEnv.
  pthread_once(&once, [] { result = readEnvFiles(); });
  return result;
}

pcclResult_t initEnv() {
  const pcclResult_t result = initEnvFiles();
  if (result != pcclSuccess) return result;
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  static pcclResult_t pluginResult;
  pthread_once(&once, [] { pluginResult = pcclEnvPluginInit(); });
  return pluginResult;
}

static void ncclGetCachePolicy(char const* env, int8_t* noCache) {
  *noCache = pcclParamIsCacheDisabled(env) ? /*noCache*/ 1 : /*cache*/ 0;
}

int64_t ncclLoadParam(char const* env, int64_t deftVal, int64_t uninitialized, int64_t* cache, int8_t* noCache) {
  if (initEnv() != pcclSuccess) return deftVal;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  // noCache is only load/stored within the mutex, no need for atomic
  if (*noCache == /*uninitialized*/ -1) ncclGetCachePolicy(env, noCache);
  int64_t value = __atomic_load_n(cache, __ATOMIC_RELAXED);
  if (value == uninitialized) {
    std::string storage;
    const char* str = pcclEnvPluginGetEnv(env, nullptr, &storage);
    value = deftVal;
    if (str && strlen(str) > 0) {
      errno = 0;
      value = strtoll(str, nullptr, 0);
      if (errno) {
        value = deftVal;
        INFO(NCCL_ALL,"Invalid value %s for %s, using default %lld.", str, env, (long long)deftVal);
      } else {
        INFO(NCCL_ENV,"%s set by environment to %lld.", env, (long long)value);
      }
    }
    if (*noCache == /*cache*/ 0) __atomic_store_n(cache, value, __ATOMIC_RELAXED);
  }
  return value;
}

const char* pcclLookupEnv(const char* name, const char* (*getValue)(const char*), const char** source) {
  if (name == nullptr) return nullptr;
  using namespace pccl::param::utils;
  char alias[PCCL_PARAM_KEY_MAX];
  if ((name[0] == 'P' || name[0] == 'N') && strncmp(name + 1, "CCL_", 4) == 0 &&
      snprintf(alias, sizeof(alias), "PCCL%s", name + 4) < (int)sizeof(alias)) {
    if (const char* value = getValue(alias)) {
      if (source) *source = srcEnvPccl();
      return value;
    }
    alias[0] = 'N';
    if (const char* value = getValue(alias)) {
      if (source) *source = srcEnvNccl();
      return value;
    }
    return nullptr;
  }
  const char* value = getValue(name);
  if (value && source) *source = srcEnvRaw();
  return value;
}

static const char* getProcessEnv(const char* name) {
  return getenv(name);
}

const char* pcclGetBootstrapEnv(const char* name, const char** source) {
  return pcclLookupEnv(name, getProcessEnv, source);
}

const char* pcclGetEnvWithDualPrefix(const char* name, const char** source, std::string* storage) {
  if (name == nullptr || initEnv() != pcclSuccess) return nullptr;
  return pcclEnvPluginGetEnv(name, source, storage);
}

pcclResult_t pcclGetEnvValue(const char* name, std::string& storage, bool* found) {
  *found = false;
  pcclResult_t result = initEnv();
  if (result != pcclSuccess) return result;
  const char* value = pcclEnvPluginGetEnv(name, nullptr, &storage, &result);
  if (result != pcclSuccess || value == nullptr) return result;
  // The built-in provider returns a process-environment pointer.
  try {
    if (value != storage.c_str()) storage.assign(value);
  } catch (const std::bad_alloc&) {
    return pcclSystemError;
  }
  *found = true;
  return pcclSuccess;
}

const char* pcclGetEnvWithDualPrefix(const char* name) {
  return pcclGetEnvWithDualPrefix(name, nullptr);
}

const char* ncclGetEnv(const char* name) {
  return pcclGetEnvWithDualPrefix(name);
}
