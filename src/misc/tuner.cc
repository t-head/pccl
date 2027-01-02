/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <dlfcn.h>
#include <string.h>

#include "comm.h"
#include "debug.h"
#include "param.h"
#include "tuner.h"

void ncclTunerPluginLoad(ncclComm_t comm) {
  const char* name = pcclGetEnvWithDualPrefix("PCCL_TUNER_PLUGIN");
  if (!name || !*name || !strcmp(name, "none")) return;

  // Keep one dlopen reference per communicator. The loader keeps the code
  // resident until the last destroy, including when v4 contexts overlap.
  void* lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    INFO(NCCL_TUNING, "Tuner: cannot load %s (%s), using internal tuner", name, dlerror());
    return;
  }

  auto* v4 = static_cast<ncclTuner_t*>(dlsym(lib, NCCL_TUNER_PLUGIN_SYMBOL));
  auto* v1 = v4 ? nullptr : static_cast<ncclTuner_v1_t*>(dlsym(lib, NCCL_TUNER_PLUGIN_SYMBOL_V1));
  void* context = nullptr;
  ncclResult_t result;
  if (v4 && v4->init && v4->getCollInfo && v4->destroy) {
    result = v4->init(comm->nRanks, comm->nNodes, ncclDebugLogForPlugin, &context);
  } else if (v1 && v1->init && v1->getCollInfo && v1->destroy) {
    result = v1->init(comm->ppuType, comm->nRanks, comm->nNodes, ncclDebugLogForPlugin);
    if (result != ncclSuccess) v1->destroy(); // Legacy initialization contract.
  } else {
    WARN("Tuner: no usable v4 or v1 interface in %s, using internal tuner", name);
    dlclose(lib);
    return;
  }
  if (result != ncclSuccess) {
    WARN("Tuner v%d init failed for %s (%d), using internal tuner", v4 ? 4 : 1, name, result);
    dlclose(lib);
    return;
  }

  comm->tunerPluginLib = lib;
  comm->tuner = v4;
  comm->tunerV1 = v1;
  comm->tunerContext = context;
  INFO(NCCL_TUNING, "Using tuner plugin v%d from %s", v4 ? 4 : 1, name);
}

void ncclTunerPluginUnload(ncclComm_t comm) {
  if (!comm->tunerPluginLib) return;
  ncclResult_t result = comm->tuner ? comm->tuner->destroy(comm->tunerContext) : comm->tunerV1->destroy();
  if (result != ncclSuccess) WARN("Tuner plugin destroy failed (%d)", result);
  dlclose(comm->tunerPluginLib);
  comm->tunerPluginLib = nullptr;
  comm->tuner = nullptr;
  comm->tunerV1 = nullptr;
  comm->tunerContext = nullptr;
}
