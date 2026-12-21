/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "core.h"
#include "dispatch_internal.h"

static const char* utilPolicyName(int policy) {
  switch (policy) {
    case PCCLX_KERNEL_DISPATCH_AUTO:         return "policy AUTO";
    case PCCLX_KERNEL_DISPATCH_DRV_DEFAULT:  return "policy DRV_DEFAULT";
    case PCCLX_KERNEL_DISPATCH_CUSTOM:       return "policy CUSTOM";
    default:                                 return "policy UNKNOWN";
  }
}

static pcclResult_t applyUserDispatch(const struct pcclDispatchFunc* fn,
                                      const pcclxKernelDispatchConfig_t* config) {
  int device, major, minor;
  HGGCCHECK(hggcGetDevice(&device));
  HGGCCHECK(hggcDeviceGetAttribute(&major, hggcDevAttrComputeCapabilityMajor, device));
  HGGCCHECK(hggcDeviceGetAttribute(&minor, hggcDevAttrComputeCapabilityMinor, device));
  const int compCap = major * 10 + minor;
  pcclxKernelDispatchConfig_t cfg = PCCLX_KERNEL_DISPATCH_CONFIG_INITIALIZER;
  if (config != NULL) {
    if (config->size != sizeof(*config)) {
      WARN("DevApi: bad config size %zu", config->size);
      return ncclInvalidArgument;
    }
    memcpy(&cfg, config, sizeof(cfg));
    // Validate the representation before reading a potentially invalid enum value.
    int policy;
    static_assert(sizeof(policy) == sizeof(cfg.policy), "Unexpected dispatch policy size");
    memcpy(&policy, &cfg.policy, sizeof(policy));
    if (policy < 0 || policy >= PCCLX_KERNEL_DISPATCH_POLICY_COUNT) {
      WARN("DevApi: bad config policy %d", policy);
      return ncclInvalidArgument;
    }
    int sm;
    const auto* payload = reinterpret_cast<const unsigned char*>(&cfg) + offsetof(pcclxKernelDispatchConfig_t, sm80);
    memcpy(&sm, payload, sizeof(sm));
    if (sm == 0) {
      static const unsigned char empty[sizeof(cfg.reserved)] = {};
      if (memcmp(payload, empty, sizeof(empty)) != 0) {
        WARN("DevApi: nonzero dispatch payload with sm=0; use PCCLX_KERNEL_DISPATCH_CONFIG_INITIALIZER_SM%d", compCap);
        return ncclInvalidArgument;
      }
    } else if (sm != compCap) {
      WARN("DevApi: dispatch architecture %d does not match device sm%d", sm, compCap);
      return ncclInvalidArgument;
    }
  }

  const DispatchOps* ops = utilFindDispatchOps(compCap);
  if (!ops) return ncclSuccess;
  return ops->applyUser(fn, utilPolicyName(cfg.policy), device, &cfg);
}

NCCL_API(pcclResult_t, pcclxKernelSetDispatchConfig, const void* func, const pcclxKernelDispatchConfig_t* config);
pcclResult_t pcclxKernelSetDispatchConfig(const void* func, const pcclxKernelDispatchConfig_t* config) {
  if (func == NULL) { WARN("DevApi: NULL kernel"); return ncclInvalidArgument; }
  struct pcclDispatchFunc fn = {.symbol = func, .handle = NULL};
  return applyUserDispatch(&fn, config);
}

NCCL_API(pcclResult_t, pcclxKernelSetDispatchConfigByHandle, HGfunction func, const pcclxKernelDispatchConfig_t* config);
pcclResult_t pcclxKernelSetDispatchConfigByHandle(HGfunction func, const pcclxKernelDispatchConfig_t* config) {
  if (func == NULL) { WARN("DevApi: NULL kernel handle"); return ncclInvalidArgument; }
  struct pcclDispatchFunc fn = {.symbol = NULL, .handle = func};
  return applyUserDispatch(&fn, config);
}
