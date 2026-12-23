//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#include "dispatch_internal.h"
#include "comm.h"

#define NUM_DISPATCH_STRATEGIES 4
#define MAX_BYTES 96_GB
static const dispatchTuner g_dispatchStrategyList[NUM_DISPATCH_STRATEGIES] = {
  // 810 4ppu
  { .matcher = {.coll = ncclFuncBroadcast, .nNodes = 1, .nChannels = 12, .minBytes = 4_GB, .maxBytes = MAX_BYTES},
    .dispType = dispatchTypeScheduleSm80,
    .modifier = {{"onebatch_per_ce", 0}, {"tb_per_cu", 2}}
  },
  // 810E 4ppu, 810 8ppu
  { .matcher = {.coll = ncclFuncBroadcast, .nNodes = 1, .nChannels = 16, .minBytes = 512_KB, .maxBytes = MAX_BYTES},
    .dispType = dispatchTypeScheduleSm80,
    .modifier = {{"onebatch_per_ce", 0}, {"tb_per_cu", 2}}
  },
  // 810E 16ppu
  { .matcher = {.coll = ncclFuncBroadcast, .nNodes = 1, .nChannels = 28, .minBytes = 128, .maxBytes = MAX_BYTES},
    .dispType = dispatchTypeScheduleSm80,
    .modifier = {{"onebatch_per_ce", 0}, {"tb_per_cu", 1}}
  },
  // 810E 16ppu
  { .matcher = {.coll = ncclFuncReduce, .nNodes = 1, .nChannels = 28, .minBytes = 8_MB, .maxBytes = 4_GB},
    .dispType = dispatchTypeScheduleSm80,
    .modifier = {{"onebatch_per_ce", 0}, {"tb_per_cu", 1}}
  }
};

#define SET_BITFIELD(config, MEMBER_NAME, CONFIG_NAME, CONFIG_VAL) \
  do {                                                             \
    if (strcmp(bitFieldName.c_str(), #MEMBER_NAME) == 0) {         \
      config.bits.MEMBER_NAME = configVal;                         \
    }                                                              \
  } while (0)

static void configureDispatchEnvSm80(ppuDispatchStrategySm80* schedule) {
  CEHCK_ENV_SETTING(schedule->bits.disp_mode, pcclParamDispMode());
  CEHCK_ENV_SETTING_RANGE(schedule->bits.tb_per_cu, pcclParamTbPerCu(),
                          MIN_TB_PER_CU, MAX_TB_PER_CU, "TB_PER_CU");
  CEHCK_ENV_SETTING_RANGE(schedule->bits.onebatch_per_ce, pcclParamOneBatchPerCe(),
                          0, MAX_ONE_BATCH_PER_CE, "ONE_BATCH_PER_CE");
  CEHCK_ENV_SETTING(schedule->bits.traverse_y_step, pcclParamTraverseYStep());
}

static uint32_t utilSelectCeBits(const uint32_t input, uint32_t defaultCeMask, const int ceNum) {
  if (countOneBits(input) < ceNum) return defaultCeMask;
  uint32_t output = 0;
  bool res = selectTopNOneBitsFromPos<uint32_t>(input, MAX_SELECT_CE_IDX, ceNum, &output);
  if (!res) {
    ERROR("input %x select ceNum %d from pos %d failed", input, ceNum, MAX_SELECT_CE_IDX);
    assert(false);
  }
  return output;
}

struct AutoResourcesSm80 {
  int ceInfo;
  uint32_t cuMask;
};

// A coherent half has eight primary CE bits and one spare. Prefer primary bits
// when they suffice; otherwise utilSelectCeBits returns the entire available half.
static uint32_t utilSelectAutoCeMaskSm80(AutoResourcesSm80 resources, int numBlocks, int tbPerCu) {
  ppuIcnCeInfo info = {.val = resources.ceInfo};
  const uint32_t right = resources.ceInfo & CE_DISPATCH_MASK_H;
  const uint32_t left = resources.ceInfo & CE_DISPATCH_MASK_L;
  const bool useRight = info.bits.full_ce_right ||
      (!info.bits.full_ce_left && countOneBits(right) >= countOneBits(left));
  const uint32_t half = useRight ? right : left;
  const int ces = countOneBits(half);
  const int blocksPerCe = countOneBits(resources.cuMask) * tbPerCu;
  if (numBlocks <= 0 || numBlocks > ces * blocksPerCe) return 0;

  // Prefer the largest divisor down to four CEs; keep the half if none fits.
  for (int n = ces; n >= 4 && numBlocks <= n * blocksPerCe; --n) {
    if (numBlocks % n == 0)
      return utilSelectCeBits(half & (useRight ? CE_DISPATCH_MASK_8_15 : CE_DISPATCH_MASK_0_7), half, n);
  }
  return half;
}

static AutoResourcesSm80 utilQueryAutoResourcesSm80(int device) {
  static std::mutex lock;
  static AutoResourcesSm80 cached[NCCL_MAX_LOCAL_RANKS] = {};
  const bool cacheable = device >= 0 && device < NCCL_MAX_LOCAL_RANKS;
  if (cacheable) {
    std::lock_guard<std::mutex> lk(lock);
    if (cached[device].ceInfo != 0) return cached[device];
  }

  AutoResourcesSm80 resources = {0, 0xf};
  const hggcError_t icnStatus =
      hggcEitInterface::wrapHggcDeviceGetAttributeIcnDispatchMask(&resources.ceInfo, device);
  if (icnStatus != hggcSuccess ||
      !(resources.ceInfo & (CE_DISPATCH_MASK_L | CE_DISPATCH_MASK_H))) {
    if (icnStatus != hggcSuccess) (void)hggcGetLastError();
    // The device attribute contains CE and CU masks, without ICN half flags.
    int raw = 0;
    if (hggcEitInterface::wrapHggcDeviceGetAttributeDevDispatchMask(&raw, device) != hggcSuccess) {
      (void)hggcGetLastError();
      return {};
    }
    ppuDispatchMaskSm80 mask = {.val = static_cast<unsigned int>(raw)};
    // Retry ICN on later calls. A zero CU field supplies no explicit capacity.
    return {static_cast<int>(mask.bits.ce_mask), mask.bits.cu_mask};
  }
  if (cacheable) {
    std::lock_guard<std::mutex> lk(lock);
    cached[device] = resources;
  }
  return resources;
}

static bool utilIsValidIcnMask(int icnDispatchMask, PPU_TYPE ppuType) {
  ppuIcnCeInfo ceInfo = {.val = icnDispatchMask};
  if (ppuType == _PPU_ZW810 || ppuType == _PPU_ZW810E || ppuType == _PPU_ZW810_H) {
    return (ceInfo.bits.full_ce_left || ceInfo.bits.full_ce_right) ? true : false;
  }
  return true;
}

static bool utilHasFullRightHalf(int icnDispatchMask, PPU_TYPE ppuType) {
  if (ppuType == _PPU_ZW810 || ppuType == _PPU_ZW810E || ppuType == _PPU_ZW810_H) {
    ppuIcnCeInfo ceInfo = {.val = icnDispatchMask};
    return ceInfo.bits.full_ce_right ? true : false;
  }
  return true;
}

static ncclResult_t configureProfileField(pcclDispatchType_t dispType, uint32_t& lastVal,
    const std::string& bitFieldName, int configVal) {
  switch (dispType) {
    case dispatchTypeScheduleSm80: {
      ppuDispatchStrategySm80 config = {.val = lastVal};
      SET_BITFIELD(config, onebatch_per_ce, bitFieldName, configVal);
      SET_BITFIELD(config, tb_per_cu, bitFieldName, configVal);
      lastVal = config.val;
      break;
    }
    case dispatchTypeScheduleSm89:
      break;
    case dispatchTypeSchedule1Sm89:
      break;
    case dispatchTypeSchedule2Sm89:
      break;
    case dispatchTypeMask:
      break;
    case dispatchTypeKernelControl:
      break;
    default:
      ERROR("Unknown pattern for dispatch type %d", dispType);
      break;
  }
  return ncclSuccess;
}

static ncclResult_t utilMatchProfile(pcclDispatchType_t dispType, dispatchInfo dInfo, uint32_t* defaultVal) {
  if (pcclParamDispatchTunerEn()) {
    for (int i = 0; i < NUM_DISPATCH_STRATEGIES; i++) {
      if (dispType == g_dispatchStrategyList[i].dispType &&
          dInfo.coll == g_dispatchStrategyList[i].matcher.coll &&
          dInfo.nBytes >= g_dispatchStrategyList[i].matcher.minBytes &&
          dInfo.nBytes < g_dispatchStrategyList[i].matcher.maxBytes &&
          dInfo.nChannels == g_dispatchStrategyList[i].matcher.nChannels
          ) {
        // Apply the profile to this communicator's defaults without shared mutable state.
        for (const auto& config : g_dispatchStrategyList[i].modifier) {
          configureProfileField(dispType, *defaultVal, config.first, config.second);
        }
        break;
      }
    }
  }
  return ncclSuccess;
}

static ncclResult_t utilSelectLegacyProfileSm80(dispatchInfo dInfo, uint64_t* defaultDispMask,
    uint32_t* schedule, uint32_t* dispMask) {
  if ((dInfo.nChannels > 0) && (dInfo.nChannels % 8 != 0)) {
    if (dInfo.nChannels % 7 == 0) {
      *dispMask = (unsigned int)(defaultDispMask[CeNumIdx7Ce_t]);
    } else if (dInfo.nChannels % 6 == 0) {
      *dispMask = (unsigned int)(defaultDispMask[CeNumIdx6Ce_t]);
    }
  }

  utilMatchProfile(dispatchTypeScheduleSm80, dInfo, schedule);
  return ncclSuccess;
}

static ncclResult_t initLegacyDispatchDefaultsSm80(ncclComm_t comm, int nDies) {
  ppuDispatchStrategySm80 schedule = {0};
  schedule.bits.tb_per_cu = 1;
  schedule.bits.onebatch_per_ce = 1;
  schedule.bits.traverse_y_step = 1;
  int icnDispatchMask = 0;
  HGGCCHECK(hggcEitInterface::getInstance().wrapHggcDeviceGetAttributeIcnDispatchMask(&icnDispatchMask, comm->hggcDev));
  if (icnDispatchMask && (!utilIsValidIcnMask(icnDispatchMask, comm->ppuType))) {
    ERROR("invalid icnDispatchMask %x", icnDispatchMask);
    return ncclInternalError;
  }
  // get ce mask
  ppuDispatchMaskSm80 dispMask = {0};
  ppuDispatchMaskSm80 dispMask7Ce = {0};
  ppuDispatchMaskSm80 dispMask6Ce = {0};
  if (icnDispatchMask != 0) {
    if (utilHasFullRightHalf(icnDispatchMask, comm->ppuType)) {
      // dispatch to bit 8 ~ 15, 17
      dispMask.bits.ce_mask = icnDispatchMask & CE_DISPATCH_MASK_H;

      dispMask7Ce.bits.ce_mask = utilSelectCeBits(icnDispatchMask & CE_DISPATCH_MASK_8_15, dispMask.bits.ce_mask, 7);
      dispMask6Ce.bits.ce_mask = utilSelectCeBits(icnDispatchMask & CE_DISPATCH_MASK_8_15, dispMask.bits.ce_mask, 6);
    } else {
      // dispatch to bit 0 ~ 7, 16
      dispMask.bits.ce_mask = icnDispatchMask & CE_DISPATCH_MASK_L;

      dispMask7Ce.bits.ce_mask = utilSelectCeBits(icnDispatchMask & CE_DISPATCH_MASK_0_7, dispMask.bits.ce_mask, 7);
      dispMask6Ce.bits.ce_mask = utilSelectCeBits(icnDispatchMask & CE_DISPATCH_MASK_0_7, dispMask.bits.ce_mask, 6);
    }
  } else {
    WARN("No specified or ICN dispatch CE mask, use 0xff as default");
    dispMask.bits.ce_mask = 0xff;
    dispMask7Ce.bits.ce_mask = 0xfe;
    dispMask6Ce.bits.ce_mask = 0xfc;
  }

  CEHCK_ENV_SETTING(dispMask.bits.ce_mask, pcclParamCeMask());
  CEHCK_ENV_SETTING(dispMask7Ce.bits.ce_mask, pcclParamCeMask());
  CEHCK_ENV_SETTING(dispMask6Ce.bits.ce_mask, pcclParamCeMask());

  // get cu mask
  if (comm->ppuType == _PPU_ZW810E && comm->config.CTAPolicy == PCCL_CTA_POLICY_EFFICIENCY) {
    // use the last 2 CU without tensor core to avoid competing resources with compute kernel
    dispMask.bits.cu_mask = 0xc;
  } else {
    dispMask.bits.cu_mask = 0xf;
  }

  CEHCK_ENV_SETTING(dispMask.bits.cu_mask, pcclParamCuMask());
  dispMask7Ce.bits.cu_mask = dispMask.bits.cu_mask;
  dispMask6Ce.bits.cu_mask = dispMask.bits.cu_mask;

  // check env setting
  configureDispatchEnvSm80(&schedule);

  // record init value
  comm->defaultStrategy.dispStrategy = schedule.val;
  comm->defaultStrategy.dispMask[CeNumIdxDefault_t] = dispMask.val;
  comm->defaultStrategy.dispMask[CeNumIdx7Ce_t] = dispMask7Ce.val;
  comm->defaultStrategy.dispMask[CeNumIdx6Ce_t] = dispMask6Ce.val;

  return ncclSuccess;
}

static void utilLogDispatchSm80(const char* path, int device, const void* kernel, const char* title,
    const ppuDispatchStrategySm80* s, const char* strategyState,
    const ppuDispatchMaskSm80* m, const char* maskState) {
  char f0[256], f1[64];
  DispatchLogRow rows[2];
  snprintf(f0, sizeof(f0),
           "dispMode=%u jumpDim=%u oneBatchPerCe=%u skewEn=%u tbPerCu=%u "
           "traverseYStep=%u traverseStrideWidth=%u waitEn=%u",
           s->bits.disp_mode, s->bits.jump_dim, s->bits.onebatch_per_ce, s->bits.skew_en,
           s->bits.tb_per_cu, s->bits.traverse_y_step, s->bits.traverse_stride_width, s->bits.wait_en);
  snprintf(f1, sizeof(f1), "ceMask=0x%05x cuMask=0x%x", m->bits.ce_mask, m->bits.cu_mask);
  rows[0] = {strategyState, "strategy", f0};
  rows[1] = {maskState, "dispMask", f1};
  utilLogDispatchRows(path, device, kernel, 80, title, rows, 2);
}

static ncclResult_t syncKernelAttributesSm80(const char* path, int device, const pcclDispatchFunc* fn,
    const char* title, const ncclFuncDispatchStrategy* newStrategy, ncclFuncDispatchStrategy* oldStrategy) {
  const void* key = fn->symbol ? fn->symbol : (const void*)fn->handle;
  if (ncclDebugLevel == -1) ncclDebugInit();
  const bool dispLogOn = (ncclDebugLevel >= PCCL_LOG_VERBOSE) && (ncclDebugMask & NCCL_TUNING);

  ppuDispatchStrategySm80 schedule = {.val = newStrategy->dispStrategy};
  ppuDispatchMaskSm80 dispMask = {.val = (unsigned int)newStrategy->dispMask};
  bool setStrategy = (oldStrategy->dispStrategy != schedule.val) || !oldStrategy->applied;
  bool setMask = ((oldStrategy->dispMask & 0xffffffff) != dispMask.val) || !oldStrategy->applied;

  auto setDriverAttributeSm80 = [&](int attr, unsigned val) -> hggcError_t {
    if (fn->symbol != NULL)
      return hggcFuncSetAttribute(fn->symbol, static_cast<hggcFuncAttribute>(attr), val);
    return (hggcError_t)hgFuncSetAttribute(fn->handle, static_cast<HGfunction_attribute>(attr), (int)val);
  };
  if (setStrategy) {
    HGGCCHECK(setDriverAttributeSm80(ppuFuncAttributeDispatchStrategy, schedule.val));
    // Only a successful symbol-only write can change a cached handle's attributes.
    if (!fn->handle) utilInvalidateDeviceDispatchEntries(device);
    oldStrategy->dispStrategy = schedule.val;
    oldStrategy->launchConfig.blocksPerMultiprocessor = schedule.bits.tb_per_cu;
    oldStrategy->launchConfig.gridStepY = schedule.bits.traverse_y_step;
    oldStrategy->launchConfig.gridStepX = 1;
  }
  if (setMask) {
    HGGCCHECK(setDriverAttributeSm80(ppuFuncAttributeDispatchMask, dispMask.val));
    oldStrategy->dispMask = dispMask.val & 0xffffffff;
  }

  if (device == 0 && dispLogOn && (setStrategy || setMask)) {
    utilLogDispatchSm80(path, device, key, title,
                        &schedule, setStrategy ? "applied" : "cached",
                        &dispMask, setMask ? "applied" : "cached");
  }
  oldStrategy->applied = true;
  return ncclSuccess;
}

static ncclResult_t configureUserStrategySm80(int device, const pcclxKernelDispatchConfig_t* config,
    ncclFuncDispatchStrategy& newStrategy) {
  const int cuMaskPolicy = config->policy;
  const char* bytes = reinterpret_cast<const char*>(config);
  decltype(config->sm80) args;
  int sm;
  memcpy(&sm, bytes + offsetof(pcclxKernelDispatchConfig_t, sm80.sm), sizeof(sm));
  if (sm == 80) {
    memcpy(&args, bytes + offsetof(pcclxKernelDispatchConfig_t, sm80), sizeof(args));
  } else {
    args = {0, config->oneBatchPerCe, config->tbPerCu, config->cuMask, config->ceMask, 0, {}};
  }
  ppuDispatchStrategySm80 schedule = {0};
  schedule.bits.tb_per_cu = utilUserDispatchValue("tbPerCu", args.tbPerCu, MIN_TB_PER_CU, MAX_TB_PER_CU, 1);
  schedule.bits.onebatch_per_ce =
      utilUserDispatchValue("oneBatchPerCe", args.oneBatchPerCe, 0, MAX_ONE_BATCH_PER_CE, 1);
  schedule.bits.traverse_y_step = 1;
  if (sm == 0 && config->d2dDispPingPongEn > 0) {
    WARN("Dispatch: user d2dDispPingPongEn=%d is ppu1.5 only, ignored on sm%d", config->d2dDispPingPongEn, 80);
  }
  ppuDispatchMaskSm80 dispMask = {0};
  configureDispatchEnvSm80(&schedule);
  int64_t cuOverride = pcclParamCuMask();
  switch (cuMaskPolicy) {
    case PCCLX_KERNEL_DISPATCH_AUTO:
      if (args.numBlocks > 0) {
        auto resources = utilQueryAutoResourcesSm80(device);
        if (cuOverride > 0 && resources.ceInfo && resources.cuMask) {
          cuOverride &= resources.cuMask;
          if (cuOverride == 0) {
            WARN("Dispatch: CU mask selects no available sm80 resources on device %d", device);
            return ncclInvalidArgument;
          }
          resources.cuMask = static_cast<uint32_t>(cuOverride);
        }
        dispMask.bits.ce_mask = utilSelectAutoCeMaskSm80(resources, args.numBlocks, schedule.bits.tb_per_cu);
        if (dispMask.bits.ce_mask != 0) dispMask.bits.cu_mask = resources.cuMask;
      } else if (args.numBlocks < 0) {
        WARN("Dispatch: negative numBlocks=%d, keeping driver default mask", args.numBlocks);
      }
      break;
    case PCCLX_KERNEL_DISPATCH_DRV_DEFAULT: break;
    default:
      dispMask.bits.cu_mask = (unsigned int)args.cuMask;
      dispMask.bits.ce_mask = args.ceMask;
      break;
  }
  CEHCK_ENV_SETTING(dispMask.bits.cu_mask, cuOverride);
  CEHCK_ENV_SETTING(dispMask.bits.ce_mask, pcclParamCeMask());
  newStrategy.dispStrategy = schedule.val;
  newStrategy.dispMask = dispMask.val;
  return ncclSuccess;
}

static void configureLegacyStrategySm80(ncclDispatchStrategy& defaultStrategy, dispatchInfo dInfo,
    ncclFuncDispatchStrategy& newStrategy) {
  uint32_t schedule = defaultStrategy.dispStrategy;
  uint32_t dispMask = (uint32_t)defaultStrategy.dispMask[CeNumIdxDefault_t];
  // check profiles
  utilSelectLegacyProfileSm80(dInfo, defaultStrategy.dispMask, &schedule, &dispMask);
  newStrategy.dispStrategy = schedule;
  newStrategy.dispMask = dispMask;
}

static ncclResult_t utilResolveDispatchFunctionSm80(pcclDispatchFunc* fn) {
  if (fn->handle) return ncclSuccess;
  hggcFunction_t handle = nullptr;
  const hggcError_t status = hggcGetFuncBySymbol(&handle, fn->symbol);
  if (status == hggcErrorNotSupported || status == hggcErrorInvalidDeviceFunction ||
      status == hggcErrorInvalidValue) {
    (void)hggcGetLastError();
    return ncclSuccess;  // Older SDKs may still accept the symbol setter.
  }
  HGGCCHECK(status);
  fn->handle = reinterpret_cast<HGfunction>(handle);
  return ncclSuccess;
}

// Called with g_dispCacheLock held through the subsequent attribute writes.
static ncclFuncDispatchStrategy* utilLookupKernelSm80(int device, const pcclDispatchFunc& fn,
    ncclFuncDispatchStrategy& uncached, ncclResult_t* result) {
  if (fn.handle) return utilLookupDispatchEntry(device, fn.handle, result, fn.symbol);
  // An unresolved symbol may alias any handle. Force the first write before invalidating the mirror.
  return &uncached;
}

static ncclResult_t applyLegacySm80(const void* func, ncclDispatchStrategy defaultStrategy, const char* funcName,
    dispatchInfo dInfo, dispatchStrategyExAD* launchConfig) {
  struct ncclFuncDispatchStrategy newStrategy = {};
  newStrategy.launchConfig = defaultStrategy.launchConfig;
  configureLegacyStrategySm80(defaultStrategy, dInfo, newStrategy);
  struct pcclDispatchFunc fn = {func, NULL};
  int device = 0;
  HGGCCHECK(hggcGetDevice(&device));
  ncclResult_t result = utilResolveDispatchFunctionSm80(&fn);
  if (result != ncclSuccess) return result;
  std::lock_guard<std::mutex> lk(g_dispCacheLock);
  ncclFuncDispatchStrategy uncached{};
  ncclFuncDispatchStrategy* oldStrategy = utilLookupKernelSm80(device, fn, uncached, &result);
  if (!oldStrategy) return result;
  NCCLCHECK(syncKernelAttributesSm80("legacy", device, &fn, funcName, &newStrategy, oldStrategy));
  if (launchConfig) *launchConfig = oldStrategy->launchConfig;
  return ncclSuccess;
}

static ncclResult_t applyUserSm80(const pcclDispatchFunc* fn, const char* policyName, int device,
    const pcclxKernelDispatchConfig_t* config) {
  struct ncclFuncDispatchStrategy newStrategy = {};
  ncclResult_t result = configureUserStrategySm80(device, config, newStrategy);
  if (result != ncclSuccess) return result;
  pcclDispatchFunc target = *fn;
  result = utilResolveDispatchFunctionSm80(&target);
  if (result != ncclSuccess) return result;
  std::lock_guard<std::mutex> lk(g_dispCacheLock);
  ncclFuncDispatchStrategy uncached{};
  ncclFuncDispatchStrategy* oldStrategy = utilLookupKernelSm80(device, target, uncached, &result);
  if (!oldStrategy) return result;
  return syncKernelAttributesSm80("user", device, &target, policyName, &newStrategy, oldStrategy);
}

const DispatchOps dispatchSm80 = {80, initLegacyDispatchDefaultsSm80, applyLegacySm80, applyUserSm80};
