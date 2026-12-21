//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#include "dispatch_internal.h"
#include "comm.h"

// The dispatch mask the device reports. The layout is fixed for the life of the
// device, so ask the driver once, but only keep an answer we actually got.
static ncclResult_t utilQueryAutoCuMaskSm89(int device, uint64_t* outMask) {
  static std::mutex lock;
  static uint64_t cached[NCCL_MAX_LOCAL_RANKS] = {0};
  const bool cacheable = device >= 0 && device < NCCL_MAX_LOCAL_RANKS;
  if (cacheable) {
    std::lock_guard<std::mutex> lk(lock);
    if (cached[device] != 0) {
      *outMask = cached[device];
      return ncclSuccess;
    }
  }

  uint8_t ceCuMasks[MAX_PPU_CE_NUM] = {};
  HGGCCHECK(hggcEitInterface::getInstance().wrapHggcDeviceGetAttributeCuMasks(ceCuMasks, device));
  uint64_t mask = 0;
  for (int d = 0; d < DIE_NUM_SM89; d++) {
    for (int i = 0; i < CE_NUM_PER_DIE_SM89; i++) {
      int ce = d * MAX_CE_NUM_PER_DIE + i;
      mask |= ((uint64_t)ceCuMasks[ce] << (ce * CU_NUM_PER_CE));
    }
  }
  if (mask == 0) {
    WARN("Dispatch: driver reported no dispatch resource on device %d", device);
    return ncclSystemError;
  }
  if (cacheable) {
    std::lock_guard<std::mutex> lk(lock);
    cached[device] = mask;
  }
  *outMask = mask;
  return ncclSuccess;
}

static void configureDispatchEnvSm89(ppuDispatchStrategySm89* schedule, ppuKernelControlSm89* control,
                                 uint64_t* cuMask = nullptr) {
  CEHCK_ENV_SETTING(schedule->strategy.bits.dispMode, pcclParamDispMode());
  CEHCK_ENV_SETTING(schedule->strategy.bits.jumpDim, pcclParamJumpDim());
  CEHCK_ENV_SETTING_RANGE(schedule->strategy.bits.oneBatchPerCe, pcclParamOneBatchPerCe(),
                          0, MAX_ONE_BATCH_PER_CE, "ONE_BATCH_PER_CE");
  CEHCK_ENV_SETTING(schedule->strategy.bits.skewEn, pcclParamSkewEn());
  CEHCK_ENV_SETTING_RANGE(schedule->strategy.bits.tbPerCu, pcclParamTbPerCu(),
                          MIN_TB_PER_CU, MAX_TB_PER_CU, "TB_PER_CU");
  CEHCK_ENV_SETTING(schedule->strategy.bits.waitEn, pcclParamWaitEn());
  CEHCK_ENV_SETTING_RANGE(schedule->strategy.bits.d2dDispPingPongEn, pcclParamD2dDispPingPongEn(),
                          0, MAX_D2D_DISP_PING_PONG_EN, "D2D_DISP_PING_PONG_EN");
  CEHCK_ENV_SETTING(schedule->strategy.bits.startCeEn, pcclParamStartCeEn());
  CEHCK_ENV_SETTING(schedule->strategy.bits.startCeId, pcclParamStartCeId());

  CEHCK_ENV_SETTING(schedule->strategy1.bits.traverseYStep, pcclParamTraverseYStep());
  CEHCK_ENV_SETTING(schedule->strategy1.bits.traverseXStep, pcclParamTraverseXStep());
  CEHCK_ENV_SETTING(schedule->strategy1.bits.preAllocateEn, pcclParamPreAllocEn());
  CEHCK_ENV_SETTING(schedule->strategy1.bits.lastRoundEn, pcclParamLastRoundEn());
  CEHCK_ENV_SETTING(schedule->strategy1.bits.lastRoundOnetbPerCe, pcclParamLastRoundOnetbPerCe());
  CEHCK_ENV_SETTING(schedule->strategy1.bits.lastRoundTbPerCu, pcclParamLastRoundTbPerCu());

  CEHCK_ENV_SETTING(schedule->strategy2.bits.lastRoundBeginNumber, pcclParamLastRoundBeginNumber());

  CEHCK_ENV_SETTING(control->bits.fbStallStEn, pcclParamFbStallStEn());
  CEHCK_ENV_SETTING(control->bits.fbStallStType, pcclParamFbStallStType());
  CEHCK_ENV_SETTING(control->bits.blockAgeEn, pcclParamBlockAgeEn());
  if (cuMask == nullptr) return;
  int64_t envCuMask = pcclParamCuMask();
  if (envCuMask > 0) *cuMask = (uint64_t)envCuMask;
}

static ncclResult_t utilQueryLegacyCuMaskSm89(uint64_t* cuMask, int* totalCuNum, int device, int nDies,
    smResourceConfig_t* smResConfig, int nChannels) {
  ncclResult_t res;
  uint8_t* ppuCuMasks = NULL;
  uint64_t cuMaskPerCe = 0;
  *cuMask = 0;
  // when cu mask is 0, totalCuNum will be assigned the value of all available CUs later.
  int64_t cuMaskEnvValue = pcclParamCuMask();
  if (nDies == 1 && ((cuMaskEnvValue >> 32) > 0 || cuMaskEnvValue == 0)) {
    WARN("The number of dies is 1, but cu Mask 0x%lx would use the resources of two dies", cuMaskEnvValue);
  }
  if (cuMaskEnvValue > 0) {
    *totalCuNum = __builtin_popcountll((uint64_t)cuMaskEnvValue);
    *cuMask = (uint64_t)cuMaskEnvValue;
    return ncclSuccess;
  }
  if (nChannels > MAXCHANNELS_PPU0015 || cuMaskEnvValue == 0) {
    VERBOSE(NCCL_TUNING, "Special user configuration detected: bypassing resource limits (SM_POLICY_RES_FULL).");
    smResConfig->smResourcePolicy = SM_POLICY_RES_FULL;
  }

  NCCLCHECKGOTO(ncclCalloc(&ppuCuMasks, sizeof(uint8_t) * MAX_PPU_CE_NUM), res, cleanup);
  HGGCCHECKGOTO(hggcEitInterface::getInstance().wrapHggcDeviceGetAttributeCuMasks(ppuCuMasks, device), res, cleanup);

  // compute cu mask
  for (int d = 0; d < nDies; d++) {
    int cnt = 0;
    for (int i = 0 ; i < MAX_CE_NUM_PER_DIE; i++) {
      uint64_t ceIdx = d * MAX_CE_NUM_PER_DIE + i;
      *totalCuNum += countOneBits(ppuCuMasks[ceIdx]);
      // Consider the scene that pccl kernels run in parallel with other kernels,
      // won't use all CUs in one CE
      if (smResConfig->smResourcePolicy == SM_POLICY_LAYOUT_FIXED) {
        if (cnt < smResConfig->ceNumUsePerDie && countOneBits(ppuCuMasks[ceIdx]) > smResConfig->cuNumUsePerCe) {
          selectTopNOneBitsFromPos<uint64_t>(ppuCuMasks[ceIdx], CU_NUM_PER_CE - 1,
                                              smResConfig->cuNumUsePerCe, &cuMaskPerCe);
          *cuMask |= (cuMaskPerCe << (ceIdx * CU_NUM_PER_CE));
          cnt++;
        }
      } else if (smResConfig->smResourcePolicy == SM_POLICY_RES_LIMITED){
        // masked the first CU per CE
        cuMaskPerCe = ppuCuMasks[ceIdx] & (ppuCuMasks[ceIdx] - 1);
        *cuMask |= cuMaskPerCe << (ceIdx * CU_NUM_PER_CE);
      }
    }
  }

cleanup:
  NCCLCHECK(ncclFree(ppuCuMasks));
  return res;
}

static ncclResult_t initLegacyDispatchDefaultsSm89(ncclComm_t comm, int nDies) {
  // init value
  int totalCuNum = 0;
  ppuDispatchMaskSm89 cuMask = {0};
  NCCLCHECK(utilQueryLegacyCuMaskSm89(&cuMask.cu_mask, &totalCuNum, comm->hggcDev, nDies,
                                       &comm->smResConfig, comm->nChannels));
  if (totalCuNum == 0) {
    WARN("Dispatch: driver reported no dispatch resource on device %d", comm->hggcDev);
    return ncclSystemError;
  }

  ppuDispatchStrategySm89 schedule = {0};
  schedule.strategy.bits.oneBatchPerCe = (comm->smResConfig.smResourcePolicy != SM_POLICY_LAYOUT_FIXED) ? 0 : 1;
  // Clamp before assigning the four-bit field (16 channels on one CU would wrap to zero).
  const int tbPerCu = DIVUP(comm->nChannels, totalCuNum);
  schedule.strategy.bits.tbPerCu = std::min(MAX_TB_PER_CU, std::max(tbPerCu, MIN_TB_PER_CU));
  schedule.strategy.bits.d2dDispPingPongEn = 0;
  schedule.strategy1.bits.traverseYStep = 1;
  schedule.strategy1.bits.traverseXStep = 1;

  ppuKernelControlSm89 control = {0};

  // check env setting
  configureDispatchEnvSm89(&schedule, &control);

  // record init value
  comm->defaultStrategy.dispStrategy = schedule.strategy.val;
  comm->defaultStrategy.dispStrategy1 = schedule.strategy1.val;
  comm->defaultStrategy.dispStrategy2 = schedule.strategy2.val;
  comm->defaultStrategy.kernelControl = control.val;
  comm->defaultStrategy.dispMask[CeNumIdxDefault_t] = cuMask.cu_mask;
  VERBOSE(NCCL_TUNING, "Legacy sm89 default cuMask=0x%013lx", cuMask.cu_mask);
  comm->defaultStrategy.launchConfig.subDispatch = pcclParamSubDispatchEn();
  return ncclSuccess;
}

static void utilLogDispatchSm89(const char* path, int device, const void* kernel, const char* title,
    const ppuDispatchStrategySm89* s, const char* strategyState,
    const ppuKernelControlSm89* c, const char* controlState, const ppuDispatchMaskSm89* m, const char* maskState) {
  char f0[256], f1[64], f2[96];
  DispatchLogRow rows[3];
  snprintf(f0, sizeof(f0),
           "dispMode=%u jumpDim=%u oneBatchPerCe=%u skewEn=%u tbPerCu=%u waitEn=%u "
           "d2dDispPingPongEn=%u startCeEn=%u startCeId=%u traverseYStep=%u traverseXStep=%u "
           "preAllocateEn=%u lastRoundEn=%u lastRoundOnetbPerCe=%u lastRoundTbPerCu=%u lastRoundBeginNumber=%u",
           s->strategy.bits.dispMode, s->strategy.bits.jumpDim,
           s->strategy.bits.oneBatchPerCe, s->strategy.bits.skewEn,
           s->strategy.bits.tbPerCu, s->strategy.bits.waitEn,
           s->strategy.bits.d2dDispPingPongEn, s->strategy.bits.startCeEn,
           s->strategy.bits.startCeId, s->strategy1.bits.traverseYStep,
           s->strategy1.bits.traverseXStep, s->strategy1.bits.preAllocateEn,
           s->strategy1.bits.lastRoundEn, s->strategy1.bits.lastRoundOnetbPerCe,
           s->strategy1.bits.lastRoundTbPerCu, s->strategy2.bits.lastRoundBeginNumber);
  snprintf(f1, sizeof(f1), "fbStallStEn=%u fbStallStType=%u blockAgeEn=%u",
           c->bits.fbStallStEn, c->bits.fbStallStType, c->bits.blockAgeEn);
  snprintf(f2, sizeof(f2), "cuMask=0x%013lx cuMask1=0x%lx cuMask2=0x%lx",
           m->cu_mask, m->cu_mask1, m->cu_mask2);
  rows[0] = {strategyState, "strategy", f0};
  rows[1] = {c->bits.fbStallStEn ? controlState : "skipped", "control", f1};
  rows[2] = {maskState, "cuMask", f2};
  utilLogDispatchRows(path, device, kernel, 89, title, rows, 3);
}

static ncclResult_t syncKernelAttributesSm89(const char* path, const pcclDispatchFunc* fn, const char* title,
    const ncclFuncDispatchStrategy* newStrategy, ncclFuncDispatchStrategy* oldStrategy) {
  const void* key = fn->symbol ? fn->symbol : (const void*)fn->handle;
  if (ncclDebugLevel == -1) ncclDebugInit();
  const bool dispLogOn = (ncclDebugLevel >= PCCL_LOG_VERBOSE) && (ncclDebugMask & NCCL_TUNING);

  ppuDispatchStrategySm89 schedule = {
    .strategy = {.val = newStrategy->dispStrategy},
    .strategy1 = {.val = newStrategy->dispStrategy1},
    .strategy2 = {.val = newStrategy->dispStrategy2}
  };
  ppuKernelControlSm89 control = {.val = newStrategy->kernelControl};
  ppuDispatchMaskSm89 cuMask = {.cu_mask = newStrategy->dispMask};
  oldStrategy->launchConfig.subDispatch = newStrategy->launchConfig.subDispatch;
  oldStrategy->launchConfig.blocksPerMultiprocessor = schedule.strategy.bits.tbPerCu;
  oldStrategy->launchConfig.gridStepX = schedule.strategy1.bits.traverseXStep;
  oldStrategy->launchConfig.gridStepY = schedule.strategy1.bits.traverseYStep;
  if (!utilHasDispatchEit()) return ncclSuccess;

  bool setStrategy = (((oldStrategy->dispStrategy ^ schedule.strategy.val) |
                      (oldStrategy->dispStrategy1 ^ schedule.strategy1.val) |
                      (oldStrategy->dispStrategy2 ^ schedule.strategy2.val)) > 0) || !oldStrategy->applied;
  bool setControl = (control.bits.fbStallStEn == 1 && control.val != oldStrategy->kernelControl);
  bool setMask = (oldStrategy->dispMask != cuMask.cu_mask) || !oldStrategy->applied;
  bool keepDisp = pcclParamForceDefaultDisp();
  bool keepMask = pcclParamForceDefaultCeMask();
  setStrategy |= oldStrategy->strategyIgnored && !keepDisp;
  setMask |= oldStrategy->maskIgnored && !keepMask;

  hggcEitInterface& eit = hggcEitInterface::getInstance();
  auto setDriverAttributeSm89 = [&](HGeitFuncAttribute attr, void* data, uint32_t size) -> hggcError_t {
    return eit.wrapHggcEitFuncSetAttribute(fn, attr, data, size);
  };
  if (setStrategy) {
    if (!keepDisp) {
      HGGCCHECK(setDriverAttributeSm89((HGeitFuncAttribute)ppuEitFuncAttributeDispatchStrategy,
                                       &schedule, sizeof(schedule)));
    }
    oldStrategy->strategyIgnored = keepDisp;
    oldStrategy->dispStrategy = schedule.strategy.val;
    oldStrategy->dispStrategy1 = schedule.strategy1.val;
    oldStrategy->dispStrategy2 = schedule.strategy2.val;
  }
  if (setControl) {
    HGGCCHECK(setDriverAttributeSm89((HGeitFuncAttribute)ppuEitFuncAttributeKernelControl, &control, sizeof(control)));
    oldStrategy->kernelControl = control.val;
  }
  if (setMask) {
    if (!keepMask) {
      HGGCCHECK(setDriverAttributeSm89((HGeitFuncAttribute)ppuEitFuncAttributeDispatchCuMask, &cuMask, sizeof(cuMask)));
    }
    oldStrategy->maskIgnored = keepMask;
    oldStrategy->dispMask = cuMask.cu_mask;
  }

  if (dispLogOn && (setStrategy || setControl || setMask)) {
    int device = 0;
    if (hggcGetDevice(&device) == hggcSuccess && device == 0) {
      utilLogDispatchSm89(path, device, key, title,
                          &schedule, oldStrategy->strategyIgnored ? "ignored" : (setStrategy ? "applied" : "cached"),
                          &control, setControl ? "applied" : "cached",
                          &cuMask, oldStrategy->maskIgnored ? "ignored" : (setMask ? "applied" : "cached"));
    }
  }
  oldStrategy->applied = true;
  return ncclSuccess;
}

static ncclResult_t configureUserStrategySm89(int device, const pcclxKernelDispatchConfig_t* config,
    ncclFuncDispatchStrategy& newStrategy) {
  const int cuMaskPolicy = config->policy;
  const char* bytes = reinterpret_cast<const char*>(config);
  decltype(config->sm89) args;
  int sm;
  memcpy(&sm, bytes + offsetof(pcclxKernelDispatchConfig_t, sm80.sm), sizeof(sm));
  if (sm == 89) {
    memcpy(&args, bytes + offsetof(pcclxKernelDispatchConfig_t, sm89), sizeof(args));
  } else {
    args = {0, config->oneBatchPerCe, config->tbPerCu, config->cuMask, config->d2dDispPingPongEn, {}};
  }
  uint64_t cuMask = args.cuMask;
  switch (cuMaskPolicy) {
    case PCCLX_KERNEL_DISPATCH_AUTO:        NCCLCHECK(utilQueryAutoCuMaskSm89(device, &cuMask)); break;
    case PCCLX_KERNEL_DISPATCH_DRV_DEFAULT: cuMask = 0; break;
    default: break;
  }
  ppuDispatchStrategySm89 schedule = {0};
  schedule.strategy.bits.tbPerCu = utilUserDispatchValue("tbPerCu", args.tbPerCu, MIN_TB_PER_CU, MAX_TB_PER_CU, 1);
  schedule.strategy.bits.oneBatchPerCe =
      utilUserDispatchValue("oneBatchPerCe", args.oneBatchPerCe, 0, MAX_ONE_BATCH_PER_CE, 1);
  schedule.strategy.bits.d2dDispPingPongEn = utilUserDispatchValue("d2dDispPingPongEn", args.d2dDispPingPongEn,
                                                              0, MAX_D2D_DISP_PING_PONG_EN, 0);
  schedule.strategy1.bits.traverseYStep = 1;
  schedule.strategy1.bits.traverseXStep = 1;
  ppuKernelControlSm89 control = {0};
  configureDispatchEnvSm89(&schedule, &control, &cuMask);
  newStrategy.dispStrategy = schedule.strategy.val;
  newStrategy.dispStrategy1 = schedule.strategy1.val;
  newStrategy.dispStrategy2 = schedule.strategy2.val;
  newStrategy.kernelControl = control.val;
  newStrategy.dispMask = cuMask;
  return ncclSuccess;
}

// Keep the host symbol for logging and pass the same resolved handle to both
// the cache and EIT. A symbol may resolve differently in another context.
static ncclResult_t utilResolveDispatchFunctionSm89(pcclDispatchFunc* fn, uint32_t kernelControl) {
  if (!fn->handle && hggcEitInterface::getInstance().checkDispatchExtTable()) {
    hggcFunction_t handle = nullptr;
    const hggcError_t status = hggcGetFuncBySymbol(&handle, fn->symbol);
    if (status == hggcSuccess && handle) {
      fn->handle = reinterpret_cast<HGfunction>(handle);
    } else {
      // A fully suppressed configuration previously needed no function handle.
      // Preserve its cached launch fields and ignored logs separately from EIT handles.
      const ppuKernelControlSm89 control = {.val = kernelControl};
      if (control.bits.fbStallStEn || !pcclParamForceDefaultDisp() || !pcclParamForceDefaultCeMask()) {
        HGGCCHECK(status);
        ERROR("Dispatch: SM89 lookup returned a null handle for kernel symbol %p", fn->symbol);
        return ncclInvalidUsage;
      }
      if (status != hggcSuccess) (void)hggcGetLastError();
    }
  }
  return ncclSuccess;
}

static ncclResult_t applyLegacySm89(const void* func, ncclDispatchStrategy defaultStrategy, const char* funcName,
    dispatchInfo dInfo, dispatchStrategyExAD* launchConfig) {
  struct ncclFuncDispatchStrategy newStrategy = {};
  newStrategy.launchConfig = defaultStrategy.launchConfig;
  newStrategy.dispStrategy = defaultStrategy.dispStrategy;
  newStrategy.dispStrategy1 = defaultStrategy.dispStrategy1;
  newStrategy.dispStrategy2 = defaultStrategy.dispStrategy2;
  newStrategy.kernelControl = defaultStrategy.kernelControl;
  newStrategy.dispMask = defaultStrategy.dispMask[CeNumIdxDefault_t];
  struct pcclDispatchFunc fn = {func, NULL};
  int device = 0;
  HGGCCHECK(hggcGetDevice(&device));
  ncclResult_t result = utilResolveDispatchFunctionSm89(&fn, newStrategy.kernelControl);
  if (result != ncclSuccess) return result;
  std::lock_guard<std::mutex> lk(g_dispCacheLock);
  ncclFuncDispatchStrategy* oldStrategy = utilLookupDispatchEntry(device, fn.handle, &result, fn.symbol);
  if (!oldStrategy) return result;
  NCCLCHECK(syncKernelAttributesSm89("legacy", &fn, funcName, &newStrategy, oldStrategy));
  if (launchConfig) *launchConfig = oldStrategy->launchConfig;
  return ncclSuccess;
}

static ncclResult_t applyUserSm89(const pcclDispatchFunc* fn, const char* policyName, int device,
    const pcclxKernelDispatchConfig_t* config) {
  if (!hggcEitInterface::getInstance().checkDispatchExtTable()) {
    ERROR("Dispatch: SM89 EIT kernel attribute setter unavailable");
    return ncclInvalidUsage;
  }
  struct ncclFuncDispatchStrategy newStrategy = {};
  ncclResult_t result = configureUserStrategySm89(device, config, newStrategy);
  if (result != ncclSuccess) return result;
  pcclDispatchFunc target = *fn;
  result = utilResolveDispatchFunctionSm89(&target, newStrategy.kernelControl);
  if (result != ncclSuccess) return result;
  std::lock_guard<std::mutex> lk(g_dispCacheLock);
  ncclFuncDispatchStrategy* oldStrategy = utilLookupDispatchEntry(device, target.handle, &result, target.symbol);
  if (!oldStrategy) return result;
  return syncKernelAttributesSm89("user", &target, policyName, &newStrategy, oldStrategy);
}

const DispatchOps dispatchSm89 = {89, initLegacyDispatchDefaultsSm89, applyLegacySm89, applyUserSm89};
