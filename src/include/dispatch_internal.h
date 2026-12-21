//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#ifndef PCCL_DISPATCH_INTERNAL_H_
#define PCCL_DISPATCH_INTERNAL_H_

#include "core.h"
#include "drv_extension.h"
#include "pccl_device/kernel_dispatch.h"
#include <mutex>

// Internal dispatch naming conventions
//
// init*       Prepares communicator defaults, resource profiles, or other initial state.
// apply*      Coordinates a runtime dispatch request through configuration and attribute sync.
// configure*  Fills in-memory strategy fields from inputs, defaults, or environment overrides.
// sync*       Compares the requested attributes with cached state and handles driver writes and cache updates.
// set*        Submits an attribute to the driver. SDK wrappers may retain their wrapHggc* names.
// util*       Handles a focused operation such as resource queries, mask encoding, cache lookup, or logging.
struct DispatchOps {
  int sm;
  ncclResult_t (*initLegacyDefaults)(ncclComm_t comm, int nDies);
  ncclResult_t (*applyLegacy)(const void* func, ncclDispatchStrategy defaults, const char* name,
                              dispatchInfo info, dispatchStrategyExAD* launch);
  ncclResult_t (*applyUser)(const pcclDispatchFunc* fn, const char* policyName, int device,
                            const pcclxKernelDispatchConfig_t* config);
};

extern const DispatchOps dispatchSm80, dispatchSm89;
const DispatchOps* utilFindDispatchOps(int sm);

// Entries and the returned pointers are protected by this lock, including during invalidation.
extern std::mutex g_dispCacheLock;
// When the driver handle is known it is the shared identity for both API forms.
// A null handle selects separate symbol-only bookkeeping for a suppressed write.
ncclFuncDispatchStrategy* utilLookupDispatchEntry(int device, const void* handle, ncclResult_t* result,
                                                  const void* symbol = nullptr);
void utilInvalidateDeviceDispatchEntries(int device);
bool utilHasDispatchEit();
inline unsigned int utilUserDispatchValue(const char* name, int value, int lo, int hi, unsigned int fallback) {
  if (value == -1) return fallback;
  if (value < lo || value > hi) {
    WARN("Dispatch: user %s=%d out of range [%d, %d], keep default %u", name, value, lo, hi, fallback);
    return fallback;
  }
  return (unsigned int)value;
}

struct DispatchLogRow {
  const char* state;
  const char* reg;
  const char* fields;
};

void utilLogDispatchRows(const char* path, int device, const void* kernel, int sm, const char* title,
                         const DispatchLogRow* rows, int nRows);

int64_t pcclParamCuMask();
int64_t pcclParamTraverseYStep();
int64_t pcclParamDispMode();
int64_t pcclParamTbPerCu();
int64_t pcclParamOneBatchPerCe();

// Sm80 only.
int64_t pcclParamDispatchTunerEn();
int64_t pcclParamCeMask();

// Sm89 only.
int64_t pcclParamForceDefaultCeMask();
int64_t pcclParamForceDefaultDisp();
int64_t pcclParamSubDispatchEn();  // Legacy launch only.
int64_t pcclParamStartCeEn();
int64_t pcclParamTraverseXStep();
int64_t pcclParamLastRoundEn();
int64_t pcclParamLastRoundOnetbPerCe();
int64_t pcclParamFbStallStEn();
int64_t pcclParamFbStallStType();
int64_t pcclParamBlockAgeEn();
int64_t pcclParamJumpDim();
int64_t pcclParamSkewEn();
int64_t pcclParamWaitEn();
int64_t pcclParamD2dDispPingPongEn();
int64_t pcclParamStartCeId();
int64_t pcclParamPreAllocEn();
int64_t pcclParamLastRoundTbPerCu();
int64_t pcclParamLastRoundBeginNumber();

#endif
