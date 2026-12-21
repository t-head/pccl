//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#include <map>
#include <tuple>
#include "dispatch_internal.h"
#include "comm.h"

PCCL_PARAM(CuMask,                  "CU_MASK",                 -2);
PCCL_PARAM(TraverseYStep,           "TRAVERSE_Y_STEP",         -2);
PCCL_PARAM(DispMode,                "DISP_MODE",               -2);
PCCL_PARAM(TbPerCu,                 "TB_PER_CU",               -2);
PCCL_PARAM(OneBatchPerCe,           "ONE_BATCH_PER_CE",        -2);

// Sm80 only.
PCCL_PARAM(DispatchTunerEn,         "DISPATCH_TUNER_EN",        1);
PCCL_PARAM(CeMask,                  "CE_MASK",                 -2);

// Sm89 only.
PCCL_PARAM(ForceDefaultCeMask,      "FORCE_DEFAULT_CE_MASK",    0);
PCCL_PARAM(ForceDefaultDisp,        "FORCE_DEFAULT_DISP",       0);
PCCL_PARAM(SubDispatchEn,           "SUB_DISPATCH_EN",         -2);  // Legacy launch only.
PCCL_PARAM(StartCeEn,               "START_CE_EN",             -2);
PCCL_PARAM(TraverseXStep,           "TRAVERSE_X_STEP",         -2);
PCCL_PARAM(LastRoundEn,             "LAST_ROUND_EN",           -2);
PCCL_PARAM(LastRoundOnetbPerCe,     "LAST_ROUND_ONETB_PER_CE", -2);
PCCL_PARAM(FbStallStEn,             "FB_STALL_ST_EN",          -2);
PCCL_PARAM(FbStallStType,           "FB_STALL_ST_TYPE",        -2);
PCCL_PARAM(BlockAgeEn,              "BLOCK_AGE_EN",            -2);

// Layout overrides for the legacy CU mask.
PCCL_PARAM(CeNumPerDie,             "CE_NUM_PER_DIE",          -2);
PCCL_PARAM(CuNumPerCe,              "CU_NUM_PER_CE",           -2);

PCCL_PARAM(JumpDim,                 "JUMP_DIM",                -2);
PCCL_PARAM(SkewEn,                  "SKEW_EN",                 -2);
PCCL_PARAM(WaitEn,                  "WAIT_EN",                 -2);
PCCL_PARAM(D2dDispPingPongEn,       "D2D_DISP_PING_PONG_EN",   -2);
PCCL_PARAM(StartCeId,               "START_CE_ID",             -2);
PCCL_PARAM(PreAllocEn,              "PRE_ALLOC_EN",            -2);
PCCL_PARAM(LastRoundTbPerCu,        "LAST_ROUND_TB_PER_CU",    -2);
PCCL_PARAM(LastRoundBeginNumber,    "LAST_ROUND_BEGIN_NUMBER", -2);

// NOTE: First-match priority. The table is searched linearly from top to bottom.
// Place specialized rules (more constraints) at the top, and generic rules (wildcards) at the bottom.
static const SmResourceRule g_smResConfigList[] = {
    //                 Condition                         |                        Policy
    // compCap |  ppuType     | nRanks |      rmtType    |          Level         | CU/CE | CE/Die| MaxCh |
    { 89,       _ZW_M890P,      4,      PCCL_ICNLINK_PPU, {SM_POLICY_LAYOUT_FIXED,  3,      4,    24, }},
    { 89,       _ZW_M890P,     -1,      PCCL_ICNLINK_ANY, {SM_POLICY_LAYOUT_FIXED,  3,      4,    16, }},
    { 89,       _PPU_TYPE_ANY, -1,      PCCL_ICNLINK_ANY, {SM_POLICY_RES_LIMITED,  -1,     -1,    16, }}
};

template<typename T>
inline bool utilMatchesResource(T configVal, T runtimeVal) {
    return (configVal == (T)-1) || (configVal == runtimeVal);
}

ncclResult_t initSmResourcesConfig(ncclComm_t comm) {
  // Only Sm89 uses a communicator resource profile.
  if (comm->compCap < 89) return ncclSuccess;
  for (const auto& entry : g_smResConfigList) {
    if (utilMatchesResource<int>(entry.compCap, comm->compCap) &&
        utilMatchesResource<PPU_TYPE>(entry.ppuType, comm->ppuType) &&
        utilMatchesResource<int>(entry.nRanks, comm->nRanks) &&
        utilMatchesResource<pcclICNRemoteDeviceType_t>(entry.icnRmtType, comm->icnRmtType)) {
      comm->smResConfig.defaultMaxChannelNum = entry.config.defaultMaxChannelNum;
      comm->smResConfig.smResourcePolicy = entry.config.smResourcePolicy;
      if (comm->smResConfig.smResourcePolicy == SM_POLICY_LAYOUT_FIXED) {
        comm->smResConfig.cuNumUsePerCe = entry.config.cuNumUsePerCe;
        comm->smResConfig.ceNumUsePerDie = entry.config.ceNumUsePerDie;
      }
      break;
    }
  }
  // check env setting
  int envCesPerDie = pcclParamCeNumPerDie();
  int envCusPerCe = pcclParamCuNumPerCe();
  if (envCesPerDie > 0 && envCusPerCe > 0) {
    comm->smResConfig.smResourcePolicy = SM_POLICY_LAYOUT_FIXED;
    comm->smResConfig.ceNumUsePerDie = envCesPerDie;
    comm->smResConfig.cuNumUsePerCe = envCusPerCe;
  }
  return ncclSuccess;
}

bool utilHasDispatchEit() {
  if (hggcEitInterface::getInstance().checkDispatchExtTable()) return true;
  static std::once_flag reported;
  std::call_once(reported, []() { WARN("Dispatch: EIT kernel attribute setter unavailable"); });
  return false;
}

const char kDispDashes[] = "--------------------------------------------------------------------------------";

static void utilAppendLogSeparator(char* b, int cap, int* off) {
  if (*off >= cap - 1) return;
  *off += snprintf(b + *off, std::max(0, cap - *off), "  +%.*s+%.*s+%.*s+\n",
                   9, kDispDashes, 10, kDispDashes, 62, kDispDashes);
}

// Word-wrap the fields into the box so a long field list stays inside the frame.
static void utilAppendLogRow(char* b, int cap, int* off, const char* state, const char* reg, const char* fields) {
  const int W = 60;
  int n = (int)strlen(fields), start = 0, first = 1;
  do {
    if (*off >= cap - 1) break;
    int end = (n - start <= W) ? n : start + W;
    if (end < n) { int brk = end; while (brk > start && fields[brk] != ' ') brk--; if (brk > start) end = brk; }
    *off += snprintf(b + *off, std::max(0, cap - *off), "  | %-7s | %-8s | %-*.*s |\n",
                     first ? state : "", first ? reg : "", W, end - start, fields + start);
    first = 0;
    for (start = end; start < n && fields[start] == ' '; start++) {}
  } while (start < n);
}

void utilLogDispatchRows(const char* path, int device, const void* kernel, int compCap, const char* title,
                         const DispatchLogRow* rows, int nRows) {
  char tbl[2048];
  int off = snprintf(tbl, sizeof(tbl), "\n");
  utilAppendLogSeparator(tbl, sizeof(tbl), &off);
  off += snprintf(tbl + off, std::max(0, (int)sizeof(tbl) - off), "  | %-7s | %-8s | %-60s |\n",
                  "state", "register", "fields");
  utilAppendLogSeparator(tbl, sizeof(tbl), &off);
  for (int i = 0; i < nRows; i++) utilAppendLogRow(tbl, sizeof(tbl), &off, rows[i].state, rows[i].reg, rows[i].fields);
  utilAppendLogSeparator(tbl, sizeof(tbl), &off);
  VERBOSE(NCCL_TUNING, "Dispatch config: %s dev %d kernel %p sm%d %s%s", path, device, kernel, compCap, title, tbl);
}

// Process-wide dispatch mirror shared by the legacy and user paths, keyed by
// (device, kernel symbol or handle). Hold g_dispCacheLock for all entry access;
// invalidation erases entries, so entry pointers must not escape the lock.
// Comm init invalidates the mirror in case device attributes have been reset.
// A fresh entry has applied == false, forcing strategy/mask initialization even
// for zero values, unless force-default overrides suppress the driver writes.
std::mutex g_dispCacheLock;
using KernelKey = std::tuple<int, bool, const void*>;  // device, symbol-only, identity
struct DispatchCacheEntry {
  ncclFuncDispatchStrategy attributes{};
  const void* lastSymbol = nullptr;
};
static std::map<KernelKey, DispatchCacheEntry> g_dispCache;
// An unresolved Sm80 symbol can refer to any cached driver function on this
// device. Drop its mirror after the first successful symbol-only attribute write.
void utilInvalidateDeviceDispatchEntries(int device) {
  for (auto it = g_dispCache.begin(); it != g_dispCache.end(); ) {
    if (std::get<0>(it->first) == device) it = g_dispCache.erase(it);
    else ++it;
  }
}

ncclResult_t invalidateDispatchStrategyCache() {
  std::lock_guard<std::mutex> lk(g_dispCacheLock);
  g_dispCache.clear();
  return ncclSuccess;
}

ncclFuncDispatchStrategy* utilLookupDispatchEntry(int device, const void* handle, ncclResult_t* res,
                                                  const void* symbol) {
  const void* key = handle ? handle : symbol;
  try {
    auto& entry = g_dispCache[{device, handle == nullptr, key}];
    if (handle && symbol && entry.lastSymbol != symbol) {
      // A new host symbol may denote a newly loaded kernel reusing this handle.
      // Keep a handle-only caller's mirror when its first symbol is identified.
      if (entry.lastSymbol) entry.attributes = {};
      entry.lastSymbol = symbol;
    }
    return &entry.attributes;
  } catch (const std::bad_alloc&) {
    WARN("Dispatch: mirror entry allocation failed (kernel %p, dev %d)", key, device);
    *res = ncclSystemError;
    return NULL;
  }
}

const DispatchOps* utilFindDispatchOps(int sm) {
  static const DispatchOps* const table[] = {&dispatchSm80, &dispatchSm89};
  for (const DispatchOps* ops : table) {
    if (ops->sm == sm) return ops;
  }
  return nullptr;
}

ncclResult_t initLegacyDispatchDefaults(ncclComm_t comm, int nDies) {
  const DispatchOps* ops = utilFindDispatchOps(comm->compCap);
  return ops ? ops->initLegacyDefaults(comm, nDies) : ncclSuccess;
}
