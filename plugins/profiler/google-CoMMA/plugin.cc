/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/types.h>

#include "pccl_internal.h"
#include "pccl_profiler.h"

typedef ncclProfilerEventState_t ncclProfilerEventState_v4_t;
#include "pccl/profiler_v4.h"

extern "C" {
extern ncclProfiler_v4_t ncclProfiler_v4;
}

namespace {

constexpr int kSupportedV4EventMask =
  ncclProfileGroup |
  ncclProfileColl |
  ncclProfileP2p |
  ncclProfileProxyOp |
  ncclProfileProxyStep |
  ncclProfileProxyCtrl |
  ncclProfileKernelCh |
  ncclProfileNetPlugin;

static_assert((kSupportedV4EventMask & ~0xFF) == 0,
              "v4 event mask bits must fit in uint8_t descriptor type");

// Upstream NCCL ncclDebugLogLevel numeric values (differ from PCCL because
// PCCL inserts PCCL_LOG_VERBOSE=4 before PCCL_LOG_ABORT=5 and PCCL_LOG_TRACE=6).
constexpr unsigned int kNcclLogNone = 0;
constexpr unsigned int kNcclLogVersion = 1;
constexpr unsigned int kNcclLogWarn = 2;
constexpr unsigned int kNcclLogInfo = 3;
constexpr unsigned int kNcclLogAbort = 4;
constexpr unsigned int kNcclLogTrace = 5;

// Upstream NCCL ncclDebugLogSubSys bit positions (differ from PCCL above bit 7).
constexpr unsigned long kNcclSubSysInit = 1UL << 0;
constexpr unsigned long kNcclSubSysColl = 1UL << 1;
constexpr unsigned long kNcclSubSysP2p = 1UL << 2;
constexpr unsigned long kNcclSubSysShm = 1UL << 3;
constexpr unsigned long kNcclSubSysNet = 1UL << 4;
constexpr unsigned long kNcclSubSysGraph = 1UL << 5;
constexpr unsigned long kNcclSubSysTuning = 1UL << 6;
constexpr unsigned long kNcclSubSysEnv = 1UL << 7;
constexpr unsigned long kNcclSubSysAlloc = 1UL << 8;
constexpr unsigned long kNcclSubSysCall = 1UL << 9;
constexpr unsigned long kNcclSubSysProxy = 1UL << 10;
constexpr unsigned long kNcclSubSysBootstrap = 1UL << 12;
constexpr unsigned long kNcclSubSysReg = 1UL << 13;
constexpr unsigned long kNcclSubSysProfile = 1UL << 14;
constexpr unsigned long kNcclSubSysRas = 1UL << 15;
constexpr unsigned long kNcclSubSysDestroy = 1UL << 16;

ncclDebugLogger_t gPcclLogFn = nullptr;

unsigned long mapNcclSubSysToPccl(unsigned long ncclFlags) {
  if (ncclFlags == ~0UL || ncclFlags == 0xFFFFFFFFUL) {
    return static_cast<unsigned long>(PCCL_ALL);
  }
  unsigned long pcclFlags = 0;
  if (ncclFlags & kNcclSubSysInit) pcclFlags |= PCCL_INIT;
  if (ncclFlags & kNcclSubSysColl) pcclFlags |= PCCL_COLL;
  if (ncclFlags & kNcclSubSysP2p) pcclFlags |= PCCL_P2P;
  if (ncclFlags & kNcclSubSysShm) pcclFlags |= PCCL_SHM;
  if (ncclFlags & kNcclSubSysNet) pcclFlags |= PCCL_NET;
  if (ncclFlags & kNcclSubSysGraph) pcclFlags |= PCCL_GRAPH;
  if (ncclFlags & kNcclSubSysTuning) pcclFlags |= PCCL_TUNING;
  if (ncclFlags & kNcclSubSysEnv) pcclFlags |= PCCL_ENV;
  if (ncclFlags & kNcclSubSysAlloc) pcclFlags |= PCCL_ALLOC;
  if (ncclFlags & kNcclSubSysCall) pcclFlags |= PCCL_CALL;
  if (ncclFlags & kNcclSubSysProxy) pcclFlags |= PCCL_PROXY;
  if (ncclFlags & kNcclSubSysBootstrap) pcclFlags |= PCCL_BOOTSTRAP;
  if (ncclFlags & kNcclSubSysReg) pcclFlags |= PCCL_REG;
  if (ncclFlags & kNcclSubSysProfile) pcclFlags |= PCCL_PROFILE;
  if (ncclFlags & kNcclSubSysRas) pcclFlags |= PCCL_RAS;
  if (ncclFlags & kNcclSubSysDestroy) pcclFlags |= PCCL_DESTROY;
  if (pcclFlags == 0 && ncclFlags != 0) {
    pcclFlags = PCCL_PROFILE;
  }
  return pcclFlags;
}

void commaLogBridge(ncclDebugLogLevel level, unsigned long flags,
                    const char* file, int line, const char* fmt, ...) {
  ncclDebugLogger_t logfn = __atomic_load_n(&gPcclLogFn, __ATOMIC_ACQUIRE);
  if (logfn == nullptr) {
    return;
  }

  pcclDebugLogLevel pcclLevel;
  switch (static_cast<unsigned int>(level)) {
    case kNcclLogNone:
      return;
    case kNcclLogVersion:
      pcclLevel = PCCL_LOG_VERSION;
      break;
    case kNcclLogWarn:
      pcclLevel = PCCL_LOG_WARN;
      break;
    case kNcclLogInfo:
      pcclLevel = PCCL_LOG_INFO;
      break;
    case kNcclLogAbort:
      pcclLevel = PCCL_LOG_ABORT;
      break;
    case kNcclLogTrace:
      pcclLevel = PCCL_LOG_TRACE;
      break;
    default:
      pcclLevel = PCCL_LOG_INFO;
      break;
  }

  const unsigned long pcclFlags = mapNcclSubSysToPccl(flags);
  // CoMMA's NcclLogger passes a pre-formatted Rust string directly in `fmt`
  // with no variadic arguments; forward via "%s" to prevent format-string UB.
  logfn(pcclLevel, pcclFlags, file ? file : "<unknown>", line,
        "%s", fmt ? fmt : "");
}

// Map PCCL's "pccl*" datatype strings to static "nccl*" literals expected by
// CoMMA's byte-size lookup. Returned literals have static storage duration so
// CoMMA's asynchronous daemon thread can safely dereference them after return.
const char* mapPcclDatatypeToNccl(const char* datatype) {
  if (datatype == nullptr) {
    return nullptr;
  }
  if (datatype[0] == 'p' && datatype[1] == 'c' &&
      datatype[2] == 'c' && datatype[3] == 'l') {
    const char* suffix = datatype + 4;
    if (strcmp(suffix, "Int8") == 0) return "ncclInt8";
    if (strcmp(suffix, "Uint8") == 0) return "ncclUint8";
    if (strcmp(suffix, "Int32") == 0) return "ncclInt32";
    if (strcmp(suffix, "Uint32") == 0) return "ncclUint32";
    if (strcmp(suffix, "Int64") == 0) return "ncclInt64";
    if (strcmp(suffix, "Uint64") == 0) return "ncclUint64";
    if (strcmp(suffix, "Float16") == 0) return "ncclFloat16";
    if (strcmp(suffix, "Float32") == 0) return "ncclFloat32";
    if (strcmp(suffix, "Float64") == 0) return "ncclFloat64";
    if (strcmp(suffix, "Bfloat16") == 0) return "ncclBfloat16";
    if (strcmp(suffix, "Float8e4m3") == 0) return "ncclFloat8e4m3";
    if (strcmp(suffix, "Float8e5m2") == 0) return "ncclFloat8e5m2";
  }
  return datatype;
}

ncclResult_t commaProfilerInit(void** context, uint64_t commId,
                               int* eActivationMask, const char* commName,
                               int nNodes, int nranks, int rank,
                               ncclDebugLogger_t logfn) {
  if (context == nullptr || eActivationMask == nullptr) {
    return ncclInvalidArgument;
  }
  if (ncclProfiler_v4.init == nullptr) {
    return ncclInternalError;
  }
  if (logfn != nullptr) {
    __atomic_store_n(&gPcclLogFn, logfn, __ATOMIC_RELEASE);
  }
  int mask = 0;
  ncclResult_t ret = ncclProfiler_v4.init(
    context, &mask, commName, commId, nNodes, nranks, rank,
    logfn ? commaLogBridge : nullptr);
  if (ret == ncclSuccess) {
    *eActivationMask = mask & kSupportedV4EventMask;
  }
  return ret;
}

ncclResult_t commaProfilerStartEvent(void* context, void** eHandle,
                                     ncclProfilerEventDescr_v5_t* eDescr) {
  if (eHandle == nullptr) {
    return ncclSuccess;
  }
  *eHandle = nullptr;
  if (eDescr == nullptr || ncclProfiler_v4.startEvent == nullptr) {
    return ncclSuccess;
  }

  ncclProfilerEventDescr_v4_t eDescrV4 = {};
  eDescrV4.type = static_cast<uint8_t>(eDescr->type);
  eDescrV4.parentObj = eDescr->parentObj;
  eDescrV4.rank = eDescr->rank;

  switch (eDescr->type) {
    case ncclProfileGroup:
      break;
    case ncclProfileColl:
      eDescrV4.parentObj = eDescr->coll.parentGroup;
      eDescrV4.coll.seqNumber = eDescr->coll.seqNumber;
      eDescrV4.coll.func = eDescr->coll.func;
      eDescrV4.coll.sendBuff = eDescr->coll.sendBuff;
      eDescrV4.coll.recvBuff = eDescr->coll.recvBuff;
      eDescrV4.coll.count = eDescr->coll.count;
      eDescrV4.coll.root = eDescr->coll.root;
      eDescrV4.coll.datatype = mapPcclDatatypeToNccl(eDescr->coll.datatype);
      eDescrV4.coll.nChannels = eDescr->coll.nChannels;
      eDescrV4.coll.nWarps = 0;
      eDescrV4.coll.algo = eDescr->coll.algo;
      eDescrV4.coll.proto = eDescr->coll.proto;
      break;
    case ncclProfileP2p:
      eDescrV4.parentObj = eDescr->p2p.parentGroup;
      eDescrV4.p2p.func = eDescr->p2p.func;
      eDescrV4.p2p.buff = eDescr->p2p.buff;
      eDescrV4.p2p.datatype = mapPcclDatatypeToNccl(eDescr->p2p.datatype);
      eDescrV4.p2p.count = eDescr->p2p.count;
      eDescrV4.p2p.peer = eDescr->p2p.peer;
      eDescrV4.p2p.nChannels = eDescr->p2p.nChannels;
      break;
    case ncclProfileProxyOp:
      eDescrV4.proxyOp.pid = eDescr->proxyOp.pid;
      eDescrV4.proxyOp.channelId = eDescr->proxyOp.channelId;
      eDescrV4.proxyOp.peer = eDescr->proxyOp.peer;
      eDescrV4.proxyOp.nSteps = eDescr->proxyOp.nSteps;
      eDescrV4.proxyOp.chunkSize = eDescr->proxyOp.chunkSize;
      eDescrV4.proxyOp.isSend = eDescr->proxyOp.isSend;
      break;
    case ncclProfileProxyStep:
      eDescrV4.proxyStep.step = eDescr->proxyStep.step;
      break;
    case ncclProfileProxyCtrl:
      break;
    case ncclProfileKernelCh:
      eDescrV4.kernelCh.channelId = eDescr->kernelCh.channelId;
      eDescrV4.kernelCh.pTimer = eDescr->kernelCh.pTimer;
      break;
    case ncclProfileNetPlugin:
      eDescrV4.netPlugin.id = eDescr->netPlugin.id;
      eDescrV4.netPlugin.data = eDescr->netPlugin.data;
      break;
    // v5 API-level and kernel-launch events are not part of profiler v4.
    case ncclProfileGroupApi:
    case ncclProfileCollApi:
    case ncclProfileP2pApi:
    case ncclProfileKernelLaunch:
    default:
      return ncclSuccess;
  }

  return ncclProfiler_v4.startEvent(context, eHandle, &eDescrV4);
}

ncclResult_t commaProfilerStopEvent(void* eHandle) {
  if (eHandle == nullptr || ncclProfiler_v4.stopEvent == nullptr) {
    return ncclSuccess;
  }
  return ncclProfiler_v4.stopEvent(eHandle);
}

ncclResult_t commaProfilerRecordEventState(
    void* eHandle, ncclProfilerEventState_v5_t eState,
    ncclProfilerEventStateArgs_v5_t* eStateArgs) {
  if (eHandle == nullptr || ncclProfiler_v4.recordEventState == nullptr) {
    return ncclSuccess;
  }

  ncclProfilerEventStateArgs_v4_t eStateArgsV4 = {};
  switch (eState) {
    case ncclProfilerProxyOpInProgress_v4:
      break;
    case ncclProfilerProxyStepSendGPUWait:
    case ncclProfilerProxyStepSendPeerWait_v4:
    case ncclProfilerProxyStepSendWait:
    case ncclProfilerProxyStepRecvWait:
    case ncclProfilerProxyStepRecvFlushWait:
    case ncclProfilerProxyStepRecvGPUWait:
      if (eStateArgs == nullptr) return ncclSuccess;
      eStateArgsV4.proxyStep.transSize = eStateArgs->proxyStep.transSize;
      break;
    case ncclProfilerProxyCtrlIdle:
    case ncclProfilerProxyCtrlActive:
    case ncclProfilerProxyCtrlSleep:
    case ncclProfilerProxyCtrlWakeup:
    case ncclProfilerProxyCtrlAppend:
    case ncclProfilerProxyCtrlAppendEnd:
      if (eStateArgs == nullptr) return ncclSuccess;
      eStateArgsV4.proxyCtrl.appendedProxyOps = eStateArgs->proxyCtrl.appendedProxyOps;
      break;
    case ncclProfilerNetPluginUpdate:
      if (eStateArgs == nullptr) return ncclSuccess;
      eStateArgsV4.netPlugin.data = eStateArgs->netPlugin.data;
      break;
    case ncclProfilerKernelChStop:
      if (eStateArgs == nullptr) return ncclSuccess;
      eStateArgsV4.kernelCh.pTimer = eStateArgs->kernelCh.pTimer;
      break;
    default:
      return ncclSuccess;
  }

  return ncclProfiler_v4.recordEventState(
    eHandle, static_cast<ncclProfilerEventState_v4_t>(eState), &eStateArgsV4);
}

ncclResult_t commaProfilerFinalize(void* context) {
  if (context == nullptr || ncclProfiler_v4.finalize == nullptr) {
    return ncclSuccess;
  }
  return ncclProfiler_v4.finalize(context);
}

}  // namespace

extern "C" {
__attribute__((visibility("default"))) ncclProfiler_v5_t pcclProfiler_v5 = {
  "Google-CoMMA",
  commaProfilerInit,
  commaProfilerStartEvent,
  commaProfilerStopEvent,
  commaProfilerRecordEventState,
  commaProfilerFinalize,
};
}
