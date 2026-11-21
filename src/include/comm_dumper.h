/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_COMM_DUMPER_H_
#define PCCL_COMM_DUMPER_H_
#include <string.h>
#include "pccl_internal.h"
#include "devcomm.h"
#include "drv_extension.h"
#include "hggc_runtime.h"
#include "ras_history.h"

struct rasDiagRingOperation;
struct rasDiagChannel;
struct KernelInfoMonitor;

#define COMM_DUMP_MASK_BITS 4
typedef enum {
  DUMP_NONE = 0x0,
  DUMP_ROUGH = 0x1,
  DUMP_RAW = 0x2,
  DUMP_BUFFER = 0x4,
  DUMP_HWINFO = 0x8
} pcclCommDumpMaskType;

// Optional sink for diag-tier hot values produced as a byproduct of the dump
// path.  Lets RAS hang-check piggyback on the dump's already-issued device
// reads (per-channel kernel indices and per-peer head/tail/devStep) instead
// of running a second device-IO pass.  Any callback may be null.  Invocation
// order per dumped comm: initRankDiagHeader -> for each channel { collectChannelState -> for
// each connected (peer, connector, direction) { collectPeerConn } } -> finalizeRankDiagHeader.
// collectChannelState also receives retained operation metadata. collectChannelEnd
// verifies the start/completion window after peer reads for both text and wire output.
//
// collectChannelState arguments:
//  - kernelIndex: latest channel submission; operation->kernelIndex owns the counters.
//  - operation: optional retained Ring metadata; nullptr leaves Ring attribution unavailable.
//  - devHangReportedKernelIdx / devHangReportedKernelIdxValid: value of
//    hostDevIndexLevel1, the kernelIdx the kernel itself wrote when checkAbort
//    detected a suspected hang.  Sticky; never written = 0 (and Valid=true);
//    Valid=false means the device read failed.
//  - devCompletedKernelIdx / devCompletedKernelIdxValid: value of
//    devIndexLevel1 (stateMonitorLevel==1) or hostDevIndexLevel2 (==2), the
//    kernelIdx of the most recently completed kernel.  0 with Valid=true means
//    no kernel has FINI'd yet on this channel; Valid=false means the read
//    failed.  Each *Valid flag tracks success of its own read independently.
struct pcclCommDiagCollector {
  void* ctx;
  void (*initRankDiagHeader)(void* ctx, ncclComm_t comm);
  void (*collectChannelState)(void* ctx, ncclComm_t comm, int channelId, uint64_t kernelIndex,
                    uint64_t devHangReportedKernelIdx, bool devHangReportedKernelIdxValid,
                    uint64_t devCompletedKernelIdx,    bool devCompletedKernelIdxValid,
                    const rasDiagRingOperation* operation);
  void (*collectPeerConn)(void* ctx, ncclComm_t comm, int channelId, int peerRank,
                 uint8_t connector, uint8_t direction,
                 uint64_t head, uint64_t tail, uint64_t devStep, uint8_t readValid);
  void (*collectChannelEnd)(void* ctx, ncclComm_t comm, uint64_t startedKernelIndex, bool snapshotStable);
  void (*finalizeRankDiagHeader)(void* ctx, ncclComm_t comm);
};

ncclResult_t setCommDumpMaskByStr(const char* usrMaskStr, pcclCommDumpMaskType* dumpMask);
ncclResult_t setCommDumpMaskByVal(const uint32_t usrMaskStr, pcclCommDumpMaskType* dumpMask);

///////////////////////////////////////////////////////////////////////////////
// Device-memory read helpers shared by comm_dumper.cc and comm_state.cc.
///////////////////////////////////////////////////////////////////////////////

// Check pointer accessibility: *lockablePtr = 0 (unlockable), 1 (lockable device), 2 (host).
static inline ncclResult_t checkPtrLockable(const void* devPtr, int* lockablePtr) {
  *lockablePtr = 0;
  if (devPtr == NULL) return ncclSuccess;
  hggcPointerAttributes ptrAttr;
  if (hggcPointerGetAttributes(&ptrAttr, devPtr) != hggcSuccess) return ncclSuccess;
  if (ptrAttr.type == hggcMemoryTypeHost) { *lockablePtr = 2; return ncclSuccess; }
  if (ptrAttr.type != hggcMemoryTypeDevice) return ncclSuccess;

  hggcEitInterface& hggcEit = hggcEitInterface::getInstance();
  HGpointerIpc_attribute ipcAttr;
  if (hggcEit.wrapHggcPointerGetIpcAttribute((HGdeviceptr)devPtr, &ipcAttr) != hggcSuccess)
    return ncclUnhandledHggcError;
  if (ipcAttr == HG_POINTER_IPC_ATTRIBUTE_IMPORTED) return ncclSuccess;
  *lockablePtr = 1;
  return ncclSuccess;
}

// Best-effort single-u64 device read via MemLock; returns 0 on any failure.
static inline uint64_t safeReadDevU64(uint64_t* devPtr, bool* valid = nullptr) {
  if (valid) *valid = false;
  if (devPtr == nullptr) return 0;
  hggcEitInterface& hggcEit = hggcEitInterface::getInstance();
  if (!hggcEit.checkExtTable()) return 0;

  int lockable = 0;
  if (checkPtrLockable(devPtr, &lockable) != ncclSuccess || lockable == 0) return 0;
  if (lockable == 2) { if (valid) *valid = true; return *(volatile uint64_t*)devPtr; }

  void* cpuPtr = nullptr;
  if (hggcEit.wrapHggcMemLock((HGdeviceptr)devPtr, &cpuPtr) != hggcSuccess) return 0;
  if (valid) *valid = cpuPtr != nullptr;
  uint64_t val = (cpuPtr ? *(volatile uint64_t*)cpuPtr : 0);
  hggcEit.wrapHggcMemUnlock((HGdeviceptr)devPtr);
  return val;
}

// Device-memory u64 read via MemDump with validity flag (full u64 range is legitimate).
static inline uint64_t readDevU64(uint64_t* devPtr, bool* outValid) {
  *outValid = false;
  if (devPtr == nullptr) return 0;
  hggcEitInterface& hggcEit = hggcEitInterface::getInstance();
  if (!hggcEit.checkExtTable()) return 0;
  uint64_t idx = 0;
  if (hggcEit.wrapHggcMemDump(&idx, (HGdeviceptr)devPtr, sizeof(uint64_t)) != hggcSuccess) return 0;
  *outValid = true;
  return idx;
}

// The dumpers copy a whole work struct into a stack buffer sized for the
// largest work type, in 16-byte chunks.  Both assumptions are checked here so a
// future work-struct change fails at compile time instead of silently reading
// OOB or overflowing the buffer.
static_assert(sizeof(struct ncclDevWorkCollReg) >= sizeof(struct ncclDevWorkP2p) &&
              sizeof(struct ncclDevWorkCollReg) >= sizeof(struct ncclDevWorkColl) &&
              sizeof(struct ncclDevWorkP2p)  % 16 == 0 &&
              sizeof(struct ncclDevWorkColl) % 16 == 0 &&
              sizeof(struct ncclDevWorkCollReg) % 16 == 0,
              "dump work read assumes work structs are 16-byte multiples and ncclDevWorkCollReg is the largest");

// Bundles the four storage descriptors a dumper needs to locate work structs.
// Passing them as one struct keeps offsetBase and workMask (adjacent uint32_t)
// from being swapped at a call site, which would compile but corrupt offsets.
struct DevWorkStorageRef {
  char* base;
  uint32_t offsetBase;
  uint32_t workMask;
  enum ncclDevWorkStorageType type;
};

// Reassemble one device work struct from its storage into a local 16-byte-aligned
// buffer, replaying uploadWork()'s 16-byte chunk-and-mask layout so a struct that
// wraps the circular Fifo is read from the correct slots instead of past the end
// of workFifoBuf.  Args storage is contiguous, so it is returned in place.
// localBuf must be at least sizeof(ncclDevWorkCollReg) bytes and 16-byte aligned.
// Returns nullptr when the storage descriptor is unusable (null base or a mask
// that is not a valid 16-byte-aligned Fifo mask, e.g. an unwritten device-read
// snapshot) so the caller skips the entry instead of printing garbage.
static inline char* copyDevWorkFromStorage(
    char* localBuf, const struct DevWorkStorageRef& storage,
    uint32_t workOffset, size_t workSize) {
  if (storage.type == ncclDevWorkStorageTypeArgs) return storage.base + workOffset;
  if (storage.base == nullptr || (storage.workMask & 0xf) != 0xf) return nullptr;
  for (size_t chunk = 0; chunk < workSize; chunk += 16) {
    uint32_t chunkOffset = (workOffset + chunk) & storage.workMask;
    memcpy(localBuf + chunk, storage.base + chunkOffset, 16);
  }
  return localBuf;
}

// One host-history copy per communicator capture, shared by text/RAW output
// and every channel decoder. A null records pointer means capture was unavailable.
struct KernelHistorySnapshot {
  KernelInfoMonitor* records = nullptr;
  uint64_t submitted = 0;
  KernelHistorySnapshot() = default;
  ~KernelHistorySnapshot();
  KernelHistorySnapshot(const KernelHistorySnapshot&) = delete;
  KernelHistorySnapshot& operator=(const KernelHistorySnapshot&) = delete;
  ncclResult_t capture(ncclComm_t comm);
};

// Read retained host operation metadata; leave info->valid clear when unsupported.
// Reuse existing device counters without resampling them.
void readRingOperationForProgress(ncclComm_t comm, const KernelHistorySnapshot& history,
                                  int channelId, uint64_t latest,
                                  uint64_t started, uint64_t completed, rasDiagRingOperation* info);

// Common execution-state capture around text/wire peer collection.
void beginChannelSnapshot(ncclComm_t comm, int channelId, const KernelHistorySnapshot& history,
                          rasDiagChannel* snapshot);
void endChannelSnapshot(ncclComm_t comm, int channelId, rasDiagChannel* snapshot);

#endif  // PCCL_COMM_DUMPER_H_
