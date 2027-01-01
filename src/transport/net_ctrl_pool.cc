/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "transport.h"
#include "alloc.h"
#include "proxy.h"
#include "gdrwrap.h"
#include <new>
#include <vector>

// Per-device slab pool for same-process local NET control-plane counters
// (recv gdcSync/gdcFlush and non-PXN send TX_HEAD). Uses MEM_LEGACY runtime
// allocation so wrapHggcMemLock/wrapHggcMemUnlock pair cleanly and sub-allocates
// inside the existing runtime device pool without 2 MiB VMM physical inflation
// per connection. Slots are 128 B aligned to avoid false sharing.
#define NET_CTRL_SLAB_BYTES    (256 * 1024)
#define NET_CTRL_SLOT_BYTES    128
#define NET_CTRL_SLOTS_PER_SLAB (NET_CTRL_SLAB_BYTES / NET_CTRL_SLOT_BYTES)

static_assert(NET_CTRL_SLOTS_PER_SLAB > 0 && (NET_CTRL_SLAB_BYTES % NET_CTRL_SLOT_BYTES) == 0,
              "Invalid NET control slab geometry");

struct ncclNetCtrlSlab {
  char* gpuBase;
  char* cpuBase;
  int inUse;
  int nextUnusedSlot;
  std::vector<int> freeSlots;
};

struct ncclNetCtrlPool {
  pthread_mutex_t lock;
  std::vector<ncclNetCtrlSlab> slabs;
  int liveSlabs;
};

static pthread_mutex_t netCtrlPoolInitLock = PTHREAD_MUTEX_INITIALIZER;

static ncclResult_t netCtrlPoolGetOrCreate(struct ncclProxyState* proxyState, struct ncclNetCtrlPool** poolOut) {
  struct ncclNetCtrlPool* pool = __atomic_load_n(&proxyState->netCtrlPool, __ATOMIC_ACQUIRE);
  if (!pool) {
    pthread_mutex_lock(&netCtrlPoolInitLock);
    pool = proxyState->netCtrlPool;
    if (!pool) {
      pool = new (std::nothrow) ncclNetCtrlPool();
      if (!pool) {
        pthread_mutex_unlock(&netCtrlPoolInitLock);
        return ncclSystemError;
      }
      pthread_mutex_init(&pool->lock, nullptr);
      pool->liveSlabs = 0;
      __atomic_store_n(&proxyState->netCtrlPool, pool, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&netCtrlPoolInitLock);
  }
  *poolOut = pool;
  return ncclSuccess;
}

static ncclResult_t netCtrlSlabRelease(struct ncclProxyState* proxyState, ncclNetCtrlSlab& slab, int slabIdx) {
  ncclResult_t ret = ncclSuccess;
  hggcError_t unlockRes = hggcEitInterface::getInstance().wrapHggcMemUnlock((HGdeviceptr)slab.gpuBase);
  if (unlockRes != hggcSuccess) {
    WARN("NET ctrl slab[%d] wrapHggcMemUnlock fail %d on %p", slabIdx, unlockRes, slab.gpuBase);
    ret = ncclUnhandledHggcError;
  }
  if (proxyState->memManager) {
    ncclResult_t untrackRes = ncclMemUntrack(proxyState->memManager, slab.gpuBase, 0, nullptr);
    if (untrackRes != ncclSuccess) {
      WARN("NET ctrl slab[%d] ncclMemUntrack fail %d on %p", slabIdx, untrackRes, slab.gpuBase);
      if (ret == ncclSuccess) ret = untrackRes;
    }
  }
  ncclResult_t freeRes = ncclHggcFree(slab.gpuBase, MEM_LEGACY);
  if (freeRes != ncclSuccess && ret == ncclSuccess) ret = freeRes;
  slab.gpuBase = nullptr;
  slab.cpuBase = nullptr;
  slab.inUse = 0;
  slab.nextUnusedSlot = 0;
  slab.freeSlots.clear();
  return ret;
}

ncclResult_t pcclNetCtrlPoolAlloc(struct ncclProxyState* proxyState,
    uint64_t** gpuPtrOut, uint64_t** cpuPtrOut, int* slabIdxOut, int* slotIdxOut,
    bool allowLockFail) {
  *gpuPtrOut = nullptr;
  *cpuPtrOut = nullptr;
  *slabIdxOut = -1;
  *slotIdxOut = -1;

  struct ncclNetCtrlPool* pool = nullptr;
  NCCLCHECK(netCtrlPoolGetOrCreate(proxyState, &pool));

  ncclResult_t ret = ncclSuccess;
  int chosenSlab = -1;
  int chosenSlot = -1;
  char* gpuPtr = nullptr;
  char* cpuPtr = nullptr;

  pthread_mutex_lock(&pool->lock);
  for (size_t i = 0; i < pool->slabs.size(); i++) {
    ncclNetCtrlSlab& slab = pool->slabs[i];
    if (!slab.gpuBase) continue;
    if (!slab.freeSlots.empty()) {
      chosenSlab = (int)i;
      chosenSlot = slab.freeSlots.back();
      slab.freeSlots.pop_back();
      break;
    }
    if (slab.nextUnusedSlot < NET_CTRL_SLOTS_PER_SLAB) {
      chosenSlab = (int)i;
      chosenSlot = slab.nextUnusedSlot++;
      break;
    }
  }

  if (chosenSlab < 0) {
    char* gpuBase = nullptr;
    char* cpuBase = nullptr;
    NCCLCHECKGOTO(ncclHggcCallocU2mm(&gpuBase, NET_CTRL_SLAB_BYTES, proxyState->pDevMemUsed,
        MEM_LEGACY), ret, unlock);
    hggcError_t lockRes = hggcEitInterface::getInstance().wrapHggcMemLock((HGdeviceptr)gpuBase, (void**)&cpuBase);
    if (lockRes != hggcSuccess || cpuBase == nullptr) {
      ERROR("NET ctrl slab wrapHggcMemLock fail %d cpuPtr %p", lockRes, cpuBase);
      (void)ncclHggcFree(gpuBase, MEM_LEGACY);
      ret = allowLockFail ? ncclSuccess : ncclUnhandledHggcError;
      goto unlock;
    }
    if (proxyState->memManager) {
      ncclResult_t trackRes = ncclMemTrack(proxyState->memManager, gpuBase, NET_CTRL_SLAB_BYTES,
          0, ncclHgMemHandleType, ncclMemPersist, NET_CTRL_SLAB_BYTES);
      if (trackRes != ncclSuccess) {
        (void)hggcEitInterface::getInstance().wrapHggcMemUnlock((HGdeviceptr)gpuBase);
        (void)ncclHggcFree(gpuBase, MEM_LEGACY);
        ret = trackRes;
        goto unlock;
      }
    }
    for (size_t i = 0; i < pool->slabs.size(); i++) {
      if (pool->slabs[i].gpuBase == nullptr) {
        chosenSlab = (int)i;
        break;
      }
    }
    if (chosenSlab < 0) {
      chosenSlab = (int)pool->slabs.size();
      pool->slabs.emplace_back();
    }
    ncclNetCtrlSlab& slab = pool->slabs[chosenSlab];
    slab.gpuBase = gpuBase;
    slab.cpuBase = cpuBase;
    slab.inUse = 0;
    slab.nextUnusedSlot = 1;
    slab.freeSlots.clear();
    slab.freeSlots.reserve(NET_CTRL_SLOTS_PER_SLAB);
    pool->liveSlabs++;
    chosenSlot = 0;
    VERBOSE(NCCL_ALLOC|NCCL_NET, "NET ctrl slab[%d] alloc %dB gpu=%p cpu=%p slots=%d",
        chosenSlab, NET_CTRL_SLAB_BYTES, gpuBase, cpuBase, NET_CTRL_SLOTS_PER_SLAB);
  }

  {
    ncclNetCtrlSlab& slab = pool->slabs[chosenSlab];
    slab.inUse++;
    const size_t byteOff = (size_t)chosenSlot * NET_CTRL_SLOT_BYTES;
    gpuPtr = slab.gpuBase + byteOff;
    cpuPtr = slab.cpuBase + byteOff;
  }

unlock:
  pthread_mutex_unlock(&pool->lock);
  if (ret == ncclSuccess && cpuPtr) {
    volatile uint64_t* slotCpu = (volatile uint64_t*)cpuPtr;
    slotCpu[0] = 0;
    slotCpu[1] = 0;
    wc_store_fence();
    *gpuPtrOut = (uint64_t*)gpuPtr;
    *cpuPtrOut = (uint64_t*)cpuPtr;
    *slabIdxOut = chosenSlab;
    *slotIdxOut = chosenSlot;
  }
  return ret;
}

ncclResult_t pcclNetCtrlPoolFree(struct ncclProxyState* proxyState, int slabIdx, int slotIdx) {
  if (!proxyState) return ncclSuccess;
  struct ncclNetCtrlPool* pool = __atomic_load_n(&proxyState->netCtrlPool, __ATOMIC_ACQUIRE);
  if (!pool) return ncclSuccess;

  ncclResult_t ret = ncclSuccess;
  pthread_mutex_lock(&pool->lock);
  if (slabIdx >= 0 && slabIdx < (int)pool->slabs.size() &&
      slotIdx >= 0 && slotIdx < NET_CTRL_SLOTS_PER_SLAB) {
    ncclNetCtrlSlab& slab = pool->slabs[slabIdx];
    if (slab.gpuBase && slab.inUse > 0) {
      slab.freeSlots.push_back(slotIdx);
      slab.inUse--;
      // Reclaim idle slabs while keeping one warm until proxy teardown.
      if (slab.inUse == 0 && pool->liveSlabs > 1) {
        ret = netCtrlSlabRelease(proxyState, slab, slabIdx);
        pool->liveSlabs--;
      }
    }
  }
  pthread_mutex_unlock(&pool->lock);
  return ret;
}

// Destroyed only after proxy service has closed all connections (proxy.cc) or during
// final proxyState teardown after refCount reaches 0 and all proxy threads have exited.
ncclResult_t pcclNetCtrlPoolDestroy(struct ncclProxyState* proxyState) {
  if (!proxyState) return ncclSuccess;
  if (!__atomic_load_n(&proxyState->netCtrlPool, __ATOMIC_ACQUIRE)) return ncclSuccess;

  int saveDev = -1;
  bool switchedDev = false;
  if (hggcGetDevice(&saveDev) != hggcSuccess) {
    WARN("NET ctrl pool destroy: failed to query current device");
    return ncclUnhandledHggcError;
  }
  if (saveDev != proxyState->hggcDev) {
    if (hggcSetDevice(proxyState->hggcDev) != hggcSuccess) {
      WARN("NET ctrl pool destroy: failed to switch to device %d", proxyState->hggcDev);
      return ncclUnhandledHggcError;
    }
    switchedDev = true;
  }

  struct ncclNetCtrlPool* pool = __atomic_exchange_n(&proxyState->netCtrlPool, nullptr, __ATOMIC_ACQ_REL);
  if (!pool) {
    if (switchedDev) (void)hggcSetDevice(saveDev);
    return ncclSuccess;
  }

  ncclResult_t ret = ncclSuccess;
  pthread_mutex_lock(&pool->lock);
  for (size_t i = 0; i < pool->slabs.size(); i++) {
    ncclNetCtrlSlab& slab = pool->slabs[i];
    if (!slab.gpuBase) continue;
    if (slab.inUse != 0) {
      WARN("NET ctrl pool destroy: slab %zu still has %d active slot(s)", i, slab.inUse);
    }
    ncclResult_t relRes = netCtrlSlabRelease(proxyState, slab, (int)i);
    if (relRes != ncclSuccess && ret == ncclSuccess) ret = relRes;
  }
  pool->liveSlabs = 0;
  pthread_mutex_unlock(&pool->lock);

  if (switchedDev) {
    (void)hggcSetDevice(saveDev);
  }
  pthread_mutex_destroy(&pool->lock);
  delete pool;
  return ret;
}
