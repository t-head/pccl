/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <assert.h>
#include <hggc_runtime.h>
#include <hggc.h>
#include "pccl.h"
#include "alloc.h"
#include "checks.h"
#include "gdrwrap.h"
#include "comm.h"
#include "bootstrap.h"
#include "bitops.h"
#include "compiler.h"
#include "gin/gin_host.h"
#include "rma/rma.h"
#include "rma/rma_proxy.h"
#include "dev_runtime.h"
#include "pccl_device/gin/proxy/gin_proxy_device_host_common.h"
#include <algorithm>
#include <errno.h>
#include <sched.h>
#include <string.h>
#include <unistd.h>


extern int64_t ncclParamDmaBufEnable();
extern int64_t ncclParamIbDataDirect();
extern int64_t ncclParamGinEnable();
extern int64_t ncclParamGinType();

NCCL_PARAM(RmaProxyQueueSize, "RMA_PROXY_QUEUE_SIZE", -1);

// ---- Internal helpers ----

static ncclResult_t getDmaBufFd(void *addr, size_t length, int *fd,
                                bool forceNonDataDirect = false) {
  if (ncclParamDmaBufEnable() == 0) return ncclInvalidUsage;

  static size_t hostPageSize = sysconf(_SC_PAGESIZE);
  size_t alignedSize = length;
  ALIGN_SIZE(alignedSize, hostPageSize);

  if (ncclParamIbDataDirect() && !forceNonDataDirect) {
    HGresult status = hgMemGetHandleForAddressRange(
      (void *)fd, (HGdeviceptr)addr, alignedSize, HG_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
      HG_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE);
    if (status == HGGC_SUCCESS) return ncclSuccess;
  }
  HGresult status = hgMemGetHandleForAddressRange((void *)fd, (HGdeviceptr)addr, alignedSize,
                                                      HG_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
  if (status == HGGC_SUCCESS) return ncclSuccess;

  return ncclInvalidUsage;
}

// Check if the GIN plugin supports DMA-BUF, if so we can try to get the DMA-BUF handle from HGGC,
// if that fails we fallback to non-DMA-BUF
static ncclResult_t ncclRmaProxyRegMrSym(ncclGin_t *ginComm, void *ginCollComm, ncclNetProperties_v12_t props, void *addr,
                                         size_t size, int type, int mr_flags, void **mhandle,
                                         void **ginHandle) {
  if (type == NCCL_PTR_HOST) {
    NCCLCHECK(ginComm->regMrSym(ginCollComm, addr, size, type, mr_flags, mhandle, ginHandle));
  } else if (type == NCCL_PTR_HGGC) {
    ncclResult_t dmabufResult = ncclInvalidUsage;
    if (ncclParamDmaBufEnable() && (props.ptrSupport & NCCL_PTR_DMABUF)) {
      ncclResult_t registrationResult = ncclSuccess;
      int dmabufFd = -1;
      dmabufResult = getDmaBufFd(addr, size, &dmabufFd);
      if (dmabufResult == ncclSuccess) {
        registrationResult = ginComm->regMrSymDmaBuf(ginCollComm, addr, size, type, 0, dmabufFd,
                                                     mr_flags, mhandle, ginHandle);
        close(dmabufFd);
      }
      if (registrationResult != ncclSuccess) {
        dmabufFd = -1;
        dmabufResult = getDmaBufFd(addr, size, &dmabufFd, true);
        if (dmabufResult == ncclSuccess) {
          registrationResult = ginComm->regMrSymDmaBuf(ginCollComm, addr, size, type, 0, dmabufFd,
                                                       mr_flags, mhandle, ginHandle);
          close(dmabufFd);
          NCCLCHECK(registrationResult);
        }
      }
    }
    // Fallback to non-DMA-BUF if the DMA-BUF handle is not supported
    if (dmabufResult != ncclSuccess) {
      NCCLCHECK(ginComm->regMrSym(ginCollComm, addr, size, type, mr_flags, mhandle, ginHandle));
    }
  } else {
    ERROR("RMA proxy: unsupported memory type %d", type);
    return ncclInvalidUsage;
  }

  return ncclSuccess;
}

// ---- Context lifecycle ----

static ncclResult_t ncclRmaProxyCtxAlloc(struct pcclComm* comm, ncclGin_t* ginComm, struct ncclRmaProxyCtx* rmaProxyCtx) {
  // The clean up in case of failure will be done by the ncclRmaProxyDestroyContext function invoked by the caller.
  // Allocate the signals on the GPU and then register the memory region with the GIN plugin.
  // Enforcing strong ordering on the signals mr is vital to ensure ordering between puts and signals.
  size_t signalsBufSize = (comm->nRanks + 1) * sizeof(uint64_t);
  NCCLCHECK(ncclHgMemAlloc((void **)&rmaProxyCtx->signalsDev, &rmaProxyCtx->signalsCumemhandle,
                           HG_MEM_HANDLE_TYPE_NONE, signalsBufSize, NULL, NULL));
  HGGCCHECK(hggcMemset(rmaProxyCtx->signalsDev, 0, signalsBufSize));
  NCCLCHECK(ncclRmaProxyRegMrSym(ginComm, rmaProxyCtx->ginCollComm, rmaProxyCtx->props, rmaProxyCtx->signalsDev, signalsBufSize,
                                 NCCL_PTR_HGGC, NCCL_NET_MR_FLAG_FORCE_SO,
                                 &rmaProxyCtx->signalsMhandle, &rmaProxyCtx->signalsGinHandle));
  // Allocate the host buffer to track the expected values of the signals
  NCCLCHECK(ncclCalloc(&rmaProxyCtx->signalsHost, comm->nRanks + 1));
  // Allocate the sequence numbers for the per-rank network function descriptors
  // These are allocated as CPU-accessible memory (either GDR or host memory)
  NCCLCHECK(allocMemCPUAccessible(&rmaProxyCtx->opSeqs, &rmaProxyCtx->opSeqsDev,
                                  comm->nRanks, 0, &rmaProxyCtx->opSeqsGdrHandle));
  NCCLCHECK(allocMemCPUAccessible(&rmaProxyCtx->readySeqs, &rmaProxyCtx->readySeqsDev,
                                  comm->nRanks, 0, &rmaProxyCtx->readySeqsGdrHandle));
  NCCLCHECK(allocMemCPUAccessible(&rmaProxyCtx->doneSeqs, &rmaProxyCtx->doneSeqsDev,
                                  comm->nRanks, 0, &rmaProxyCtx->doneSeqsGdrHandle));
  // Sanitize and set up the lock-free circular buffer queue size
  uint64_t queueSize = ncclParamRmaProxyQueueSize();
  const int maxRecvs = rmaProxyCtx->props.maxRecvs;
  if (maxRecvs <= 0 || (uint64_t)maxRecvs > UINT32_MAX / NCCL_NET_MAX_REQUESTS) {
    ERROR("RMA proxy: invalid maxRecvs %d", maxRecvs);
    return ncclInvalidUsage;
  }
  const uint32_t maxRequests = NCCL_NET_MAX_REQUESTS * (uint32_t)maxRecvs;
  rmaProxyCtx->maxInflightRequests = maxRequests;
  if (queueSize == (uint64_t)-1) {
    queueSize = maxRequests;
  }
  if (queueSize > maxRequests) {
    INFO(NCCL_NET,
         "PCCL_RMA_PROXY_QUEUE_SIZE is greater than the maximum outstanding requests (%u), using the default/maximum value instead",
         maxRequests);
    queueSize = maxRequests;
  }
  if (queueSize < 1) {
    INFO(NCCL_NET,
         "PCCL_RMA_PROXY_QUEUE_SIZE is less than 1, using the default/maximum value instead");
    queueSize = maxRequests;
  }
  if (!isPow2(queueSize)) {
    // Ring indexing uses a mask even if the backend capacity is not a power of two.
    queueSize = maxRequests;
    while (!isPow2(queueSize)) queueSize &= queueSize - 1;
    INFO(NCCL_NET, "RMA proxy: using a power-of-two queue size of %lu", (unsigned long)queueSize);
  }
  rmaProxyCtx->queueSize = queueSize;

  // Allocate lock-free circular buffer for pending Descs
  size_t circularBufLength = comm->nRanks * queueSize;
  NCCLCHECK(ncclCalloc(&rmaProxyCtx->pis, comm->nRanks));
  NCCLCHECK(ncclCalloc(&rmaProxyCtx->cis, comm->nRanks));
  NCCLCHECK(ncclCalloc(&rmaProxyCtx->inflightRequests, comm->nRanks));
  NCCLCHECK(ncclCalloc(&rmaProxyCtx->circularBuffers, circularBufLength));

  // Allocate per-peer InProgress queues (kept as linked list, single consumer)
  rmaProxyCtx->inProgressQueues = ncclMemoryStackAlloc<struct ncclIntruQueue<struct ncclRmaProxyDesc, &ncclRmaProxyDesc::next>>(&comm->memPermanent, comm->nRanks);
  for (int i = 0; i < comm->nRanks; i++) {
    ncclIntruQueueConstruct(&rmaProxyCtx->inProgressQueues[i]);
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaProxyCreateContext(struct pcclComm *comm, void *collComm, ncclNetProperties_v12_t props,
                                       void **outRmaProxyCtx, ncclNetDeviceHandle_t **outDevHandle) {
  ncclResult_t ret = ncclSuccess;
  // Get the GIN plugin interface
  ncclGin_t *ginComm = (ncclGin_t *)comm->rmaState.rmaProxyState.ncclGin;
  ncclNetDeviceHandle_t *devHandle = nullptr;
  ncclNetDeviceHandle_t *ginDevHandle = nullptr;

  ncclGinConfig_t config = { 0, 0, 1, 0, comm->config.trafficClass };

  // Allocate the RMA proxy context
  struct ncclRmaProxyCtx *rmaProxyCtx = nullptr;
  NCCLCHECKGOTO(ncclCalloc(&rmaProxyCtx, 1), ret, fail);

  rmaProxyCtx->comm = comm;
  rmaProxyCtx->ginCollComm = collComm;
  rmaProxyCtx->props = props;
  NCCLCHECKGOTO(ginComm->createContext(collComm, &config, &rmaProxyCtx->ginCtx, &ginDevHandle), ret, fail);
  // Host-only backends may omit the device handle, but puts require a context.
  if (rmaProxyCtx->ginCtx == nullptr) {
    ERROR("RMA proxy: backend %s returned a null context", ginComm->name);
    ret = ncclInternalError;
    goto fail;
  }

  NCCLCHECKGOTO(ncclRmaProxyCtxAlloc(comm, ginComm, rmaProxyCtx), ret, fail);

  // Allocate and initialize device handle
  NCCLCHECKGOTO(ncclCalloc(&devHandle, 1), ret, fail);
  devHandle->netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
  devHandle->netDeviceVersion = PCCL_GIN_PROXY_VERSION;
  devHandle->handle = (void *)rmaProxyCtx;
  devHandle->size = 0;
  devHandle->needsProxyProgress = 1;

  rmaProxyCtx->devHandle = devHandle;

  *outDevHandle = devHandle;
  *outRmaProxyCtx = rmaProxyCtx;

  return ncclSuccess;
fail:
  NCCLCHECKIGNORE(ncclRmaProxyDestroyContext(ginComm, rmaProxyCtx), ret);
  return ret;
}

ncclResult_t ncclRmaProxyDestroyContext(ncclGin_t* ginComm, void* rmaProxyCtx){
  if (!rmaProxyCtx) return ncclSuccess;
  struct ncclRmaProxyCtx *ctx = (struct ncclRmaProxyCtx *)rmaProxyCtx;

  if (ctx->ginCtx != nullptr) {
    NCCLCHECK(ginComm->destroyContext(ctx->ginCtx));
    ctx->ginCtx = nullptr;
  }

  // Free descriptors remaining in circular buffers
  if (ctx->circularBuffers) {
    for (int i = 0; i < ctx->comm->nRanks; i++) {
      uint32_t ci = COMPILER_ATOMIC_LOAD_32(&ctx->cis[i], std::memory_order_relaxed);
      uint32_t pi = COMPILER_ATOMIC_LOAD_32(&ctx->pis[i], std::memory_order_relaxed);
      // Free any remaining pending descriptors
      for (uint32_t j = ci; j != pi; j++) {
        uint32_t idx = j & (ctx->queueSize - 1);
        struct ncclRmaProxyDesc *desc = ctx->circularBuffers[i * ctx->queueSize + idx];
        if (desc != NULL) {
          NCCLCHECK(ncclRmaProxyDestroyDescNonPersistent(desc));
        }
      }
    }
    NCCLCHECK(ncclFree(ctx->circularBuffers));
  }

  // Free PI/CI arrays and request counters
  NCCLCHECK(ncclFree(ctx->pis));
  NCCLCHECK(ncclFree(ctx->cis));
  NCCLCHECK(ncclFree(ctx->inflightRequests));

  // Free InProgress queues and their Descs
  if (ctx->inProgressQueues) {
    for (int i = 0; i < ctx->comm->nRanks; i++) {
      struct ncclRmaProxyDesc *desc = ncclIntruQueueHead(&ctx->inProgressQueues[i]);
      while (desc != NULL) {
        struct ncclRmaProxyDesc *nextDesc = desc->next;
        ncclIntruQueueDequeue(&ctx->inProgressQueues[i]);
        NCCLCHECK(ncclRmaProxyDestroyDescNonPersistent(desc));
        desc = nextDesc;
      }
    }
  }

  // Free counters (using GDR-aware deallocation)
  if (ctx->opSeqs) NCCLCHECK(freeMemCPUAccessible(ctx->opSeqs, ctx->opSeqsGdrHandle));
  if (ctx->readySeqs) NCCLCHECK(freeMemCPUAccessible(ctx->readySeqs, ctx->readySeqsGdrHandle));
  if (ctx->doneSeqs) NCCLCHECK(freeMemCPUAccessible(ctx->doneSeqs, ctx->doneSeqsGdrHandle));

  // Free signals
  if (ginComm && ctx->ginCollComm && ctx->signalsMhandle)
    NCCLCHECK(ginComm->deregMrSym(ctx->ginCollComm, ctx->signalsMhandle));
  if (ctx->signalsDev) NCCLCHECK(ncclHgMemFree(ctx->signalsDev));

  // Free host signals buffers
  NCCLCHECK(ncclFree(ctx->signalsHost));

  // Note: devHandle->handle points to ctx itself, so we don't free it separately
  NCCLCHECK(ncclFree(ctx->devHandle));

  NCCLCHECK(ncclFree(ctx));

  return ncclSuccess;
}

// ---- Memory registration ----

ncclResult_t ncclRmaProxyRegister(struct pcclComm* comm, void* address, size_t size,
    void* rmaHostWins[NCCL_GIN_MAX_CONNECTIONS],
    ncclGinWindow_t rmaDevWins[NCCL_GIN_MAX_CONNECTIONS], int winFlags){
      struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
      int mrFlags = (winFlags & NCCL_WIN_STRICT_ORDERING) ? NCCL_NET_MR_FLAG_FORCE_SO : 0;
      ncclResult_t ret = ncclSuccess;
      int n = 0;
      for (; n < rmaProxyState->ginCommCount; n++) {
          NCCLCHECKGOTO(ncclRmaProxyRegMrSym(rmaProxyState->ncclGin, rmaProxyState->ginComms[n], rmaProxyState->props[n], address, size,
                                             NCCL_PTR_HGGC, mrFlags, &rmaHostWins[n], &rmaDevWins[n]), ret, fail);
        if (rmaHostWins[n] == NULL) {
          ERROR("rank %d - GIN Symmetric register failed: buff %p, size %ld", comm->rank, address, size);
          ret = ncclSystemError;
          goto fail;
        }
      }
      return ncclSuccess;

fail:
      // Only connections before n have successfully registered this window.
      while (n > 0) {
        --n;
        NCCLCHECKIGNORE(rmaProxyState->ncclGin->deregMrSym(rmaProxyState->ginComms[n], rmaHostWins[n]), ret);
      }
      return ret;
}

ncclResult_t ncclRmaProxyDeregister(struct pcclComm* comm, void* rmaHostWins[NCCL_GIN_MAX_CONNECTIONS]){
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  ncclResult_t ret = ncclSuccess;
  for (int n = 0; n < rmaProxyState->ginCommCount; n++) {
    NCCLCHECKIGNORE(rmaProxyState->ncclGin->deregMrSym(rmaProxyState->ginComms[n], rmaHostWins[n]), ret);
  }
  return ret;
}

// ---- Progress thread and global lifecycle ----

void* ncclRmaProxyProgressThread(struct pcclComm* comm) {
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  if (CPU_COUNT(&comm->cpuAffinity) && sched_setaffinity(0, sizeof(cpu_set_t), &comm->cpuAffinity) != 0) {
    WARN("RMA proxy: rank %d failed to set CPU affinity: %s", comm->rank, strerror(errno));
  }

  while (1) {
    std::unique_lock<std::mutex> lock(rmaProxyState->mutex);
    if (rmaProxyState->ginProgress == 1) {
      lock.unlock();
      for (int n=0; n<rmaProxyState->rmaProxyCtxCount; n++) {
        ncclResult_t ret = ncclRmaProxyProgress(rmaProxyState->ncclGin, rmaProxyState->rmaProxyCtxs[n]);
        if (ret != ncclSuccess) {
          COMPILER_ATOMIC_STORE_32(&rmaProxyState->asyncResult, ret, std::memory_order_release);
          INFO(NCCL_ALL,"%s:%d -> %d [RMA Proxy Progress Thread]", __FILE__, __LINE__, ret);
          rmaProxyState->ginProgress = -2;
          return NULL;
        }
      }
      std::this_thread::yield();
    } else if (rmaProxyState->ginProgress == -1) {
      return NULL;
    } else if (rmaProxyState->ginProgress == 0) {
      rmaProxyState->cond.wait(lock);
    } else {
      INFO(NCCL_ALL,"%s:%d -> [RMA Proxy Progress Thread] state unknown %d", __FILE__, __LINE__, rmaProxyState->ginProgress);
      rmaProxyState->ginProgress = -2;
      return NULL;
    }
  }
}

static ncclResult_t ncclRmaProxyGetLocalDevs(struct pcclComm* comm, int* ginDevs, int* count) {
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  ncclGin_t* gin = rmaProxyState->ncclGin;
  *count = 0;
  if (gin == nullptr) {
    ERROR("GIN not supported.");
    return ncclInvalidUsage;
  }
  if (ncclParamGinEnable() == 0) {
    ERROR("GIN is disabled.");
    return ncclInternalError;
  }

  int ndev = 0;
  NCCLCHECK(gin->devices(&ndev));
  if (ndev <= 0) {
    ERROR("No GIN-capable devices found.");
    return ncclInternalError;
  }

  // Topology returns NET indices. The RMA backend may expose only a subset, in a different order.
  int netDevs[NCCL_TOPO_MAX_NODES];
  int netCount = 0;
  NCCLCHECK(ncclTopoGetLocalGinDevs(comm, netDevs, &netCount));
  const int limit = std::min<int>(ndev, NCCL_GIN_MAX_CONNECTIONS);
  for (int n = 0; n < netCount && *count < limit; n++) {
    ncclNetProperties_t netProps = {};
    NCCLCHECK(comm->ncclNet->getProperties(netDevs[n], &netProps));
    if (!netProps.pciPath || !netProps.pciPath[0]) continue;
    int match = -1;
    for (int dev = 0; dev < ndev; dev++) {
      ncclNetProperties_v12_t props = {};
      NCCLCHECK(gin->getProperties(dev, &props));
      if (props.netDeviceType != NCCL_NET_DEVICE_GIN_PROXY || !pcclGinDeviceMatchesNet(netProps, props)) continue;
      if (match >= 0) {
        ERROR("RMA proxy: NET device %d matches multiple backend devices", netDevs[n]);
        return ncclInvalidUsage;
      }
      match = dev;
      rmaProxyState->props[*count] = props;
    }
    if (match < 0 || std::find(ginDevs, ginDevs + *count, match) != ginDevs + *count) continue;
    ginDevs[*count] = match;
    (*count)++;
  }
  if (*count == 0) {
    ERROR("RMA proxy: rank %d has no matching device for the local NET topology", comm->rank);
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaProxyConnectOnce(struct pcclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclRmaProxyState *rmaProxyState = &comm->rmaState.rmaProxyState;
  if (rmaProxyState->connected) return ncclSuccess;

  struct deviceInfo { int count; ncclResult_t result; };
  struct listenInfo {
    alignas(8) char handle[NCCL_NET_HANDLE_MAXSIZE];
    ncclResult_t result;
  };
  deviceInfo* allDevs = nullptr;
  int localGinDevs[NCCL_GIN_MAX_CONNECTIONS];
  int ginCommCount = NCCL_GIN_MAX_CONNECTIONS;
  void** handles = NULL;
  listenInfo* allHandles = nullptr;
  void* pendingListen = NULL;
  int connectedCount = 0;
  int createdCtxCount = 0;

  // Exchange local probe failures along with the counts before any rank starts listening.
  NCCLCHECK(ncclCalloc(&allDevs, comm->nRanks));
  allDevs[comm->rank].result = ncclRmaProxyGetLocalDevs(comm, localGinDevs, &allDevs[comm->rank].count);
  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allDevs, sizeof(*allDevs)), ret, fail);
  for (int i = 0; i < comm->nRanks; i++) {
    if (allDevs[i].result != ncclSuccess) {
      ERROR("RMA proxy: device selection failed on rank %d", i);
      ret = allDevs[i].result;
      goto fail;
    }
    ginCommCount = std::min(ginCommCount, allDevs[i].count);
  }
  NCCLCHECK(ncclFree(allDevs));

  rmaProxyState->ginInstance = comm->rmaGinContext;
  rmaProxyState->ginType = rmaProxyState->props[0].netDeviceType;
  rmaProxyState->ginCommCount = ginCommCount;

  NCCLCHECKGOTO(ncclCalloc(&allHandles, comm->nRanks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&handles, comm->nRanks), ret, fail);
  for (int r = 0; r < comm->nRanks; r++) handles[r] = allHandles[r].handle;

  for (int n = 0; n < ginCommCount; n++) {
    void* listenComm = NULL;
    void* collComm = NULL;
    // Even a failed listener must participate so no peer enters connect alone.
    listenInfo& local = allHandles[comm->rank];
    local = {};
    local.result = rmaProxyState->ncclGin->listen(rmaProxyState->ginInstance, localGinDevs[n],
                                                 local.handle, &listenComm);
    if (local.result == ncclSuccess) pendingListen = listenComm;
    else memset(local.handle, 0, sizeof(local.handle));
    NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allHandles, sizeof(*allHandles)), ret, fail);
    for (int r = 0; r < comm->nRanks; r++) {
      if (allHandles[r].result != ncclSuccess) {
        ERROR("RMA proxy: listen failed on rank %d for connection %d", r, n);
        ret = allHandles[r].result;
        goto fail;
      }
    }
    NCCLCHECKGOTO(
      rmaProxyState->ncclGin->connect(rmaProxyState->ginInstance, handles, comm->nRanks, comm->rank,
                                      listenComm, &collComm),
      ret, fail);
    rmaProxyState->ginComms[n] = collComm;
    connectedCount++;
    // closeListen may release the listener even when it returns an error.
    pendingListen = NULL;
    NCCLCHECKGOTO(rmaProxyState->ncclGin->closeListen(listenComm), ret, fail);
  }
  NCCLCHECK(ncclFree(handles));
  handles = NULL;
  NCCLCHECK(ncclFree(allHandles));
  allHandles = NULL;

  // Create virtual RMA proxy contexts
  rmaProxyState->rmaProxyCtxCount = comm->config.numRmaCtx;
  NCCLCHECKGOTO(ncclCalloc(&rmaProxyState->rmaProxyCtxs, rmaProxyState->rmaProxyCtxCount), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&rmaProxyState->rmaProxyDevHandles, rmaProxyState->rmaProxyCtxCount), ret, fail);
  for (int n = 0; n < rmaProxyState->rmaProxyCtxCount; n++) {
    // Round-robin mapping to physical GIN communicator contexts
    int ginCommIdx = n % rmaProxyState->ginCommCount;
    NCCLCHECKGOTO(ncclRmaProxyCreateContext(comm, rmaProxyState->ginComms[ginCommIdx], rmaProxyState->props[ginCommIdx],
                                              &rmaProxyState->rmaProxyCtxs[n], &rmaProxyState->rmaProxyDevHandles[n]),
                  ret, fail);
    createdCtxCount++;
  }

  // Check whether we need proxy progress and if so, start / wake up the progress thread.
  rmaProxyState->needsProxyProgress = 0;
  for (int n = 0; n < rmaProxyState->rmaProxyCtxCount; n++) {
    if (rmaProxyState->rmaProxyDevHandles[n]->needsProxyProgress) rmaProxyState->needsProxyProgress = 1;
  }
  if (rmaProxyState->needsProxyProgress) {
    rmaProxyState->ginProgress = 1;
    rmaProxyState->thread = std::thread(ncclRmaProxyProgressThread, comm);
    ncclSetThreadName(rmaProxyState->thread, "PCCL RMA Proxy Progress%2d", comm->hggcDev);
  }

  INFO(NCCL_INIT, "Rank %d ncclRmaProxyConnectOnce: ginCommCount %d rmaProxyCtxCount:%d needsProxyProgress %d", comm->rank, ginCommCount, rmaProxyState->rmaProxyCtxCount, rmaProxyState->needsProxyProgress);

exit:
  if (ret == ncclSuccess) rmaProxyState->connected = true;
  return ret;
fail:
  if (pendingListen) NCCLCHECKIGNORE(rmaProxyState->ncclGin->closeListen(pendingListen), ret);
  // Contexts need their GIN connections to deregister signal buffers.
  while (createdCtxCount > 0) {
    --createdCtxCount;
    NCCLCHECKIGNORE(ncclRmaProxyDestroyContext(rmaProxyState->ncclGin, rmaProxyState->rmaProxyCtxs[createdCtxCount]), ret);
  }
  rmaProxyState->rmaProxyCtxCount = 0;
  NCCLCHECKIGNORE(ncclFree(rmaProxyState->rmaProxyDevHandles), ret);
  NCCLCHECKIGNORE(ncclFree(rmaProxyState->rmaProxyCtxs), ret);
  while (connectedCount > 0) {
    --connectedCount;
    NCCLCHECKIGNORE(rmaProxyState->ncclGin->closeColl(rmaProxyState->ginComms[connectedCount]), ret);
    rmaProxyState->ginComms[connectedCount] = NULL;
  }
  rmaProxyState->ginCommCount = 0;
  NCCLCHECKIGNORE(ncclFree(allDevs), ret);
  NCCLCHECKIGNORE(ncclFree(allHandles), ret);
  NCCLCHECKIGNORE(ncclFree(handles), ret);
  goto exit;
}

ncclResult_t ncclRmaProxyFinalize(struct pcclComm* comm) {
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  if (!rmaProxyState->connected) return ncclSuccess;

  if (rmaProxyState->needsProxyProgress) {
    {
      std::lock_guard<std::mutex> lock(rmaProxyState->mutex);
      rmaProxyState->ginProgress = -1;
      rmaProxyState->cond.notify_one();
    }
    rmaProxyState->thread.join();
  }

  // Destroy all virtual RMA proxy contexts
  if (rmaProxyState->rmaProxyCtxs) {
    for (int n = 0; n < rmaProxyState->rmaProxyCtxCount; n++) {
      if (rmaProxyState->rmaProxyCtxs[n] != NULL) {
        NCCLCHECK(ncclRmaProxyDestroyContext(rmaProxyState->ncclGin, rmaProxyState->rmaProxyCtxs[n]));
        rmaProxyState->rmaProxyCtxs[n] = NULL;
      }
    }
    // Free the dynamically allocated context array
    NCCLCHECK(ncclFree(rmaProxyState->rmaProxyCtxs));
    rmaProxyState->rmaProxyCtxs = NULL;
  }

  // Free the device handles array
  if (rmaProxyState->rmaProxyDevHandles) {
    NCCLCHECK(ncclFree(rmaProxyState->rmaProxyDevHandles));
    rmaProxyState->rmaProxyDevHandles = NULL;
  }

  // Close all physical GIN communicators
  for (int n = 0; n < rmaProxyState->ginCommCount; n++) {
    if (rmaProxyState->ginComms[n] != NULL) {
      NCCLCHECK(rmaProxyState->ncclGin->closeColl(rmaProxyState->ginComms[n]));
      rmaProxyState->ginComms[n] = NULL;
    }
  }

  memset((void*)rmaProxyState, 0, sizeof(*rmaProxyState));
  return ncclSuccess;
}
