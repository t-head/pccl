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
#include "compiler.h"
#include "rma/rma.h"
#include "rma/rma_proxy.h"
#include "dev_runtime.h"
#include "pccl_device/gin/proxy/gin_proxy_device_host_common.h"
#include <unistd.h>


extern int64_t ncclParamDmaBufEnable();
extern int64_t ncclParamIbDataDirect();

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
    return ncclInvalidUsage;
  }

  return ncclSuccess;
}
static uint64_t isPowerOfTwo(uint64_t n) { return (n > 0) && ((n & (n - 1)) == 0); }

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
  if (!isPowerOfTwo(queueSize)) {
    // Ring indexing uses a mask even if the backend capacity is not a power of two.
    queueSize = maxRequests;
    while (!isPowerOfTwo(queueSize)) queueSize &= queueSize - 1;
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
  free(ctx->signalsHost);

  // Note: devHandle->handle points to ctx itself, so we don't free it separately
  NCCLCHECK(ncclFree(ctx->devHandle));

  NCCLCHECK(ncclFree(ctx));

  return ncclSuccess;
}

// ---- Progress thread and global lifecycle ----

void* ncclRmaProxyProgressThread(struct ncclRmaProxyState* rmaProxyState_) {
  struct ncclRmaProxyState* rmaProxyState = (struct ncclRmaProxyState*)rmaProxyState_;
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
