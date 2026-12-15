/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <assert.h>
#include <unistd.h>
#include "pccl_internal.h"
#include "gin.h"
#include "gin/gin_host.h"
#include "gin/gin_host_proxy.h"
#include "alloc.h"
#include "checks.h"
#include "gdrwrap.h"
#include "pccl_device/gin/proxy/gin_proxy_device_host_common.h"
#include "compiler.h"

NCCL_PARAM(GinProxyQueueSize, "GIN_PROXY_QUEUE_SIZE", -1);
NCCL_PARAM(GinProxyPollBatch, "GIN_PROXY_POLL_BATCH", 32);
extern int64_t ncclParamIbDataDirect();
extern int64_t ncclParamDmaBufEnable();

struct ginProxyGfdState {
  ncclGinProxyOp_t op;
  uint32_t counterId;
  uint32_t commandIndex;
  int targetRank;
  ginProxyGfdState* next;
  int done;
  void *request;
};

// a member might be on the GPU, if it has a *GdrHandle counterpart
struct ginProxyHostGpuCtx {
  int contextId;
  size_t queueSize;

  // size = nRanks * queueSize
  ncclGinProxyGfd_t *queues;
  void *cisGdrHandle;
  // Produced Indices, one per rank. Only accessed by the GPU side, here only for freeing
  uint32_t* pis;
  // Consumed Indices, one per rank
  uint32_t *cis;
  // to decrease the number of reads/writes to cis which might be on the GPU
  uint32_t *cisShadow;
  // Seen Indices one per rank
  uint32_t *sis;

  // Commands own their queue slot until retired in per-peer issue order.
  struct ginProxyGfdState *states;
  ginProxyGfdState* outstandingHead;
  ginProxyGfdState* outstandingTail;
  // same size as queues
  uint64_t *inlines;
  // inlines is registered as a memory region with the GIN plugin
  void *inlinesMhandle;
  void *inlinesGinHandle;
};

struct ginProxyCtx {
  ncclGin_t* backend;
  int pollBatch;
  void *collComm;
  int nRanks;
  ncclNetDeviceHandle_t *devHandle;

  // GPU queues, if GDR on the GPU, else on the CPU
  // Queue size, must be a power of 2
  struct ginProxyHostGpuCtx *hostGpuCtx;

  void *countersGdrHandle;
  uint64_t *counters;
  uint64_t *countersDev;
  HGmemGenericAllocationHandle signalsHgHandle;
  void *signalsMhandle;
  void *signalsGinHandle;
  uint64_t *signalsDev;
  bool hasError;
  int nContexts;
  int nCountersPerContext;
  int nSignalsPerContext;
  void* ginCtx; // from plugin
};

// Each communicator may select a different host plugin. The wrapper and
// backend instance live together until the wrapped finalize callback runs.
struct ginProxyInstance {
  ncclGin_t api;
  ncclGin_t* backend;
  void* instance;
};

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

static ncclResult_t proxyGinPollCompletions(void *collComm,
                                            struct ginProxyCtx *ctx,
                                            struct ginProxyHostGpuCtx *hostGpuCtx) {
  ginProxyGfdState* prev = nullptr;
  ginProxyGfdState* state = hostGpuCtx->outstandingHead;
  while (state) {
    ginProxyGfdState* next = state->next;
    int targetRank = state->targetRank;
    if (!state->done) {
      ncclResult_t res = ctx->backend->test(collComm, state->request, &state->done);
      if (res != ncclSuccess) {
        COMPILER_ATOMIC_STORE(&ctx->hasError, true, std::memory_order_release);
        WARN("Error on GFD test %d, command %u, request %p", res, state->commandIndex, state->request);
        return res;
      }
      if (state->done && (state->op & ncclGinProxyOpWithCounter)) {
        // Only this progress thread updates counters for the context.
        size_t counterIndex = (size_t)hostGpuCtx->contextId * ctx->nCountersPerContext + state->counterId;
        uint64_t* counter = ctx->counters + counterIndex;
        uint64_t oldValue = COMPILER_ATOMIC_LOAD(counter, std::memory_order_relaxed);
        COMPILER_ATOMIC_STORE(counter, oldValue + 1, std::memory_order_relaxed);
      }
    }
    // A hole for one peer must not block other peers or release an inline
    // staging slot before completion. Equality also handles index wraparound.
    if (state->done && state->commandIndex == hostGpuCtx->cisShadow[targetRank]) {
      if (prev) prev->next = next;
      else hostGpuCtx->outstandingHead = next;
      if (!next) hostGpuCtx->outstandingTail = prev;
      COMPILER_ATOMIC_STORE(&hostGpuCtx->cis[targetRank], ++hostGpuCtx->cisShadow[targetRank],
                            std::memory_order_release);
    } else {
      prev = state;
    }
    state = next;
  }
  return ncclSuccess;
}

static inline uint64_t extractSignalVal(ncclGinProxyGfd_t *gfd) {
  uint64_t signalVal = gfd->qword[ncclGinProxyGfdCompletion].completion.signalValLow;
  signalVal |= (uint64_t)gfd->qword[ncclGinProxyGfdSignalVal].signalVal.signalValLow2 << 16;
  signalVal |= (uint64_t)gfd->qword[ncclGinProxyGfdSignalVal].signalVal.signalValHigh << 32;
  return signalVal;
}

static ncclGinProxyOp_t extractOp(ncclGinProxyGfd_t *gfd) {
  return (ncclGinProxyOp_t)gfd->qword[ncclGinProxyGfdHeaderExt].headerExt.op;
}

static int proxyGinPollGfd(ginProxyHostGpuCtx *hostGpuCtx, int targetRank,
                           ncclGinProxyGfd_t *gfd, struct ginProxyGfdState **state) {
  ncclGinProxyGfd_t *q = hostGpuCtx->queues + targetRank * hostGpuCtx->queueSize;
  uint32_t idx = hostGpuCtx->sis[targetRank] & (hostGpuCtx->queueSize - 1);
  ncclGinProxyQword_t qword;
  COMPILER_ATOMIC_LOAD_DEST(&q[idx].qword[ncclGinProxyGfdHeader].raw, &qword.raw, std::memory_order_relaxed);
  if (qword.flag.v == 0) {
    return 0;
  }

  gfd->qword[ncclGinProxyGfdHeader] = qword;
  int nQwords = qword.header.version >= PCCL_GIN_PROXY_GFD_SHORT_VERSION
                  ? pcclGinProxyGfdShortQwords : pcclGinProxyGfdQwords;
  // A partially published descriptor must not stall unrelated peers.
  for (int k = 1; k < nQwords; k++) {
    COMPILER_ATOMIC_LOAD_DEST(&q[idx].qword[k].raw, &qword.raw, std::memory_order_relaxed);
    if (!qword.flag.v) return 0;
    gfd->qword[k] = qword;
  }
  for (int k = 0; k < nQwords; k++) {
    COMPILER_ATOMIC_STORE(&q[idx].qword[k].raw, 0ULL, std::memory_order_relaxed);
  }

  // set the counter_id into the state
  uint32_t stateIdx = targetRank * hostGpuCtx->queueSize + idx;
  *state = &hostGpuCtx->states[stateIdx];
  (*state)->op = extractOp(gfd);
  (*state)->counterId = gfd->qword[ncclGinProxyGfdCompletion].completion.counterId;
  (*state)->commandIndex = hostGpuCtx->sis[targetRank];
  (*state)->targetRank = targetRank;
  (*state)->next = nullptr;
  (*state)->done = 0;
  (*state)->request = NULL;

  TRACE(NCCL_NET,
        "GFD on context %d to target PE %d raw idx: %u, idx: %u - op: %#lx, size: %lu, srcOff: %lu, dstOff: %lu, "
        "srcHandle: %lu, dstHandle: %lu, counterId: %u, signalId: %u, stateIdx: %u",
        hostGpuCtx->contextId, targetRank, hostGpuCtx->sis[targetRank], idx, extractOp(gfd),
        gfd->qword[ncclGinProxyGfdHeader].header.size,
        gfd->qword[ncclGinProxyGfdSrcOff].srcOff.srcOff,
        gfd->qword[ncclGinProxyGfdDstOff].dstOff.dstOff,
        gfd->qword[ncclGinProxyGfdSrcHandle].srcHandle.srcHandle,
        gfd->qword[ncclGinProxyGfdDstHandle].dstHandle.dstHandle,
        gfd->qword[ncclGinProxyGfdCompletion].completion.counterId,
        gfd->qword[ncclGinProxyGfdCompletion].completion.signalId, stateIdx);

  hostGpuCtx->sis[targetRank]++;

  return 1;
}

static int mapGfdOpToSignalOp(ncclGinProxyGfd_t *gfd) {
  ncclGinProxyOp_t op = extractOp(gfd);
  uint16_t signalOp = op & (ncclGinProxyOpWithSignalInc | ncclGinProxyOpWithSignalAdd |
                            pcclxGinProxyOpWithSignalSet);
  switch (signalOp) {
    case ncclGinProxyOpWithSignalInc:
      return NCCL_NET_SIGNAL_OP_INC;
    case ncclGinProxyOpWithSignalAdd:
      return NCCL_NET_SIGNAL_OP_ADD;
    case pcclxGinProxyOpWithSignalSet:
      return PCCLX_NET_SIGNAL_OP_SET;
    default:
      return -1;
  }
}

static ncclResult_t proxyGinProcessGfd(struct ginProxyCtx *ctx,
                                       struct ginProxyHostGpuCtx *hostGpuCtx, int targetRank,
                                       ncclGinProxyGfd_t *gfd, struct ginProxyGfdState *state) {
  ncclGin_t* ginBackend = ctx->backend;
  int signalOp;
  uint64_t signalVal;

  // Handle VA Signal operations (signal-only, no PUT)
  if (extractOp(gfd) & ncclGinProxyOpVASignal) {
    uint64_t signalOff = gfd->qword[ncclGinProxyGfdVASignalOff].vaSignalOff.vaSignalOff;
    void *signalHandle = (void *)(uint64_t)gfd->qword[ncclGinProxyGfdVASignalHandle].vaSignalHandle.vaSignalHandle;
    signalVal = extractSignalVal(gfd);
    signalOp = mapGfdOpToSignalOp(gfd);
    NCCLCHECK(ginBackend->iputSignal(ctx->ginCtx, hostGpuCtx->contextId, 0, nullptr, 0, 0, nullptr,
                                  targetRank, signalOff, signalHandle, signalVal,
                                  signalOp, &state->request));
    return ncclSuccess;
  }

  if (extractOp(gfd) & ncclGinProxyOpGet) {
    uint64_t srcOff = gfd->qword[ncclGinProxyGfdSrcOff].srcOff.srcOff;
    void *srcHandle = (void *)(uint64_t)gfd->qword[ncclGinProxyGfdSrcHandle].srcHandle.srcHandle;
    uint64_t dstOff = gfd->qword[ncclGinProxyGfdDstOff].dstOff.dstOff;
    void *dstHandle = (void *)(uint64_t)gfd->qword[ncclGinProxyGfdDstHandle].dstHandle.dstHandle;
    uint64_t size = gfd->qword[ncclGinProxyGfdHeader].header.size;
    if (!ginBackend->iget) {
      WARN("GIN plugin does not support GET");
      return ncclInvalidUsage;
    }
    NCCLCHECK(ginBackend->iget(ctx->ginCtx, hostGpuCtx->contextId, srcOff, srcHandle, size, dstOff, dstHandle,
                              targetRank, &state->request));
    return ncclSuccess;
  }

  if (extractOp(gfd) & ncclGinProxyOpFlush) {
    if (!ginBackend->iflush) {
      WARN("GIN plugin does not support FLUSH");
      return ncclInvalidUsage;
    }
    NCCLCHECK(ginBackend->iflush(ctx->ginCtx, hostGpuCtx->contextId, ctx->signalsGinHandle, targetRank,&state->request));
    if (state->request == NULL) {
      state->done = 1;
    }
    return ncclSuccess;
  }

  uint64_t size = gfd->qword[ncclGinProxyGfdHeader].header.size;
  uint64_t srcOff;
  void *srcHandle;
  if (extractOp(gfd) & ncclGinProxyOpWithInline) {
    uint64_t *inlineVal = &hostGpuCtx->inlines[state - hostGpuCtx->states];
    srcOff = (uint64_t)&inlineVal[0] - (uint64_t)hostGpuCtx->inlines;
    // reconstruct the inline value from the two qwords
    *inlineVal = gfd->qword[ncclGinProxyGfdInlineLow].inlineLow.inlineValLow;
    if (size > 4)
      *inlineVal |= (uint64_t)gfd->qword[ncclGinProxyGfdInlineLow].inlineLow.inlineValLow2 << 32;
    if (size > 6)
      *inlineVal |= (uint64_t)gfd->qword[ncclGinProxyGfdInlineHigh].inlineHigh.inlineValHigh << 48;
    srcHandle = hostGpuCtx->inlinesMhandle;
  } else {
    srcOff = gfd->qword[ncclGinProxyGfdSrcOff].srcOff.srcOff;
    srcHandle = (void *)(uint64_t)gfd->qword[ncclGinProxyGfdSrcHandle].srcHandle.srcHandle;
  }
  uint64_t dstOff = gfd->qword[ncclGinProxyGfdDstOff].dstOff.dstOff;
  void *dstHandle = (void *)(uint64_t)gfd->qword[ncclGinProxyGfdDstHandle].dstHandle.dstHandle;

  ncclGinProxyOp_t op = extractOp(gfd);
  switch (op & ncclGinProxyOpBaseMask) {
    case ncclGinProxyOpPut:
      signalOp = mapGfdOpToSignalOp(gfd);
      if (signalOp == -1) {
        // First cast from 63 bits to 64 bits and then to void * to avoid warnings
        NCCLCHECK(ginBackend->iput(ctx->ginCtx, hostGpuCtx->contextId, srcOff, srcHandle, size, dstOff, dstHandle,
                                targetRank, &state->request));
      } else {
        // Reconstruct the signal value
        signalVal = extractSignalVal(gfd);
        uint64_t signalOff = (gfd->qword[ncclGinProxyGfdCompletion].completion.signalId +
                              hostGpuCtx->contextId * ctx->nSignalsPerContext) * sizeof(uint64_t);
        NCCLCHECK(ginBackend->iputSignal(ctx->ginCtx, hostGpuCtx->contextId, srcOff, srcHandle, size, dstOff, dstHandle,
                                      targetRank, signalOff, ctx->signalsGinHandle, signalVal,
                                      signalOp, &state->request));
      }
      break;
    default:
      // this error should already have been checked in pollGfd
      assert(0);
  }
  TRACE(NCCL_NET, "GFD submitted into GIN plugin - contextId: %d, stateIdx: %lu, request: %p",
        hostGpuCtx->contextId, state - hostGpuCtx->states, state->request);
  return ncclSuccess;
}

struct ncclGinProxyListenComm {
  int dev;
  void* listenComm;
  ncclGin_t* backend;
};

static ncclResult_t ncclGinProxyListen(void* ctx, int dev, void* handle, void** listenComm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclGinProxyListenComm* lComm;
  NCCLCHECK(ncclCalloc(&lComm, 1));
  lComm->dev = dev;
  auto* wrapper = static_cast<ginProxyInstance*>(ctx);
  lComm->backend = wrapper->backend;
  NCCLCHECKGOTO(wrapper->backend->listen(wrapper->instance, dev, handle, &lComm->listenComm), ret, end);

end:
  if (ret != ncclSuccess) free(lComm);
  else *listenComm = lComm;
  return ret;
}

static ncclResult_t ncclGinProxyCloseListen(void* listenComm) {
  struct ncclGinProxyListenComm* lComm = (struct ncclGinProxyListenComm*)listenComm;
  NCCLCHECK(lComm->backend->closeListen(lComm->listenComm));
  free(lComm);
  return ncclSuccess;
}

struct ncclGinProxyCollComm {
  ncclGin_t* backend;
  ncclNetProperties_v12_t props;
  int nRanks;
  void* collComm;
};

ncclResult_t ncclGinProxyConnect_v15(void* ctx, void* handles[], int nranks, int rank, void* listenComm,
                                     void** collComm, volatile uint32_t* abortFlag) {
  ncclResult_t ret = ncclSuccess;
  struct ncclGinProxyCollComm* cComm = NULL;
  struct ncclGinProxyListenComm* lComm = (struct ncclGinProxyListenComm*)listenComm;
  NCCLCHECK(ncclCalloc(&cComm, 1));
  auto* wrapper = static_cast<ginProxyInstance*>(ctx);
  ncclGin_t* ginBackend = cComm->backend = wrapper->backend;
  cComm->nRanks = nranks;
  NCCLCHECKGOTO(ginBackend->getProperties(lComm->dev, &cComm->props), ret, end);
  if (ginBackend == &ncclGinIbProxy) {
    NCCLCHECKGOTO(ncclGinIbProxyConnect_v15(wrapper->instance, handles, nranks, rank, lComm->listenComm,
                                            &cComm->collComm, abortFlag), ret, end);
  } else {
    NCCLCHECKGOTO(ginBackend->connect(wrapper->instance, handles, nranks, rank, lComm->listenComm,
                                      &cComm->collComm), ret, end);
  }

end:
  if (ret != ncclSuccess) free(cComm);
  else *collComm = cComm;
  return ret;
}

static ncclResult_t ncclGinProxyConnect(void* ctx, void* handles[], int nranks, int rank,
                                         void* listenComm, void** collComm) {
  return ncclGinProxyConnect_v15(ctx, handles, nranks, rank, listenComm, collComm, nullptr);
}

static ncclResult_t ncclGinProxyCloseColl(void* collComm) {
  struct ncclGinProxyCollComm* cComm = (struct ncclGinProxyCollComm*)collComm;
  NCCLCHECK(cComm->backend->closeColl(cComm->collComm));
  free(cComm);
  return ncclSuccess;
}

// Check if the GIN plugin supports DMA-BUF, if so we can try to get the DMA-BUF handle from HGGC,
// if that fails we fallback to non-DMA-BUF
static ncclResult_t ncclGinProxyRegMrSym(void* ginCtx, void* addr, size_t size, int type,
                                         uint64_t mrFlags, void** mhandle, void **ginHandle) {
  struct ncclGinProxyCollComm* cComm = (struct ncclGinProxyCollComm*)ginCtx;
  ncclGin_t* ginBackend = cComm->backend;
  if (type == NCCL_PTR_HOST) {
    NCCLCHECK(ginBackend->regMrSym(cComm->collComm, addr, size, type, mrFlags, mhandle, ginHandle));
  } else if (type == NCCL_PTR_HGGC) {
    ncclResult_t dmabufResult = ncclInvalidUsage;
    if (ginBackend->regMrSymDmaBuf && ncclParamDmaBufEnable() && (cComm->props.ptrSupport & NCCL_PTR_DMABUF)) {
      ncclResult_t registrationResult = ncclSuccess;
      int dmabufFd = -1;
      dmabufResult = getDmaBufFd(addr, size, &dmabufFd);
      if (dmabufResult == ncclSuccess) {
        registrationResult = ginBackend->regMrSymDmaBuf(cComm->collComm, addr, size, type, 0, dmabufFd,
                                                     mrFlags, mhandle, ginHandle);
        close(dmabufFd);
      }
      if (registrationResult != ncclSuccess) {
        // This code path assumes if one MR enters this path, all others will too.
        // Mixed usage of DataDirect and non-DataDirect breaks GIN ordering guarantees.
        dmabufFd = -1;
        dmabufResult = getDmaBufFd(addr, size, &dmabufFd, true);
        if (dmabufResult == ncclSuccess) {
          registrationResult = ginBackend->regMrSymDmaBuf(cComm->collComm, addr, size, type, 0, dmabufFd,
                                                         mrFlags, mhandle, ginHandle);
          close(dmabufFd);
          NCCLCHECK(registrationResult);
        }
      }
    }
    // Fallback to non-DMA-BUF if the DMA-BUF handle is not supported
    if (dmabufResult != ncclSuccess) {
      NCCLCHECK(ginBackend->regMrSym(cComm->collComm, addr, size, type, mrFlags, mhandle, ginHandle));
    }
  } else {
    return ncclInvalidUsage;
  }

  return ncclSuccess;
}

static ncclResult_t ncclGinProxyDeregMrSym(void* collComm, void* mhandle) {
  struct ncclGinProxyCollComm* cComm = (struct ncclGinProxyCollComm*)collComm;
  // Deregister the memory region with the GIN plugin
  NCCLCHECK(cComm->backend->deregMrSym(cComm->collComm, mhandle));
  return ncclSuccess;
}


static uint64_t isPowerOfTwo(uint64_t n) { return (n > 0) && ((n & (n - 1)) == 0); }

static ncclResult_t ncclGinProxyDestroyContext(void *ginCtx);

static ncclResult_t ginProxyCreateContext(void* collComm, ncclGinConfig_v13_t* config, ncclGinConfig_v15_t* native,
                                          void** outGinCtx, ncclNetDeviceHandle_t** outDevHandle) {
  struct ncclGinProxyCollComm* cComm = (struct ncclGinProxyCollComm*)collComm;
  ncclGinProxyGpuCtx_t *devGpuCtxArray_h = nullptr;
  ncclGinProxyGpuCtx_t *devGpuCtx_d = NULL;
  ncclNetDeviceHandle_t *devHandle = NULL;
  ncclResult_t ret = ncclSuccess;

  if (!ncclGdrCopy)
    INFO(NCCL_NET, "GIN Proxy will not be using GDRCopy");

  struct ginProxyCtx *proxyCtx = NULL;
  NCCLCHECK(ncclCalloc(&proxyCtx, 1));

  ncclGin_t* ginBackend = proxyCtx->backend = cComm->backend;
  int64_t pollBatch = ncclParamGinProxyPollBatch();
  uint64_t useSignalOffsets = ncclGinIbProxyUsesSignalOffsets(ginBackend, cComm->collComm);
  proxyCtx->collComm = cComm->collComm;
  proxyCtx->nRanks = cComm->nRanks;
  int nContexts = proxyCtx->nContexts = config->nContexts;

  if (native) {
    // The host proxy sizes queues independently of the device queue-depth hint.
    ncclGinConfig_v15_t proxyConfig = *native;
    proxyConfig.queueDepth = 0;
    NCCLCHECKGOTO(ncclGinIbProxyCreateContext_v15(cComm->collComm, &proxyConfig, &proxyCtx->ginCtx, nullptr), ret, fail);
  } else {
    NCCLCHECKGOTO(ginBackend->createContext(cComm->collComm, config, &proxyCtx->ginCtx, nullptr), ret, fail);
  }

  // Sanitize the queue size
  uint64_t queueSize;
  queueSize = ncclParamGinProxyQueueSize();
  uint32_t maxRequests;
  maxRequests = NCCL_NET_MAX_REQUESTS * cComm->props.maxRecvs;
  if (queueSize == (uint64_t)-1) {
    queueSize = maxRequests;
  }
  if (queueSize > maxRequests) {
    INFO(NCCL_NET,
         "PCCL_GIN_PROXY_QUEUE_SIZE is greater than the maximum outstanding requests in the GIN "
         "plugin (%d), using the default/maximum value instead",
         maxRequests);
    queueSize = maxRequests;
  }
  if (queueSize < 1) {
    INFO(NCCL_NET,
         "PCCL_GIN_PROXY_QUEUE_SIZE is less than 1, using the default/maximum value instead");
    queueSize = maxRequests;
  }
  if (!isPowerOfTwo(queueSize)) {
    INFO(
      NCCL_NET,
      "PCCL_GIN_PROXY_QUEUE_SIZE is not a power of two, using the default/maximum value instead");
    queueSize = maxRequests;
  }

  proxyCtx->pollBatch = pollBatch < 1 ? 1 : (pollBatch > (int64_t)queueSize ? (int)queueSize : (int)pollBatch);

  if (config->nCounters) {
    // Allocate the counters on the GPU or CPU depending on GDR
    NCCLCHECKGOTO(allocMemCPUAccessible(&proxyCtx->counters, &proxyCtx->countersDev,
                                        (size_t)config->nCounters * nContexts, hggcHostAllocWriteCombined,
                                        &proxyCtx->countersGdrHandle), ret, fail);
  }
  proxyCtx->nCountersPerContext = config->nCounters;

  // Allocate the signals on the GPU and then register the memory region with the GIN plugin.
  // Enforcing strong ordering on the signals mr is vital to ensure ordering between puts and
  // signals.
  {
    // A GET flush needs a registered local target even when the application
    // requested no indexed signals.
    size_t signalsBufSize = (config->nSignals ? (size_t)config->nSignals * nContexts : 1) * sizeof(uint64_t);
    NCCLCHECKGOTO(ncclHgMemAlloc((void **)&proxyCtx->signalsDev, &proxyCtx->signalsHgHandle,
                                 HG_MEM_HANDLE_TYPE_NONE, signalsBufSize, NULL, NULL), ret, fail);
    if (hggcMemset(proxyCtx->signalsDev, 0, signalsBufSize) != hggcSuccess) {
      WARN("hggcMemset(signalsDev) failed during ProxyCreateContext");
      ret = ncclUnhandledHggcError;
      goto fail;
    }
    NCCLCHECKGOTO(ncclGinProxyRegMrSym(collComm, proxyCtx->signalsDev, signalsBufSize,
                                       NCCL_PTR_HGGC, NCCL_NET_MR_FLAG_FORCE_SO,
                                       &proxyCtx->signalsMhandle, &proxyCtx->signalsGinHandle),
                  ret, fail);
  }
  proxyCtx->nSignalsPerContext = config->nSignals;

  NCCLCHECKGOTO(ncclCalloc(&proxyCtx->hostGpuCtx, nContexts), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&devGpuCtxArray_h, nContexts), ret, fail);
  for (int contextId = 0; contextId < nContexts; contextId++) {
    struct ginProxyHostGpuCtx *hostGpuCtx = proxyCtx->hostGpuCtx + contextId;
    hostGpuCtx->contextId = contextId;
    hostGpuCtx->queueSize = queueSize;
    size_t queuesLength = hostGpuCtx->queueSize * cComm->nRanks;
    NCCLCHECKGOTO(ncclCalloc(&hostGpuCtx->states, queuesLength), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&hostGpuCtx->cisShadow, cComm->nRanks), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&hostGpuCtx->sis, cComm->nRanks), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&hostGpuCtx->inlines, queuesLength), ret, fail);
    NCCLCHECKGOTO(ncclGinProxyRegMrSym(collComm, hostGpuCtx->inlines,
                                       queuesLength * sizeof(uint64_t), NCCL_PTR_HOST, 0,
                                       &hostGpuCtx->inlinesMhandle, &hostGpuCtx->inlinesGinHandle),
                  ret, fail);
    size_t indexWords = (size_t)pcclGinProxyIndexCount * cComm->nRanks;
    size_t offsetWords = (1 + (size_t)config->nSignals) * sizeof(uint64_t) / sizeof(uint32_t);
    NCCLCHECKGOTO(ncclHggcCalloc(&hostGpuCtx->pis, indexWords + offsetWords, NULL), ret, fail);
    if (useSignalOffsets) {
      auto* mode = reinterpret_cast<uint64_t*>(hostGpuCtx->pis + indexWords);
      NCCLCHECKGOTO(ncclHggcMemcpy(mode, &useSignalOffsets, 1), ret, fail);
    }

    ncclGinProxyGpuCtx_t *devGpuCtx_h = devGpuCtxArray_h + contextId;
    devGpuCtx_h->nranks = cComm->nRanks;
    devGpuCtx_h->queueSize = hostGpuCtx->queueSize;
    if (config->nCounters) devGpuCtx_h->counters = proxyCtx->countersDev + (size_t)contextId * config->nCounters;
    devGpuCtx_h->signals = proxyCtx->signalsDev + (size_t)contextId * config->nSignals;
    devGpuCtx_h->pis = hostGpuCtx->pis;

    // Allocate the GFD queues, CIs, counters, signals and test/wait variables on the either the CPU
    // or GPU.
    NCCLCHECKGOTO(allocMemCPUAccessible(&hostGpuCtx->queues, &devGpuCtx_h->queues, queuesLength, 0,
                                        NULL, nullptr, true /*forceHost*/), ret, fail);
    NCCLCHECKGOTO(allocMemCPUAccessible(&hostGpuCtx->cis, &devGpuCtx_h->cis, cComm->nRanks,
                                        hggcHostAllocWriteCombined, &hostGpuCtx->cisGdrHandle),
                  ret, fail);
  }

  NCCLCHECKGOTO(ncclHggcCalloc(&devGpuCtx_d, nContexts, NULL), ret, fail);
  // Copy the proxy's devGpuCtx to the GPU
  NCCLCHECKGOTO(ncclHggcMemcpy(devGpuCtx_d, devGpuCtxArray_h, nContexts), ret, fail);

  NCCLCHECKGOTO(ncclCalloc(&devHandle, 1), ret, fail);
  devHandle->netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
  devHandle->netDeviceVersion = PCCL_GIN_PROXY_VERSION;
  devHandle->handle = (void *)devGpuCtx_d;
  devHandle->size = 0;
  devHandle->needsProxyProgress = 1;

  proxyCtx->devHandle = devHandle;

  // Host-only consumers (e.g. the RMA proxy) pass outDevHandle == NULL.
  if (outDevHandle) *outDevHandle = devHandle;
  *outGinCtx = proxyCtx;

  free(devGpuCtxArray_h);

  return ncclSuccess;

fail:
  if (devGpuCtxArray_h) free(devGpuCtxArray_h);
  if (devHandle) {
    if (devHandle->handle) (void)ncclHggcFree((void *)devHandle->handle);
    free(devHandle);
  } else if (devGpuCtx_d) {
    (void)ncclHggcFree(devGpuCtx_d);
  }
  if (proxyCtx) (void)ncclGinProxyDestroyContext(proxyCtx);
  return ret;
}

static ncclResult_t ncclGinProxyCreateContext(void* collComm, ncclGinConfig_v13_t* config,
                                              void** ginCtx, ncclNetDeviceHandle_v11_t** devHandle) {
  return ginProxyCreateContext(collComm, config, nullptr, ginCtx, devHandle);
}

ncclResult_t ncclGinProxyCreateContext_v15(void* collComm, ncclGinConfig_v15_t* config, void** ginCtx,
                                           ncclNetDeviceHandle_v11_t** devHandle) {
  ncclGinConfig_v13_t base = {config->nSignals, config->nCounters, config->nContexts, config->queueDepth,
                              config->trafficClass};
  return ginProxyCreateContext(collComm, &base, config, ginCtx, devHandle);
}

static ncclResult_t ncclGinProxyDestroyContext(void *ginCtx) {
  if (!ginCtx) return ncclSuccess;
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;
  ncclResult_t ret = ncclSuccess;

  ncclGin_t* ginBackend = ctx->backend;
  if (ctx->ginCtx) {
    ncclResult_t r = ginBackend->destroyContext(ctx->ginCtx);
    if (r != ncclSuccess) { WARN("ginBackend->destroyContext failed: %d", r); ret = r; }
  }

  // Free counters
  if (ctx->counters || ctx->countersGdrHandle) {
    ncclResult_t r = freeMemCPUAccessible(ctx->counters, ctx->countersGdrHandle);
    if (r != ncclSuccess) { WARN("freeMemCPUAccessible(counters) failed: %d", r); if (ret == ncclSuccess) ret = r; }
  }

  // Free signals
  if (ctx->collComm && ctx->signalsMhandle) {
    ncclResult_t r = ginBackend->deregMrSym(ctx->collComm, ctx->signalsMhandle);
    if (r != ncclSuccess) { WARN("deregMrSym(signals) failed: %d", r); if (ret == ncclSuccess) ret = r; }
  }
  if (ctx->signalsDev) {
    ncclResult_t r = ncclHgMemFree(ctx->signalsDev);
    if (r != ncclSuccess) { WARN("pcclHgMemFree(signalsDev) failed: %d", r); if (ret == ncclSuccess) ret = r; }
  }

  // Free hostGpuCtx and its allocations
  if (ctx->hostGpuCtx) {
    for (int contextId = 0; contextId < ctx->nContexts; contextId++) {
      struct ginProxyHostGpuCtx *hostGpuCtx = ctx->hostGpuCtx + contextId;
      if (hostGpuCtx->cisShadow) free(hostGpuCtx->cisShadow);
      if (hostGpuCtx->sis) free(hostGpuCtx->sis);
      if (hostGpuCtx->pis) {
        ncclResult_t r = ncclHggcFree(hostGpuCtx->pis);
        if (r != ncclSuccess) { WARN("pcclHggcFree(pis) failed: %d", r); if (ret == ncclSuccess) ret = r; }
      }
      if (hostGpuCtx->states) free(hostGpuCtx->states);
      if (ctx->collComm && hostGpuCtx->inlinesMhandle) {
        ncclResult_t r = ginBackend->deregMrSym(ctx->collComm, hostGpuCtx->inlinesMhandle);
        if (r != ncclSuccess) { WARN("deregMrSym(inlines) failed: %d", r); if (ret == ncclSuccess) ret = r; }
      }
      free(hostGpuCtx->inlines);
      if (hostGpuCtx->queues) {
        ncclResult_t r = freeMemCPUAccessible(hostGpuCtx->queues, NULL);
        if (r != ncclSuccess) { WARN("freeMemCPUAccessible(queues) failed: %d", r); if (ret == ncclSuccess) ret = r; }
      }
      if (hostGpuCtx->cis || hostGpuCtx->cisGdrHandle) {
        ncclResult_t r = freeMemCPUAccessible(hostGpuCtx->cis, hostGpuCtx->cisGdrHandle);
        if (r != ncclSuccess) { WARN("freeMemCPUAccessible(cis) failed: %d", r); if (ret == ncclSuccess) ret = r; }
      }
    }
    free(ctx->hostGpuCtx);
  }

  ncclNetDeviceHandle_t *devHandle = (ncclNetDeviceHandle_t *)ctx->devHandle;
  if (devHandle) {
    if (devHandle->handle) {
      ncclResult_t r = ncclHggcFree((void *)devHandle->handle);
      if (r != ncclSuccess) { WARN("pcclHggcFree(devHandle->handle) failed: %d", r); if (ret == ncclSuccess) ret = r; }
    }
    free(devHandle);
  }

  free(ctx);
  return ret;
}

static ncclResult_t ncclGinProxyProgress(void *ginCtx) {
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;

  for (int contextId = 0; contextId < ctx->nContexts; contextId++) {
    struct ginProxyHostGpuCtx *hostGpuCtx = ctx->hostGpuCtx + contextId;
    NCCLCHECK(proxyGinPollCompletions(ctx->collComm, ctx, hostGpuCtx));
    for (int targetRank = 0; targetRank < ctx->nRanks; targetRank++) {
      for (int p = 0; p < ctx->pollBatch; ++p) {
        ncclGinProxyGfd_t gfd;
        ginProxyGfdState* state;
        if (!proxyGinPollGfd(hostGpuCtx, targetRank, &gfd, &state)) break;
        ncclResult_t ret = proxyGinProcessGfd(ctx, hostGpuCtx, targetRank, &gfd, state);
        if (ret != ncclSuccess) {
          COMPILER_ATOMIC_STORE(&ctx->hasError, true, std::memory_order_release);
          return ret;
        }
        if (hostGpuCtx->outstandingTail) hostGpuCtx->outstandingTail->next = state;
        else hostGpuCtx->outstandingHead = state;
        hostGpuCtx->outstandingTail = state;
      }
    }
  }
  if (ctx->backend->ginProgress) NCCLCHECK(ctx->backend->ginProgress(ctx->ginCtx));
  return ncclSuccess;
}

static ncclResult_t ncclGinProxyQueryLastError(void *ginCtx, bool *hasError) {
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;
  *hasError = COMPILER_ATOMIC_LOAD(&ctx->hasError, std::memory_order_acquire);
  if (!*hasError && ctx->backend->queryLastError)
    NCCLCHECK(ctx->backend->queryLastError(ctx->ginCtx, hasError));
  return ncclSuccess;
}

static ncclResult_t ncclGinProxyFinalize(void* ctx) {
  auto* wrapper = static_cast<ginProxyInstance*>(ctx);
  ncclResult_t ret = wrapper->backend->finalize ? wrapper->backend->finalize(wrapper->instance) : ncclSuccess;
  free(wrapper);
  return ret;
}

ncclResult_t ncclGinProxyInit(ncclGin_t** proxyGin, void** ginInstance) {
  ginProxyInstance* wrapper;
  NCCLCHECK(ncclCalloc(&wrapper, 1));
  wrapper->backend = *proxyGin;
  wrapper->instance = *ginInstance;
  wrapper->api = **proxyGin;
  wrapper->api.listen = ncclGinProxyListen;
  wrapper->api.connect = ncclGinProxyConnect;
  wrapper->api.createContext = ncclGinProxyCreateContext;
  wrapper->api.regMrSym = ncclGinProxyRegMrSym;
  wrapper->api.regMrSymDmaBuf = nullptr; // Handled by ncclGinProxyRegMrSym.
  wrapper->api.deregMrSym = ncclGinProxyDeregMrSym;
  wrapper->api.destroyContext = ncclGinProxyDestroyContext;
  wrapper->api.closeColl = ncclGinProxyCloseColl;
  wrapper->api.closeListen = ncclGinProxyCloseListen;
  wrapper->api.ginProgress = ncclGinProxyProgress;
  wrapper->api.queryLastError = ncclGinProxyQueryLastError;
  wrapper->api.finalize = ncclGinProxyFinalize;
  *proxyGin = &wrapper->api;
  *ginInstance = wrapper;
  return ncclSuccess;
}
