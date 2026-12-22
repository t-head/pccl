/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <hggc_runtime.h>
#include <hggc.h>
#include "pccl.h"
#include "alloc.h"
#include "checks.h"
#include "gdrwrap.h"
#include "pccl_internal.h"
#include "comm.h"
#include "compiler.h"
#include "rma/rma.h"
#include "rma/rma_proxy.h"
#include "dev_runtime.h"

// ---- Descriptor build ----

static ncclResult_t ncclRmaProxyPutDescFromTask(struct pcclComm* comm, struct ncclRmaProxyCtx* rmaProxyCtx,
                          struct ncclKernelPlan* plan, struct ncclTaskRma* task, struct ncclRmaProxyDesc* desc)
{
  desc->rmaDescState = ncclRmaDescStateReady;
  int ginCommIdx = task->ctx % comm->rmaState.rmaProxyState.ginCommCount;
  desc->putSignal.srcOff = ncclDevrGetWinOffset(task->srcWinHost) + task->srcWinOffset;
  desc->putSignal.srcHandle = ncclDevrGetRmaDevWin(task->srcWinHost, ginCommIdx);
  desc->putSignal.dstOff = ncclDevrGetWinOffset(task->peerWinHost) + task->peerWinOffset;
  desc->putSignal.dstHandle = ncclDevrGetRmaDevWin(task->peerWinHost, ginCommIdx);
  desc->putSignal.size = task->count * ncclTypeSize(task->datatype);
  desc->putSignal.targetRank = task->peer;
  desc->putSignal.request = NULL;
  desc->opSeq = ++rmaProxyCtx->opSeqs[task->peer];
  desc->readySeq = &rmaProxyCtx->readySeqs[task->peer];
  desc->readySeqDev = &rmaProxyCtx->readySeqsDev[task->peer];
  desc->readySeqGdrHandle = rmaProxyCtx->readySeqsGdrHandle;
  desc->doneSeq = &rmaProxyCtx->doneSeqs[task->peer];
  desc->doneSeqDev = &rmaProxyCtx->doneSeqsDev[task->peer];
  desc->doneSeqGdrHandle = rmaProxyCtx->doneSeqsGdrHandle;

  if (task->signalMode == NCCL_SIGNAL_NONE) {
    desc->putSignal.signal.op = 0;
  }
  else if (task->signalMode == NCCL_SIGNAL) {
    desc->putSignal.signal.op = NCCL_NET_SIGNAL_OP_ADD;
    desc->putSignal.signal.offset = comm->rank * sizeof(uint64_t);
    desc->putSignal.signal.signalMhandle = rmaProxyCtx->signalsGinHandle;
    desc->putSignal.signal.val = 1;
  }
  return ncclSuccess;
}

// ---- Descriptor destroy ----

ncclResult_t ncclRmaProxyDestroyDescNonPersistent(struct ncclRmaProxyDesc* desc) {
  NCCLCHECK(ncclFree(desc));
  return ncclSuccess;
}

// ---- Queue management ----

bool ncclRmaProxyCircularBufFull(struct ncclRmaProxyCtx* ctx, int peer) {
  uint32_t pi = COMPILER_ATOMIC_LOAD_32(&ctx->pis[peer], std::memory_order_relaxed);
  uint32_t ci = COMPILER_ATOMIC_LOAD_32(&ctx->cis[peer], std::memory_order_acquire);
  return (pi - ci) >= ctx->queueSize;
}

bool ncclRmaProxyCircularBufEmpty(struct ncclRmaProxyCtx* ctx, int peer) {
  uint32_t ci = COMPILER_ATOMIC_LOAD_32(&ctx->cis[peer], std::memory_order_relaxed);
  uint32_t pi = COMPILER_ATOMIC_LOAD_32(&ctx->pis[peer], std::memory_order_acquire);
  return ci == pi;
}

static inline ncclResult_t ncclRmaProxyEnqueueNonPersistentDesc(
    struct ncclRmaProxyCtx* ctx, int peer, struct ncclRmaProxyDesc* desc) {
  uint32_t pi = COMPILER_ATOMIC_LOAD_32(&ctx->pis[peer], std::memory_order_relaxed);
  uint32_t idx = pi & (ctx->queueSize - 1);
  ctx->circularBuffers[peer * ctx->queueSize + idx] = desc;
  // Advance PI with RELEASE to ensure descriptor write is visible
  COMPILER_ATOMIC_STORE_32(&ctx->pis[peer], pi + 1, std::memory_order_release);
  return ncclSuccess;
}

// ---- Stream memops ----

// Wrapper for hgStreamBatchMemOp that handles the 255 operations per call limit.
static ncclResult_t ncclRmaProxyBatchMemOp(hggcStream_t stream, unsigned int numOps,
                                           HGstreamBatchMemOpParams* batchParams) {
  ncclResult_t ret = ncclSuccess;
  const unsigned int maxOpsPerBatch = 255;

  for (unsigned int offset = 0; offset < numOps; offset += maxOpsPerBatch) {
    unsigned int opsInThisChunk = (numOps - offset < maxOpsPerBatch) ? (numOps - offset) : maxOpsPerBatch;
    HGCHECKGOTO(hgStreamBatchMemOp(stream, opsInThisChunk, &batchParams[offset], 0), ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}

// ---- Launch-time API ----

ncclResult_t ncclRmaProxyPutLaunch(struct pcclComm* comm, struct ncclKernelPlan* plan, hggcStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  if (!comm->rmaState.rmaProxyState.connected) {
    ERROR("RMA proxy is not connected");
    return ncclInternalError;
  }

  int ctx = plan->rmaArgs->ctx;
  int nRmaTasksProxy = plan->rmaArgs->nRmaTasksProxy;
  struct ncclRmaProxyCtx * rmaProxyCtx = (struct ncclRmaProxyCtx *)comm->rmaState.rmaProxyState.rmaProxyCtxs[ctx];

  int opsPerTask = 2;
  struct ncclRmaProxyDesc *desc = nullptr;
  HGstreamBatchMemOpParams* batchParams = nullptr;
  NCCLCHECK(ncclCalloc(&batchParams, opsPerTask * nRmaTasksProxy));

  int batchIdx = 0;

  for (int i = 0; i < nRmaTasksProxy; i++) {
    struct ncclTaskRma* task = ncclIntruQueueHead(&plan->rmaTaskQueueProxy);
    if (task == nullptr || task->ctx != ctx) {
      ERROR("RMA proxy Put: invalid task or context");
      ret = ncclInternalError;
      goto fail;
    }
    int peer = task->peer;

    // Wait for circular buffer slot, flushing batch if needed
    while (ncclRmaProxyCircularBufFull(rmaProxyCtx, peer)) {
      // A failed issue leaves the slot pending and stops the progress thread.
      if (COMPILER_ATOMIC_LOAD_32(comm->abortFlag, std::memory_order_acquire)) {
        ret = ncclInternalError;
        goto fail;
      }
      ret = COMPILER_ATOMIC_LOAD_32(&comm->rmaState.rmaProxyState.asyncResult, std::memory_order_acquire);
      if (ret != ncclSuccess) goto fail;
      if (batchIdx > 0) {
        NCCLCHECKGOTO(ncclRmaProxyBatchMemOp(stream, batchIdx, batchParams), ret, fail);
        NCCLCHECKGOTO(ncclRmaProxyBatchMemOp(stream, batchIdx, batchParams + nRmaTasksProxy), ret, fail);
        batchIdx = 0;
      }
      std::this_thread::yield();
    }

    NCCLCHECKGOTO(ncclCalloc(&desc, 1), ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyPutDescFromTask(comm, rmaProxyCtx, plan, task, desc), ret, fail);

    // Prepare the readySeq write operation
    batchParams[batchIdx].writeValue.operation = HG_STREAM_MEM_OP_WRITE_VALUE_64;
    batchParams[batchIdx].writeValue.address = (HGdeviceptr)desc->readySeqDev;
    batchParams[batchIdx].writeValue.value64 = desc->opSeq;
    batchParams[batchIdx].writeValue.flags = HG_STREAM_WRITE_VALUE_DEFAULT;

    // Prepare the doneSeq wait operation
    batchParams[batchIdx+nRmaTasksProxy].waitValue.operation = HG_STREAM_MEM_OP_WAIT_VALUE_64;
    batchParams[batchIdx+nRmaTasksProxy].waitValue.address = (HGdeviceptr)desc->doneSeqDev;
    batchParams[batchIdx+nRmaTasksProxy].waitValue.value64 = desc->opSeq;
    batchParams[batchIdx+nRmaTasksProxy].waitValue.flags = HG_STREAM_WAIT_VALUE_GEQ;

    INFO(NCCL_COLL, "ncclRmaProxyPutLaunch enqueued Desc: rank=%d peer=%d ctx=%d size=%ld signalMode=%d readySeq=%lu doneSeq=%lu",
      comm->rank, task->peer, ctx, task->count * ncclTypeSize(task->datatype), task->signalMode, (uint64_t)desc->opSeq, (uint64_t)desc->opSeq);

    // Enqueue descriptor to queue
    NCCLCHECKGOTO(ncclRmaProxyEnqueueNonPersistentDesc(rmaProxyCtx, peer, desc), ret, fail);
    desc = nullptr;

    batchIdx++;

    // Free the task
    ncclIntruQueueDequeue(&plan->rmaTaskQueueProxy);
    ncclMemoryPoolFree(&comm->memPool_ncclTaskRma, task);
  }

  // Execute batch
  if (batchIdx == nRmaTasksProxy) {
    NCCLCHECKGOTO(ncclRmaProxyBatchMemOp(stream, opsPerTask*nRmaTasksProxy, batchParams), ret, fail);
  } else {
    NCCLCHECKGOTO(ncclRmaProxyBatchMemOp(stream, batchIdx, batchParams), ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyBatchMemOp(stream, batchIdx, batchParams+nRmaTasksProxy), ret, fail);
  }

exit:
  NCCLCHECKIGNORE(ncclFree(batchParams), ret);
  return ret;
fail:
  NCCLCHECKIGNORE(ncclFree(desc), ret);
  goto exit;
}



ncclResult_t ncclRmaProxyWaitLaunch(struct pcclComm* comm, struct ncclKernelPlan* plan, hggcStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  if (!comm->rmaState.rmaProxyState.connected) {
    ERROR("RMA proxy is not connected");
    return ncclInternalError;
  }

  int ctx = plan->rmaArgs->ctx;
  struct ncclRmaProxyCtx* rmaProxyCtx = (struct ncclRmaProxyCtx*)comm->rmaState.rmaProxyState.rmaProxyCtxs[ctx];

  struct ncclTaskRma* task = ncclIntruQueueHead(&plan->rmaTaskQueueProxy);
  if (task == nullptr || task->func != ncclFuncWaitSignal ||
      task->ctx != ctx || plan->rmaArgs->nRmaTasksProxy != 1) {
    ERROR("RMA proxy WaitSignal: invalid task or plan");
    return ncclInternalError;
  }
  ncclIntruQueueDequeue(&plan->rmaTaskQueueProxy);

  size_t opIdx = 0;
  HGstreamBatchMemOpParams* batchParams = nullptr;

  if (task->signalMode == NCCL_SIGNAL) {
    // Direct hgStreamWaitValue on vidmem signals
    NCCLCHECKGOTO(ncclCalloc(&batchParams, task->npeers), ret, fail);
    for (int i = 0; i < task->npeers; i++) {
      int peerRank = task->peers[i];
      uint64_t waitValue = rmaProxyCtx->signalsHost[peerRank] + task->nsignals[i];
      rmaProxyCtx->signalsHost[peerRank] = waitValue;

      batchParams[opIdx].waitValue.operation = HG_STREAM_MEM_OP_WAIT_VALUE_64;
      batchParams[opIdx].waitValue.address = (HGdeviceptr)&rmaProxyCtx->signalsDev[peerRank];
      batchParams[opIdx].waitValue.value64 = waitValue;
      batchParams[opIdx].waitValue.flags = HG_STREAM_WAIT_VALUE_GEQ;
      opIdx++;
    }
    NCCLCHECKGOTO(ncclRmaProxyBatchMemOp(stream, opIdx, batchParams), ret, fail);
  }

exit:
  NCCLCHECKIGNORE(ncclFree(task->peers), ret);
  NCCLCHECKIGNORE(ncclFree(task->nsignals), ret);
  NCCLCHECKIGNORE(ncclFree(batchParams), ret);
  ncclMemoryPoolFree(&comm->memPool_ncclTaskRma, task);
  return ret;
fail:
  goto exit;
}
