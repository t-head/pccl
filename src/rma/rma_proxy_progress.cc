/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "pccl.h"
#include "checks.h"
#include "compiler.h"
#include "comm.h"
#include "rma/rma_proxy.h"

static inline bool ncclRmaProxyCanIssueRequest(struct ncclRmaProxyCtx* ctx, int targetRank) {
  return ctx->inflightRequests[targetRank] < ctx->maxInflightRequests;
}

// Callers check credit before issuing; only a successful, tracked request consumes it.
static ncclResult_t ncclRmaProxyIssuePutSignal(
    ncclGin_t* ncclGin, struct ncclRmaProxyCtx* ctx, struct ncclRmaPutSignalDesc* ps) {
  if (ps->signal.op == 0) {
    NCCLCHECK(ncclGin->iput(ctx->ginCtx, 0,
      ps->srcOff, ps->srcHandle, ps->size, ps->dstOff, ps->dstHandle, ps->targetRank, &ps->request));
  } else {
    NCCLCHECK(ncclGin->iputSignal(ctx->ginCtx, 0,
      ps->srcOff, ps->srcHandle, ps->size, ps->dstOff, ps->dstHandle,
      ps->targetRank, ps->signal.offset, ps->signal.signalMhandle, ps->signal.val, ps->signal.op, &ps->request));
  }
  if (ps->request == nullptr) {
    ERROR("RMA proxy iput/iputSignal returned success with NULL request");
    return ncclInternalError;
  }
  ctx->inflightRequests[ps->targetRank]++;
  return ncclSuccess;
}

static ncclResult_t ncclRmaProxyTestPutSignal(
    ncclGin_t* ncclGin, struct ncclRmaProxyCtx* ctx, struct ncclRmaPutSignalDesc* ps, int* done) {
  if (ps->request == nullptr || ctx->inflightRequests[ps->targetRank] == 0) {
    ERROR("RMA proxy tested request with NULL handle or no inflight credit");
    return ncclInternalError;
  }
  NCCLCHECK(ncclGin->test(ctx->ginCollComm, ps->request, done));
  if (*done) {
    ctx->inflightRequests[ps->targetRank]--;
    ps->request = nullptr;
  }
  return ncclSuccess;
}

// Poll and test completion of InProgress Descs for a given peer
// Returns after testing head Desc (stops on first incomplete to enforce FIFO)
static ncclResult_t ncclRmaProxyPollNonPersistCompletion(ncclGin_t *ncclGin, struct ncclRmaProxyCtx *ctx, int peer) {
  while (true) {
    struct ncclRmaProxyDesc *inProgressDesc = ncclIntruQueueHead(&ctx->inProgressQueues[peer]);
    if (inProgressDesc == NULL) break;  // No InProgress Descs

    int done = 0;
    NCCLCHECK(ncclRmaProxyTestPutSignal(ncclGin, ctx, &inProgressDesc->putSignal, &done));
    if (done) {
      INFO(NCCL_COLL, "Rank %d ncclRmaProxyPollNonPersistCompletion: targetRank=%d descSeq=%lu COMPLETED, updating doneSeq",
        ctx->comm->rank, inProgressDesc->putSignal.targetRank, inProgressDesc->opSeq);

      // Update the doneSeq for the target rank with RELEASE to ensure GPU sees it
      COMPILER_ATOMIC_STORE(inProgressDesc->doneSeq, inProgressDesc->opSeq, std::memory_order_release); // sync with the custreamWait aquire semantic
      // Dequeue and free the completed Desc
      ncclIntruQueueDequeue(&ctx->inProgressQueues[peer]);
      NCCLCHECK(ncclRmaProxyDestroyDescNonPersistent(inProgressDesc));
    } else {
      // Head is not done - stop testing to enforce FIFO completion order
      break;
    }
  }
  return ncclSuccess;
}

// Poll and issue ready Pending Descs for a given peer
// Moves ready Descs from pending queue to InProgress queue
static ncclResult_t ncclRmaProxyPollNonPersistDesc(ncclGin_t *ncclGin, struct ncclRmaProxyCtx *ctx, int peer) {
  while (true) {
    if (ncclRmaProxyCircularBufEmpty(ctx, peer)) break;

    uint32_t ci = COMPILER_ATOMIC_LOAD_32(&ctx->cis[peer], std::memory_order_relaxed);
    uint32_t idx = ci & (ctx->queueSize - 1);
    struct ncclRmaProxyDesc *pendingDesc = ctx->circularBuffers[peer * ctx->queueSize + idx];

    // Check if this Desc is ready to be issued
    uint64_t readySeq = COMPILER_ATOMIC_LOAD(pendingDesc->readySeq, std::memory_order_acquire);
    if (readySeq >= pendingDesc->opSeq) {
      if (!ncclRmaProxyCanIssueRequest(ctx, pendingDesc->putSignal.targetRank)) break;
      NCCLCHECK(ncclRmaProxyIssuePutSignal(ncclGin, ctx, &pendingDesc->putSignal));

      // Enqueue to InProgress queue (no lock needed - progress thread only)
      ncclIntruQueueEnqueue(&ctx->inProgressQueues[peer], pendingDesc);
      // Release the pending slot only after ownership transfers to the in-progress queue.
      COMPILER_ATOMIC_STORE_32(&ctx->cis[peer], ci + 1, std::memory_order_release);

      INFO(NCCL_COLL, "Rank %d ncclRmaProxyPollNonPersistDesc: targetRank=%d descSeq=%lu readySeq=%lu srcOff=%lu srcHandle=%p dstOff=%lu dstHandle=%p size=%lu - issuing network operation",
        ctx->comm->rank, pendingDesc->putSignal.targetRank, pendingDesc->opSeq, readySeq, pendingDesc->putSignal.srcOff, pendingDesc->putSignal.srcHandle, pendingDesc->putSignal.dstOff, pendingDesc->putSignal.dstHandle, pendingDesc->putSignal.size);
    } else {
      // ReadySeq not ready yet - stop processing this peer's pending queue to maintain FIFO order
      break;
    }
  }
  return ncclSuccess;
}

// Checks the RMA proxy progress.
ncclResult_t ncclRmaProxyProgress(ncclGin_t *ncclGin, void *rmaProxyCtx) {
  struct ncclRmaProxyCtx *ctx = (struct ncclRmaProxyCtx *)rmaProxyCtx;
  if (ncclGin->ginProgress) NCCLCHECK(ncclGin->ginProgress(ctx->ginCtx));
  if (ncclGin->queryLastError) {
    bool hasError = false;
    NCCLCHECK(ncclGin->queryLastError(ctx->ginCtx, &hasError));
    if (hasError) return ncclRemoteError;
  }

  // Loop through each peer's queues
  for (int i = 0; i < ctx->comm->nRanks; i++) {
    // Step 1: Poll completion of InProgress Descs
    NCCLCHECK(ncclRmaProxyPollNonPersistCompletion(ncclGin, ctx, i));

    // Step 2: Poll and issue ready Pending Descs
    NCCLCHECK(ncclRmaProxyPollNonPersistDesc(ncclGin, ctx, i));
  }
  return ncclSuccess;
}
