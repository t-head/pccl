/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "group.h"
#include "argcheck.h"
#include "debug.h"
#include "enqueue.h"
#include "transport.h"
#include "symmetric.h"
#include "ce_coll.h"
#include "rma/rma.h"
#include <assert.h>
#include "hgtx.h"
#include "dev_runtime.h"
#include <utility>

thread_local int ncclGroupDepth = 0; // depth of ncclGroupStart nesting
thread_local ncclResult_t ncclGroupError = ncclSuccess;
thread_local ncclComm_t ncclGroupCommHead[ncclGroupTaskTypeNum] = {nullptr};
thread_local ncclComm_t ncclGroupCommPreconnectHead = nullptr;
thread_local struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> ncclAsyncJobs;
thread_local int ncclGroupBlocking = -1; /* default mode */
thread_local bool ncclGroupJobAbortFlag = false;

bool ncclAsyncMode() {
  return ncclGroupDepth > 0;
}

void* ncclAsyncJobMain(void* arg);

ncclResult_t ncclAsyncLaunch(
    struct ncclAsyncJob* job,
    ncclResult_t(*func)(struct ncclAsyncJob*),
    void(*undo)(struct ncclAsyncJob*),
    void(*destructor)(void*), ncclComm_t comm
  ) {
  ncclResult_t ret = ncclSuccess;

  job->destroyFlag = comm->destroyFlag;
  if (ncclGroupDepth == 0) {
    ret = func(job);
    if (ret != ncclSuccess && undo) undo(job);
    if (destructor) destructor(job);
  } else {
    job->func = func;
    job->undo = undo;
    job->destructor = destructor;
    job->abortFlag = comm->abortFlag;
    job->abortFlagDev = comm->abortFlagDev;
    job->childAbortFlag = comm->childAbortFlag;
    job->childAbortFlagDev = comm->childAbortFlagDev;
    job->state = ncclGroupJobRunning;
    job->comm = comm;
    /* check if there are blocking and nonblocking comms at the same time in group. */
    if (comm->destroyFlag) {
      ncclGroupBlocking = 1;
    } else if (ncclGroupBlocking == -1) {
      /* first met communicator */
      ncclGroupBlocking = comm->config.blocking;
    } else if (ncclGroupBlocking != comm->config.blocking) {
      ERROR("Blocking and nonblocking communicators are not allowed in the same group.");
      ret = ncclInvalidArgument;
    }
    if (ret == ncclSuccess) {
      ncclIntruQueueEnqueue(&ncclAsyncJobs, job);
    } else {
      // no need to undo, the job hasn't run
      if (destructor) destructor(job);
    }
  }

  return ret;
}

void* ncclAsyncJobMain(void* arg) {
  struct ncclAsyncJob* job = (struct ncclAsyncJob*)arg;
  job->result = job->func(job);
  if (job->result != ncclSuccess) {
    INFO(NCCL_INIT,"%s:%d -> %d [Async thread]", __FILENAME__, __LINE__, job->result);
  }
  __atomic_store_n(&job->state, ncclGroupJobDone, __ATOMIC_RELEASE);
  return arg;
}

ncclResult_t ncclAsyncJobComplete(struct ncclAsyncJob* job) {
  ncclResult_t ret;
  SYSCHECK(pthread_join(job->thread, NULL), "pthread_join");
  if (job->result != ncclSuccess) {
    ERROR("pcclAsyncJobComplete: job %p failed, job error %d", job, job->result);
  }
  ret = job->result;
  if (job->destructor) job->destructor((void*)job);
  return ret;
}

NCCL_API(ncclResult_t, pcclGroupStart);
ncclResult_t pcclGroupStart() {
  ncclResult_t ret = ncclSuccess;
  PCCL_HGTX3_FUNC_RANGE;

  TRACE_CALL("PCCL API: pcclGroupStart()");
  NCCLCHECK(ncclGroupStartInternal());

  return ret;
}

NCCL_API(ncclResult_t, pcclGroupEnd);
ncclResult_t pcclGroupEnd() {
  ncclResult_t ret = ncclSuccess;
  PCCL_HGTX3_FUNC_RANGE;
  TRACE_CALL("PCCL API: pcclGroupEnd()");
  NCCLCHECKGOTO(ncclGroupEndInternal(), ret, exit);
exit:
  return ret;
}

NCCL_API(ncclResult_t, pcclGroupSimulateEnd, ncclSimInfo_t* simInfo);
ncclResult_t pcclGroupSimulateEnd(ncclSimInfo_t* simInfo) {
  ncclResult_t ret = ncclSuccess;
  PCCL_HGTX3_FUNC_RANGE;
  TRACE_CALL("PCCL API: pcclGroupSimulateEnd()");
  NCCLCHECKGOTO(ncclGroupEndInternal(simInfo), ret, exit);
exit:
  return ret;
}

struct ncclPreconnectJob {
  struct ncclAsyncJob base;
  ncclComm_t comm;
  bool* algoNeedConnect;
};

ncclResult_t ncclP2pPreconnectFunc(struct ncclAsyncJob* job_) {
  struct ncclPreconnectJob* job = (struct ncclPreconnectJob*)job_;
  ncclComm_t comm = job->comm;
  HGGCCHECK(hggcSetDevice(comm->hggcDev));
  if (!job_->isThreadMain && CPU_COUNT(&comm->cpuAffinity)) sched_setaffinity(0, sizeof(cpu_set_t), &comm->cpuAffinity);
  NCCLCHECK(ncclTransportP2pSetup(comm, NULL, 1));
  INFO(NCCL_ALLOC, "comm %p totally used %ldB %ldB(sharedRes) device memory after pcclTransportP2pSetup splitShare %d nranks %d rank %d", comm, comm->devMemUsed, comm->sharedRes->devMemUsed, comm->config.splitShare, comm->nRanks, comm->rank);
  INFO(NCCL_ALLOC, "comm %p totally used %ldB %ldB(sharedRes) pinned memory after pcclTransportP2pSetup splitShare %d nranks %d rank %d", comm, comm->pinnedMemUsed, comm->sharedRes->pinnedMemUsed, comm->config.splitShare, comm->nRanks, comm->rank);
  return ncclSuccess;
}

static size_t getP2pChunkSize(size_t totalSize, int minChannels, int maxChannels, size_t minSize, size_t maxSize) {
  size_t size = std::max(minSize, DIVUP(totalSize, minChannels));
  int nChannels = minChannels;
  while (size > maxSize && nChannels <= maxChannels/2) {
    nChannels *= 2;
    size = DIVUP(totalSize, nChannels);
  }
  ALIGN_SIZE(size, minSize);
  return size;
}

static ncclResult_t ncclCollPreconnect(ncclComm_t comm, bool* algoNeedConnect) {
  for (int i = 0; i < NCCL_NUM_ALGORITHMS; ++i) {
    if (algoNeedConnect[i]) {
      switch (i) {
        case NCCL_ALGO_RING: {
          NCCLCHECK(ncclTransportRingConnect(comm));
          break;
        }
        case NCCL_ALGO_TREE: {
          NCCLCHECK(ncclTransportTreeConnect(comm));
          break;
        }
        case NCCL_ALGO_FC: {
          NCCLCHECK(ncclTransportFcConnect(comm));
          break;
        }
        case NCCL_ALGO_PAT: {
          NCCLCHECK(ncclTransportPatConnect(comm));
          break;
        }
        // Yes, it's a dead code.  That's fine...
        // coverity[dead_error_begin]
        default: {
          NCCLCHECK(ncclInternalError);
        }
      }
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclCollPreconnectFunc(struct ncclAsyncJob* job_) {
  struct ncclPreconnectJob* job = (struct ncclPreconnectJob*)job_;
  ncclComm_t comm = job->comm;
  ncclResult_t ret = ncclSuccess;

  if (!job_->isThreadMain) HGGCCHECK(hggcSetDevice(comm->hggcDev));
  if (!job_->isThreadMain && CPU_COUNT(&comm->cpuAffinity)) sched_setaffinity(0, sizeof(cpu_set_t), &comm->cpuAffinity);
  NCCLCHECKGOTO(ncclCollPreconnect(comm, job->algoNeedConnect), ret, fail);
  INFO(NCCL_ALLOC, "comm %p totally used %ldB %ldB(sharedRes) device memory after pcclCollPreconnectFunc splitShare %d nranks %d rank %d", comm, comm->devMemUsed, comm->sharedRes->devMemUsed, comm->config.splitShare, comm->nRanks, comm->rank);
  INFO(NCCL_ALLOC, "comm %p totally used %ldB %ldB(sharedRes) pinned memory after pcclCollPreconnectFunc splitShare %d nranks %d rank %d", comm, comm->pinnedMemUsed, comm->sharedRes->pinnedMemUsed, comm->config.splitShare, comm->nRanks, comm->rank);

exit:
  ncclFree(job->algoNeedConnect);
  return ret;
fail:
  goto exit;
}

struct ncclGroupDebugJob {
  struct ncclAsyncJob base;
  ncclComm_t comm;
  ncclResult_t checkResult;
};

// Only native Send/Recv can be needed by a peer before it enters the check.
// Keep connections from lowered collectives pending until registration agrees.
static ncclResult_t preconnectNativeP2p(struct ncclAsyncJob* job_) {
  auto* job = (struct ncclPreconnectJob*)job_;
  ncclComm_t comm = job->comm;
  auto* pending = reinterpret_cast<uint64_t*>(job + 1);
  auto native = [](ncclTaskP2p* task) {
    for (; task; task = task->next)
      if (task->func == task->collAPI) return true;
    return false;
  };
  bool connect = false;
  for (int r = 0; r < comm->nRanks; r++) {
    auto& peer = comm->planner.peers[r];
    if (!native(ncclIntruQueueHead(&peer.sendQueue))) std::swap(comm->connectSend[r], pending[2*r]);
    if (!native(ncclIntruQueueHead(&peer.recvQueue))) std::swap(comm->connectRecv[r], pending[2*r+1]);
    connect |= comm->connectSend[r] || comm->connectRecv[r];
  }
  if (connect) NCCLCHECK(ncclP2pPreconnectFunc(job_));
  for (int r = 0; r < comm->nRanks; r++) {
    comm->connectSend[r] = pending[2*r];
    comm->connectRecv[r] = pending[2*r+1];
  }
  return ncclSuccess;
}

ncclResult_t ncclCommGroupArgsGlobalCheck(struct ncclAsyncJob* job_) {
  struct ncclGroupDebugJob* job = (struct ncclGroupDebugJob*)job_;
  ncclComm_t comm = job->comm;
  while (auto* argsInfo = ncclIntruQueueTryDequeue(&comm->argsInfoQueue)) {
    ncclResult_t ret = ncclArgsGlobalCheck(argsInfo);
    free(argsInfo);
    // PCCL's asyncJobLaunch maps worker errors to ncclInternalError and aborts peers.
    if (ret == ncclInvalidArgument) {
      job->checkResult = ret;
      break;
    }
    NCCLCHECK(ret);
  }
  return ncclSuccess;
}

struct ncclGroupSymmetricJob {
  struct ncclAsyncJob base;
  ncclComm_t comm;
};

ncclResult_t ncclCommGroupRegisterSymmetric(struct ncclAsyncJob* job_) {
  struct ncclGroupSymmetricJob* job = (struct ncclGroupSymmetricJob*)job_;
  ncclComm_t comm = job->comm;
  ncclResult_t ret = ncclSuccess;

  int savedDev;
  bool needsP2pDma = !ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue);
  HGGCCHECK(hggcGetDevice(&savedDev));
  HGGCCHECKGOTO(hggcSetDevice(comm->hggcDev), ret, fail);

  while (!ncclIntruQueueEmpty(&comm->devrState.regTaskQueue)) {
    struct ncclDevrRegTask* task = ncclIntruQueueDequeue(&comm->devrState.regTaskQueue);
    needsP2pDma |= ncclDevrWinRegEnabled(task->winFlags, ncclDevrRegisterLsa);
    ret = ncclDevrWindowRegisterInGroup(comm, task->userPtr, task->userSize, task->winFlags, task->outWinDev);
    ncclFree(task);
    if (ret != ncclSuccess) goto fail;
  }

  // Lazily allocate the p2p-DMA mailbox window the first time this comm
  // registers a symmetric window. This runs inside a per-comm parallel job
  // (asyncJobLaunch), so the bootstrap exchange inside pcclP2pDmaInitOnce is
  // safe here -- it would deadlock if done later at launch time, where
  // doLaunches walks comms sequentially on a single thread.
  if (needsP2pDma && pcclP2pDmaEnabled(comm)) {
    NCCLCHECKGOTO(pcclP2pDmaInitOnce(comm), ret, fail);
  }

  while (!ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue)) {
    struct ncclDevrCommCreateTask* task = ncclIntruQueueDequeue(&comm->devrState.commCreateTaskQueue);
    ret = ncclDevrCommCreateInternal(comm, task->reqs, task->outDevComm, /*isInternal=*/false);
    freeDevCommRequirements(task->reqs);
    ncclFree(task);
    if (ret != ncclSuccess) goto fail;
  }

  while (!ncclIntruQueueEmpty(&comm->rmaCeInitTaskQueue)) {
    struct ncclRmaCeInitTask* task = ncclIntruQueueDequeue(&comm->rmaCeInitTaskQueue);
    ret = ncclRmaCeInit(task->comm);
    ncclFree(task);
    if (ret != ncclSuccess) goto fail;
  }

  while (!ncclIntruQueueEmpty(&comm->suspendTaskQueue)) {
    struct ncclMemManagerTask* task = ncclIntruQueueDequeue(&comm->suspendTaskQueue);
    ncclComm_t taskComm = task->comm;
    ncclFree(task);
    NCCLCHECKGOTO(ncclCommMemSuspend(taskComm), ret, fail);
  }
  while (!ncclIntruQueueEmpty(&comm->resumeTaskQueue)) {
    struct ncclMemManagerTask* task = ncclIntruQueueDequeue(&comm->resumeTaskQueue);
    ncclComm_t taskComm = task->comm;
    ncclFree(task);
    NCCLCHECKGOTO(ncclCommMemResume(taskComm), ret, fail);
  }

exit:
  HGGCCHECK(hggcSetDevice(savedDev));
  return ret;
fail:
  goto exit;
}

static ncclResult_t doLaunches(ncclComm_t head) {
  ncclResult_t ret = ncclSuccess;
  ncclComm_t comm = head;
  int savedDev;
  bool useBarrier = ncclParamLaunchMode == ncclLaunchModeGroup;
  HGGCCHECK(hggcGetDevice(&savedDev));

  for (comm = head; comm != nullptr; comm = comm->groupNext[ncclGroupTaskTypeCollective]) {
    HGGCCHECKGOTO(hggcSetDevice(comm->hggcDev), ret, end);
    NCCLCHECKGOTO(ncclLaunchPrepare(comm), ret, end);
  }

  // all comm ncclLaunchKernelBefore_NoUncapturedHggc are done before ncclLaunchKernel
  // in order to configure ncclWork before the first launch to avoid acu range mode hang.
  for (comm = head; comm != nullptr; comm = comm->groupNext[ncclGroupTaskTypeCollective]) {
    HGGCCHECKGOTO(hggcSetDevice(comm->hggcDev), ret, end);
    struct ncclKernelPlan* plan = comm->planner.unlaunchedPlansHead;
    while (plan != nullptr) {
      NCCLCHECKGOTO(ncclLaunchKernelBefore_NoUncapturedHggc(comm, plan), ret, end);
      plan = plan->next;
    }
    if (useBarrier) ncclCommIntraBarrierIn(comm, 1);
  }

  while (head != nullptr) {
    bool moreRounds = false;
    for (comm = head; comm != nullptr; comm = comm->groupNext[ncclGroupTaskTypeCollective]) {
      // Drain one clique at a time in both modes. ncclGroupCommJoin keeps siblings contiguous.
      if (comm->intraComm0 != head->intraComm0) break;
      if (useBarrier) {
        moreRounds = 0 != ncclCommIntraBarrierOut(comm);
      } else {
        moreRounds |= comm->planner.unlaunchedPlansHead != nullptr;
      }
      if (moreRounds) {
        // Advance only after the callback or the launch thread owns reclamation.
        struct ncclKernelPlan* plan = comm->planner.unlaunchedPlansHead;
        struct ncclKernelPlan* next = plan ? plan->next : nullptr;
        if (plan != nullptr) {
          HGGCCHECKGOTO(hggcSetDevice(comm->hggcDev), ret, end);
          if (plan->isCeColl) {
            NCCLCHECKGOTO(ncclLaunchCeColl(comm, plan), ret, end);
          } else if (plan->isCeP2p) {
            NCCLCHECKGOTO(pcclP2pDmaLaunch(comm, plan), ret, end);
          } else if (plan->isRma) {
            NCCLCHECKGOTO(ncclLaunchRma(comm, plan), ret, end);
          } else {
            NCCLCHECKGOTO(ncclLaunchKernel(comm, plan), ret, end);
          }
        }
        // Barrier reduction input indicates if we require further rounds.
        if (useBarrier) ncclCommIntraBarrierIn(comm, next != nullptr ? 1 : 0);
        if (plan != nullptr) {
          NCCLCHECKGOTO(ncclLaunchKernelAfter_NoHggc(comm, plan), ret, end);
          comm->planner.unlaunchedPlansHead = next;
        }
      } else { // Final round.
        HGGCCHECKGOTO(hggcSetDevice(comm->hggcDev), ret, end);
        NCCLCHECKGOTO(ncclLaunchFinish(comm), ret, end);
        NCCLCHECKGOTO(ncclLaunchReset(comm), ret, end);
      }
    }
    if (!moreRounds) head = comm;
  }

  goto end;

end:
  ncclGroupError = ncclSuccess;
  HGGCCHECK(hggcSetDevice(savedDev)); // do other clean-ups first before calling hggcSetDevice, because this call can fail too
  return ret;
}

static inline void groupLocalResetJobState() {
  ncclGroupError = ncclSuccess;
  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) ncclGroupCommHead[type] = NULL;
  ncclGroupCommPreconnectHead = NULL;
  ncclGroupBlocking = -1;
  ncclIntruQueueConstruct(&ncclAsyncJobs);
  return;
}

// Failed and simulated groups leave tasks that were never handed to a plan.
static void releaseQueuedTasks(ncclComm_t comm) {
  auto& planner = comm->planner;
  auto release = [](auto* queue, ncclMemoryPool* pool) {
    while (auto* task = ncclIntruQueueTryDequeue(queue)) ncclMemoryPoolFree(pool, task);
  };
  while (auto* argsInfo = ncclIntruQueueTryDequeue(&comm->argsInfoQueue)) free(argsInfo);
  release(&planner.collTaskQueue, &comm->memPool_ncclTaskColl);
  release(&planner.collCeTaskQueue, &comm->memPool_ncclTaskColl);
  release(&planner.collSymTaskQueue, &comm->memPool_ncclTaskColl);
  comm->preconnectNext = reinterpret_cast<ncclComm_t>(0x1);
  for (int r = 0; r < comm->nRanks; ++r) {
    release(&planner.peers[r].sendQueue, &comm->memPool_ncclTaskP2p);
    release(&planner.peers[r].recvQueue, &comm->memPool_ncclTaskP2p);
    comm->connectSend[r] = comm->connectRecv[r] = 0;
  }
}

static void groupCleanup(ncclComm_t* groupCommHeadPtr, struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncJobsPtr, ncclResult_t error) {
  ncclComm_t comm;
  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
    comm = groupCommHeadPtr[type];
    groupCommHeadPtr[type] = nullptr;
    while (comm != nullptr) {
      ncclComm_t next = comm->groupNext[type];
      (void) ncclGroupCommLeave(comm, type); // overwrites comm->groupNext
      // We don't know if preconnect succeeded or happened at all, so clear
      // the flags that let `taskAppend()` skip over checking if preconnect
      // is needed.
      if (type == ncclGroupTaskTypeCollective) {
        releaseQueuedTasks(comm);
        // Reclaim abandoned kernel plan memory. Note ncclWork structs were already
        // reclaimed by a `ncclMemoryStackPop(&comm->memScoped)` during `ncclGroupCommLeave()`.
        // Submitted plans already have a reclaimer. An unlaunched plan may
        // also belong to a graph or to a previously submitted host callback.
        while (comm->planner.unlaunchedPlansHead != nullptr) {
          struct ncclKernelPlan* plan = comm->planner.unlaunchedPlansHead;
          comm->planner.unlaunchedPlansHead = plan->next;
          if (!plan->persistent && !plan->isHostCbEnq) {
            while (!ncclIntruQueueEmpty(&plan->proxyOpQueue)) {
              struct ncclProxyOp* pxop = ncclIntruQueueDequeue(&plan->proxyOpQueue);
              ncclMemoryPoolFree(&comm->memPool_ncclProxyOp, pxop);
            }
            while (!ncclIntruQueueEmpty(&plan->rmaTaskQueueCe)) {
              ncclMemoryPoolFree(&comm->memPool_ncclTaskRma, ncclIntruQueueDequeue(&plan->rmaTaskQueueCe));
            }
            if (plan->isSymColl && plan->workStorageType == ncclDevWorkStorageTypeArgs
                && plan->kernelSymkArgs != nullptr) {
              ncclMemoryPoolFree<pcclSymkDevWorkArgs4K>(&comm->memPool_kernelSymkArgs,
                  reinterpret_cast<pcclSymkDevWorkArgs4K*>(plan->kernelSymkArgs));
              plan->kernelSymkArgs = nullptr;
            }
            ncclMemoryPoolFree(&comm->memPool_ncclKernelPlan, plan);
          }
        }

        { // Reset comm->planner to empty.
          ncclKernelPlanner::Peer* tmp = comm->planner.peers;
          ncclIntruQueue<struct ncclTaskRma, &ncclTaskRma::next>* tmpRmaQueues = comm->planner.rmaTaskQueues;
          memset(&comm->planner, 0, sizeof(comm->planner));
          comm->planner.peers = tmp;
          if (comm->planner.peers != NULL) memset(comm->planner.peers, 0, comm->nRanks * sizeof(comm->planner.peers[0]));
          comm->planner.rmaTaskQueues = tmpRmaQueues;
          if (tmpRmaQueues != NULL) {
            for (int c = 0; c < comm->config.numRmaCtx; c++) {
              while (!ncclIntruQueueEmpty(&tmpRmaQueues[c])) {
                ncclMemoryPoolFree(&comm->memPool_ncclTaskRma, ncclIntruQueueDequeue(&tmpRmaQueues[c]));
              }
              ncclIntruQueueConstruct(&tmpRmaQueues[c]);
            }
          }
        }
      }

      if (type == ncclGroupTaskTypeSymRegister) {
        // The failed group owns the remaining tasks. Replaying them could
        // write stale user outputs or run CE initialization on only some ranks.
        while (!ncclIntruQueueEmpty(&comm->devrState.regTaskQueue)) {
          auto* task = ncclIntruQueueDequeue(&comm->devrState.regTaskQueue);
          ncclFree(task);
        }
        while (!ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue)) {
          auto* task = ncclIntruQueueDequeue(&comm->devrState.commCreateTaskQueue);
          freeDevCommRequirements(task->reqs);
          ncclFree(task);
        }
        while (!ncclIntruQueueEmpty(&comm->rmaCeInitTaskQueue)) {
          auto* task = ncclIntruQueueDequeue(&comm->rmaCeInitTaskQueue);
          ncclFree(task);
        }
        while (!ncclIntruQueueEmpty(&comm->suspendTaskQueue)) {
          struct ncclMemManagerTask* task = ncclIntruQueueDequeue(&comm->suspendTaskQueue);
          ncclFree(task);
        }
        while (!ncclIntruQueueEmpty(&comm->resumeTaskQueue)) {
          struct ncclMemManagerTask* task = ncclIntruQueueDequeue(&comm->resumeTaskQueue);
          ncclFree(task);
        }
      }
      if (!comm->config.blocking)
        (void) ncclCommSetAsyncError(comm, error);
      comm = next;
    }
  }

  /* reset everything */
  while (!ncclIntruQueueEmpty(asyncJobsPtr)) {
    struct ncclAsyncJob* job = ncclIntruQueueDequeue(asyncJobsPtr);

    if (!job->destroyFlag) {
      __atomic_store_n(job->abortFlag, 1, __ATOMIC_RELEASE);
      __atomic_store_n(job->abortFlagDev, 1, __ATOMIC_RELEASE);
      if (job->childAbortFlag) {
        __atomic_store_n(job->childAbortFlag, 1, __ATOMIC_RELEASE);
        __atomic_store_n(job->childAbortFlagDev, 1, __ATOMIC_RELEASE);
      }
      if (job->comm && !job->comm->config.blocking)
        (void) ncclCommSetAsyncError(job->comm, error);
    }
    if (job->undo) job->undo(job);
    if (job->destructor) job->destructor((void*)job);
  }

  return;
}

static void ncclPreconnectDeinit(void* args) {
  struct ncclPreconnectJob* job = (struct ncclPreconnectJob*)args;
  ncclFree(job);
}

static ncclResult_t asyncJobLaunch(struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> *asyncJobsMain, volatile bool *groupAbortFlag) {
  ncclResult_t ret = ncclSuccess;
  bool jobsDone = false;
  bool errorJobAbortFlag = false;

  if (!ncclIntruQueueEmpty(asyncJobsMain)) {
    struct ncclAsyncJob* job = ncclIntruQueueHead(asyncJobsMain);
    if (job->next == nullptr) {
      job->isThreadMain = true;
      ncclAsyncJobMain(job);
      job->state = ncclGroupJobJoined;
      return job->result;
    }
    do {
      SYSCHECKGOTO(pthread_create(&job->thread, nullptr, ncclAsyncJobMain, job), "pcclAsyncJobMain", ret, fail);
      job = job->next;
    } while (job != nullptr);

    do {
      jobsDone = true;
      job = ncclIntruQueueHead(asyncJobsMain);
      do {
        ncclGroupJobState_t state = __atomic_load_n(&job->state, __ATOMIC_ACQUIRE);
        if (state == ncclGroupJobRunning) {
          jobsDone = false;
        } else if (state == ncclGroupJobDone) {
          if (pthread_join(job->thread, nullptr) != 0) {
            ERROR("Error waiting for pthread_join : %s", strerror(errno));
            ret = ncclSystemError;
          }
          job->state = ncclGroupJobJoined;
          if (job->result != ncclSuccess) {
            ret = job->result;
            errorJobAbortFlag = true;
          }
        } else {
          /* safety check */
          if (state != ncclGroupJobJoined) {
            ERROR("Async job state is %d, expected %d", state, ncclGroupJobJoined);
            if (ret == ncclSuccess) ret = ncclInternalError;
            errorJobAbortFlag = true;
          }
        }

        if (!job->destroyFlag && (__atomic_load_n(groupAbortFlag, __ATOMIC_ACQUIRE) || errorJobAbortFlag == true)) {
          __atomic_store_n(job->abortFlag, 1, __ATOMIC_RELEASE);
          __atomic_store_n(job->abortFlagDev, 1, __ATOMIC_RELEASE);
          if (job->childAbortFlag) {
            __atomic_store_n(job->childAbortFlag, 1, __ATOMIC_RELEASE);
            __atomic_store_n(job->childAbortFlagDev, 1, __ATOMIC_RELEASE);
          }
          ret = ncclInternalError;
        }

        job = job->next;
      } while (job != nullptr);
    } while (jobsDone == false);

    if (ret != ncclSuccess) goto fail;
  }

exit:
  return ret;
fail:
  goto exit;
}

static ncclResult_t ncclPrepareTasksAndCollPreconnect(ncclComm_t comm, ncclSimInfo_t* simInfo, struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncCollJobs) {
  bool needConnect = false;
  bool algoNeedConnect[NCCL_NUM_ALGORITHMS];
  memset(algoNeedConnect, 0, sizeof(bool) * NCCL_NUM_ALGORITHMS);

  HGGCCHECK(hggcSetDevice(comm->hggcDev));
  NCCLCHECK(ncclPrepareTasks(comm, algoNeedConnect, &needConnect, simInfo));

  if (comm->cuMemSupport && needConnect) {
    ncclResult_t ret;
    struct ncclPreconnectJob* job;
    NCCLCHECK(ncclCalloc(&job, 1));
    job->base.func = ncclCollPreconnectFunc;
    job->base.undo = nullptr;
    job->base.destructor = ncclPreconnectDeinit;
    job->base.state = ncclGroupJobRunning;
    job->base.abortFlag = comm->abortFlag;
    job->base.abortFlagDev = comm->abortFlagDev;
    job->comm = comm;
    if ((ret = ncclCalloc(&job->algoNeedConnect, NCCL_NUM_ALGORITHMS))) {
      ncclFree(job);
      NCCLCHECK(ret);
    }
    memcpy(job->algoNeedConnect, algoNeedConnect, sizeof(bool) * NCCL_NUM_ALGORITHMS);
    ncclIntruQueueEnqueue(asyncCollJobs, &job->base);

    // coverity[leaked_storage]
  }

  return ncclSuccess;
}


// A host callback may have published an error before the group completes.
static void completeGroup(ncclComm_t comm) {
  ncclResult_t expected = ncclInProgress;
  __atomic_compare_exchange_n(&comm->asyncResult, &expected, ncclSuccess,
                              false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
}

static ncclResult_t groupLaunch(struct ncclAsyncJob *job_, ncclSimInfo_t* simInfo = NULL) {
  int savedDev = -1;
  ncclResult_t ret = ncclSuccess;
  struct ncclGroupJob *gjob = (struct ncclGroupJob*) job_;
  ncclComm_t *groupCommHeadMain = gjob->groupCommHead;
  ncclComm_t groupCommPreconnectHeadMain = gjob->groupCommPreconnectHead;
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> *asyncJobsMain = &gjob->asyncJobs;
  bool *groupAbortFlag = &gjob->abortFlag;

  HGGCCHECKGOTO(hggcGetDevice(&savedDev), ret, fail);

  if (!simInfo && groupCommPreconnectHeadMain != nullptr) {
    ncclComm_t comm = groupCommPreconnectHeadMain;
    do {
      if (!ncclIntruQueueEmpty(&comm->argsInfoQueue)) {
        comm = comm->preconnectNext;
        continue;
      }
      struct ncclPreconnectJob* job;
      NCCLCHECKGOTO(ncclCalloc(&job, 1), ret, fail);
      job->base.func = ncclP2pPreconnectFunc;
      job->base.undo = nullptr;
      job->base.destructor = ncclPreconnectDeinit;
      job->base.state = ncclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->comm = comm;
      ncclIntruQueueEnqueue(asyncJobsMain, &job->base);

      ncclComm_t next = comm->preconnectNext;
      comm->preconnectNext = reinterpret_cast<ncclComm_t>(0x1);
      comm = next;
      // job ownership is transferred to asyncJobsMain; it is drained and freed via its destructor.
      // coverity[leaked_storage]
    } while (comm != nullptr);
  }

  NCCLCHECKGOTO(asyncJobLaunch(asyncJobsMain, groupAbortFlag), ret, fail);

  // only loop through sym alloc and register tasks
  for (int type = ncclGroupTaskTypeSymRegister; type <= ncclGroupTaskTypeSymRegister; ++type) {
    if (groupCommHeadMain[type]) {
      ncclComm_t cliqueHead = groupCommHeadMain[type];
      ncclComm_t comm = NULL;
      struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncSymJobs;
      ncclIntruQueueConstruct(&asyncSymJobs);
      do {
        comm = cliqueHead;
        do {
          struct ncclGroupSymmetricJob* job;
          NCCLCHECKGOTO(ncclCalloc(&job, 1), ret, fail);
          job->base.func = ncclCommGroupRegisterSymmetric;
          job->base.undo = nullptr;
          job->base.destructor = free;
          job->base.state = ncclGroupJobRunning;
          job->base.abortFlag = comm->abortFlag;
          job->base.abortFlagDev = comm->abortFlagDev;
          job->comm = comm;
          ncclIntruQueueEnqueue(&asyncSymJobs, (struct ncclAsyncJob*)job);
          comm = comm->groupNext[type];
        } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
        NCCLCHECKGOTO(asyncJobLaunch(&asyncSymJobs, groupAbortFlag), ret, fail);
        while (!ncclIntruQueueEmpty(&asyncSymJobs)) {
          struct ncclAsyncJob* job = ncclIntruQueueDequeue(&asyncSymJobs);
          if (job->destructor) job->destructor((void*)job);
        }
        cliqueHead = comm;
      } while (cliqueHead != nullptr);
    }
  }

  // we do getAlgoInfo in prepare task for two purposes:
  // 1. we can do runtime tree/ring connection by algo choosing instead of init connect all ring/tree.
  // 2. for next local ipc register.
  // in nccl register for ring/tree peer.
  // in pccl register for all local peer
  if (groupCommHeadMain[ncclGroupTaskTypeCollective] != nullptr) {
    ncclComm_t cliqueHead = groupCommHeadMain[ncclGroupTaskTypeCollective];
    ncclComm_t comm = NULL;
    struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> deferredP2p;
    struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncDebugJobs;
    ncclIntruQueueConstruct(&deferredP2p);
    ncclIntruQueueConstruct(&asyncDebugJobs);

    // P2P and collective setup share connection masks. Finish the checks and
    // P2P setup before algorithm selection can consume those masks.
    do {
      comm = cliqueHead;
      do {
        if (!simInfo && !ncclIntruQueueEmpty(&comm->argsInfoQueue)) {
          auto* job = ncclMemoryStackAlloc<ncclGroupDebugJob>(&comm->memScoped);
          job->base.func = ncclCommGroupArgsGlobalCheck;
          job->base.state = ncclGroupJobRunning;
          job->base.abortFlag = comm->abortFlag;
          job->base.abortFlagDev = comm->abortFlagDev;
          job->comm = comm;
          ncclIntruQueueEnqueue(&asyncDebugJobs, &job->base);
          if (comm->preconnectNext != reinterpret_cast<ncclComm_t>(0x1)) {
            // Allocate before starting workers. The check uses the bootstrap ring
            // while native P2P exchanges handles over separate peer sockets.
            auto* p2p = ncclMemoryStackAllocInlineArray<ncclPreconnectJob, uint64_t>(&comm->memScoped, 2 * comm->nRanks);
            p2p->base.func = preconnectNativeP2p;
            p2p->base.state = ncclGroupJobRunning;
            p2p->base.abortFlag = comm->abortFlag;
            p2p->base.abortFlagDev = comm->abortFlagDev;
            p2p->comm = comm;
            ncclIntruQueueEnqueue(&asyncDebugJobs, &p2p->base);
            comm->preconnectNext = reinterpret_cast<ncclComm_t>(0x1);
          }
        }
        comm = comm->groupNext[ncclGroupTaskTypeCollective];
      } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
      NCCLCHECKGOTO(asyncJobLaunch(&asyncDebugJobs, groupAbortFlag), ret, fail);
      while (auto* job = ncclIntruQueueTryDequeue(&asyncDebugJobs)) {
        if (job->func == ncclCommGroupArgsGlobalCheck) {
          NCCLCHECKGOTO(((ncclGroupDebugJob*)job)->checkResult, ret, fail);
        } else {
          auto* p2p = (ncclPreconnectJob*)job;
          for (int r = 0; r < p2p->comm->nRanks; ++r) {
            if (p2p->comm->connectSend[r] || p2p->comm->connectRecv[r]) {
              job->func = ncclP2pPreconnectFunc;
              job->state = ncclGroupJobRunning;
              ncclIntruQueueEnqueue(&deferredP2p, job);
              break;
            }
          }
        }
      }
      cliqueHead = comm;
    } while (cliqueHead != nullptr);
    struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncCollJobs;
    ncclIntruQueueConstruct(&asyncCollJobs);
    cliqueHead = groupCommHeadMain[ncclGroupTaskTypeCollective];
    do {
      // We need to preconnect connections for collectives clique by clique to avoid
      // race condition for split shared comms which can connect the same connections
      // at the same time.
      while (auto* job = ncclIntruQueueHead(&deferredP2p)) {
        if (((ncclPreconnectJob*)job)->comm->intraComm0 != cliqueHead->intraComm0) break;
        ncclIntruQueueEnqueue(&asyncCollJobs, ncclIntruQueueDequeue(&deferredP2p));
      }
      if (!ncclIntruQueueEmpty(&asyncCollJobs)) {
        NCCLCHECKGOTO(asyncJobLaunch(&asyncCollJobs, groupAbortFlag), ret, fail);
        ncclIntruQueueConstruct(&asyncCollJobs);
      }
      comm = cliqueHead;
      do {
        NCCLCHECKGOTO(ncclPrepareTasksAndCollPreconnect(comm, simInfo, &asyncCollJobs), ret, fail);
        comm = comm->groupNext[ncclGroupTaskTypeCollective];
      } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
      // connect
      NCCLCHECKGOTO(asyncJobLaunch(&asyncCollJobs, groupAbortFlag), ret, fail);
      while (!ncclIntruQueueEmpty(&asyncCollJobs)) {
        struct ncclAsyncJob* job = ncclIntruQueueDequeue(&asyncCollJobs);
        if (job->destructor) job->destructor((void*)job);
      }
      cliqueHead = comm;
    } while (cliqueHead != nullptr);

    // done with all buffer allocation, start registration and enqueue
    comm = groupCommHeadMain[ncclGroupTaskTypeCollective];
    do {
      HGGCCHECKGOTO(hggcSetDevice(comm->hggcDev), ret, fail);
      if (simInfo) releaseQueuedTasks(comm);
      else NCCLCHECKGOTO(ncclTasksRegAndEnqueue(comm), ret, fail);
      comm = comm->groupNext[ncclGroupTaskTypeCollective];
    } while (comm);
  }

  if ((!simInfo) && groupCommHeadMain[ncclGroupTaskTypeCollective] != nullptr) {
    NCCLCHECKGOTO(doLaunches(groupCommHeadMain[ncclGroupTaskTypeCollective]), ret, fail);
  }

  while (!ncclIntruQueueEmpty(asyncJobsMain)) {
    struct ncclAsyncJob* job = ncclIntruQueueDequeue(asyncJobsMain);
    /* destroy jobs may have freed their comm; do not touch it. */
    if (!job->destroyFlag && job->comm && !job->comm->config.blocking)
      completeGroup(job->comm);
    if (job->destructor) job->destructor((void*)job);
  }

  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
    while (groupCommHeadMain[type] != nullptr) {
      ncclComm_t comm = groupCommHeadMain[type];
      ncclComm_t next = comm->groupNext[type];
      // Poll for callbacks sent to us from other threads. Typically these free
      // resources from to our memory pools and UB
      NCCLCHECKGOTO(ncclCommPollCallbacks(comm, /*waitSome=*/false), ret, fail);
      (void) ncclGroupCommLeave(comm, type);
      if (!comm->config.blocking) {
        completeGroup(comm);
      }
      groupCommHeadMain[type] = next;
    }
  }

  HGGCCHECK(hggcSetDevice(savedDev));

exit:
  return ret;
fail:
  if (savedDev >= 0) (void)hggcSetDevice(savedDev);
  groupCleanup(gjob->groupCommHead, &gjob->asyncJobs, ret);
  goto exit;
}

static ncclResult_t groupLaunchNonBlocking(struct ncclAsyncJob *job_) {
  return groupLaunch(job_ /* estimatedTime = NULL */);
}

ncclResult_t ncclGroupEndInternal(ncclSimInfo_t* simInfo) {
  ncclResult_t ret = ncclSuccess;
  ncclSimInfo_t internalSimInfo = PCCL_SIM_INFO_INITIALIZER;
  ncclSimInfo_t* internalSimInfoPtr = NULL;
  size_t realSize = 0;
  ncclGroupJob* groupJob = NULL;
  bool hasCommHead = false;
  internalSimInfo.magic = 0;

  if (ncclGroupDepth == 0) {
    ERROR("pcclGroupEnd: not in a group call.");
    ret = ncclInvalidUsage;
    goto exit;
  }

  if (ncclProfilerApiState.profilerGroupDepth > 0) {
    ncclProfilerApiState.profilerGroupDepth--;
  }
  if (ncclProfilerApiState.profilerGroupDepth == 0) {
    NCCLCHECK(ncclProfilerRecordGroupApiEventState(ncclProfilerGroupEndApiStart));
  }

  if ((--ncclGroupDepth) > 0) goto exit;

  if ((ret = ncclGroupError) != ncclSuccess) goto fail;

  if (simInfo) {
    memcpy((void*)&realSize, (void*)&simInfo->size, sizeof(size_t));
    realSize = realSize > sizeof(ncclSimInfo_t) ? sizeof(ncclSimInfo_t) : realSize;
    memcpy((void*)&internalSimInfo, (void*)simInfo, realSize);
    if (internalSimInfo.magic != 0x74685283) {
      WARN("pcclSimInfo_t argument not initialized via PCCL_SIM_INFO_INITIALIZER");
      ret = ncclInvalidArgument;
      goto fail;
    }
    internalSimInfoPtr = &internalSimInfo;
  }

  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
    if (ncclGroupCommHead[type]) {
      hasCommHead = true;
      break;
    }
  }

  NCCLCHECKGOTO(ncclCalloc(&groupJob, 1), ret, fail);
  ncclIntruQueueConstruct(&groupJob->asyncJobs);
  groupJob->groupRefCount = 0;
  groupJob->nonBlockingInit = false;
  memcpy(groupJob->groupCommHead, ncclGroupCommHead, sizeof(ncclGroupCommHead));
  groupJob->groupCommPreconnectHead = ncclGroupCommPreconnectHead;
  groupJob->groupError = ncclSuccess;
  groupJob->abortFlag = false;
  groupJob->joined = false;
  ncclIntruQueueTransfer(&groupJob->asyncJobs, &ncclAsyncJobs);

  if (hasCommHead || !ncclIntruQueueEmpty(&groupJob->asyncJobs) || ncclGroupCommPreconnectHead != nullptr) {
    /* make sure ncclGroupBlocking has been set. */
    if (ncclGroupBlocking != 0 && ncclGroupBlocking != 1) {
      ERROR("Invalid group blocking state %d", ncclGroupBlocking);
      ret = ncclInternalError;
      goto fail;
    }
    if (ncclGroupBlocking == 0) {
      /* nonblocking group */
      if (!ncclIntruQueueEmpty(&groupJob->asyncJobs)) {
        ncclAsyncJob* job = ncclIntruQueueHead(&groupJob->asyncJobs);
        do {
          NCCLCHECKGOTO(ncclCommSetAsyncError(job->comm, ncclInProgress), ret, fail);
          if (job->comm->groupJob == NULL) {
            job->comm->groupJob = groupJob;
            groupJob->groupRefCount++;
          }
          job = job->next;
        } while (job);
      }

      for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
        if (ncclGroupCommHead[type]) {
          ncclComm_t comm = ncclGroupCommHead[type];
          do {
            NCCLCHECKGOTO(ncclCommSetAsyncError(comm, ncclInProgress), ret, fail);
            /* link group job to communicators. */
            if (comm->groupJob == NULL) {
              comm->groupJob = groupJob;
              groupJob->groupRefCount++;
            }
            comm = comm->groupNext[type];
          } while (comm);
        }
      }

      groupJob->base.func = groupLaunchNonBlocking;
      SYSCHECKGOTO(pthread_create(&groupJob->base.thread, NULL, ncclAsyncJobMain, (void*)&groupJob->base), "pcclAsyncJobMain", ret, fail);
      groupJob->nonBlockingInit = true;
      ret = ncclInProgress;
    } else {
      /* blocking group */
      NCCLCHECKGOTO(groupLaunch(&groupJob->base, internalSimInfoPtr), ret, fail);
      if (simInfo) memcpy((void*)simInfo, (void*)internalSimInfoPtr, realSize);
      ncclFree(groupJob);
    }
  } else {
    ncclFree(groupJob);
  }

  /* Reset the job state for the next group call. */
  groupLocalResetJobState();

exit:
  // coverity[resource_leak]
  // Profiler group API start is called inside taskAppend to get graph capture information for the event
  NCCLCHECK(ncclProfilerStopGroupApiEvent());
  return ret;
fail:
  if (groupJob) {
    groupCleanup(groupJob->groupCommHead, &groupJob->asyncJobs, ret);
    ncclFree(groupJob);
  } else {
    groupCleanup(ncclGroupCommHead, &ncclAsyncJobs, ret);
  }
  groupLocalResetJobState();
  goto exit;
}

ncclResult_t ncclGroupJobComplete(struct ncclGroupJob* groupJob) {
  ncclResult_t ret = ncclSuccess;
  if (groupJob && groupJob->nonBlockingInit) {
    if (ncclAtomicRefCountDecrement(&groupJob->groupRefCount) == 0) {
      if (!__atomic_exchange_n(&groupJob->joined, true, __ATOMIC_ACQ_REL)) {
        ret = ncclAsyncJobComplete(&groupJob->base);
        ncclFree(groupJob);
      }
    }
  }
  return ret;
}

ncclResult_t ncclGroupJobAbort(struct ncclGroupJob* groupJob) {
  if (groupJob && groupJob->nonBlockingInit) {
    if (!__atomic_exchange_n(&groupJob->joined, true, __ATOMIC_ACQ_REL)) {
      __atomic_store_n(&groupJob->abortFlag, true, __ATOMIC_RELAXED);
      ncclAsyncJobComplete(&groupJob->base);
    }
    if (ncclAtomicRefCountDecrement(&groupJob->groupRefCount) == 0) {
      ncclFree(groupJob);
    }
  }
  return ncclSuccess;
}
