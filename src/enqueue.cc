/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "enqueue.h"
#include "dispatch_internal.h"
#include "argcheck.h"
#include "gdrwrap.h"
#include "channel.h"
#include "pccl_internal.h"
#include "transport.h"
#include "register_inline.h"
#include "hgtx.h"
#include "scheduler.h"
#include "dev_runtime.h"
#include "sym_kernels.h"
#include "ce_coll.h"
#include "comm_dumper.h"
#include "cudawrap.h"
#include "rma/rma.h"

// Only generate inline kernels for LL
#define NCCL_FUNC5(func, algo, devredop, dtype) \
  (void*)NCCL_KERN_NAME(func, algo, LL, devredop, dtype), \
  (void*)NCCL_KERN_NAME(func, algo, LL, devredop, dtype), \
  (void*)NCCL_KERN_NAME(func, algo, LL, devredop, dtype), \
  (void*)NCCL_KERN_NAME(func, algo, LL, devredop, dtype), \
  (void*)NCCL_KERN_NAME(func, algo, LL, devredop, dtype), \
  (void*)NCCL_KERN_NAME(func, algo, LL, devredop, dtype), \
  (void*)NCCL_KERN_NAME(func, algo, LL, devredop, dtype)

#define NCCL_FUNC4(func, devredop, type) \
  (void*)NCCL_FUNC5(func, TREE,    devredop, type), \
  (void*)NCCL_FUNC5(func, RING,    devredop, type), \
  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, /* Reserved CollNet slot */ \
  (void*)NCCL_FUNC5(func, FC,      devredop, type), \
  (void*)NCCL_FUNC5(func, PAT,     devredop, type)

// Must be consistent with ncclDataType_t
#define NCCL_FUNCS3A(func, devredop) \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, uint8_t), \
  (void*)NCCL_FUNC4(func, devredop, int32_t), \
  (void*)NCCL_FUNC4(func, devredop, uint32_t), \
  (void*)NCCL_FUNC4(func, devredop, int64_t), \
  (void*)NCCL_FUNC4(func, devredop, uint64_t), \
  (void*)NCCL_FUNC4(func, devredop, half), \
  (void*)NCCL_FUNC4(func, devredop, float), \
  (void*)NCCL_FUNC4(func, devredop, double), \
  (void*)NCCL_FUNC4(func, devredop, __ppu_bfloat16), \
  (void*)NCCL_FUNC4(func, devredop, __hg_fp8_e4m3), \
  (void*)NCCL_FUNC4(func, devredop, __hg_fp8_e5m2)
#define NCCL_FUNCS3B(func, devredop) \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, int8_t), \
  (void*)NCCL_FUNC4(func, devredop, int8_t)

// Must be consistent with ncclRedOp_t -- but we only generate kernel for sums.
#define NCCL_FUNCS2A(func) \
  NCCL_FUNCS3A(func, Sum), /*Sum*/  \
  NCCL_FUNCS3A(func, Sum), /*Prod*/ \
  NCCL_FUNCS3A(func, Sum), /*Max*/  \
  NCCL_FUNCS3A(func, Sum), /*Min*/  \
  NCCL_FUNCS3A(func, Sum), /*PreMulSum*/ \
  NCCL_FUNCS3A(func, Sum)  /*SumPostDiv*/
#define NCCL_FUNCS2B(func) \
  NCCL_FUNCS3B(func, Sum), \
  NCCL_FUNCS3B(func, Sum), \
  NCCL_FUNCS3B(func, Sum), \
  NCCL_FUNCS3B(func, Sum), \
  NCCL_FUNCS3B(func, Sum), \
  NCCL_FUNCS3B(func, Sum)

// Must be consistent with the ncclFuncSet enum
static void* const ncclKerns[NUM_P2P_FUNC+NCCL_NUM_FUNCTIONS*ncclNumDevRedOps*ncclNumTypes*NCCL_NUM_ALGORITHMS*NCCL_NUM_PROTOCOLS] = {
  (void*)NCCL_KERN_NAME(SendRecv, RING, SIMPLE, Sum, int8_t),
  (void*)NCCL_KERN_NAME(SendRecv, RING, SIMPLE_BULK, Sum, int8_t),
  (void*)NCCL_KERN_NAME(SendRecv, RING, SIGNAL, Sum, int8_t),
  (void*)NCCL_KERN_NAME(SendRecv, RING, SIGNAL_BULK, Sum, int8_t),
  (void*)NCCL_KERN_NAME(SendRecv, RING, SIMPLE_BULK_AR, Sum, int8_t),
  NCCL_FUNCS2B(Broadcast),
  NCCL_FUNCS2A(Reduce),
  NCCL_FUNCS2B(AllGather),
  NCCL_FUNCS2A(ReduceScatter),
  NCCL_FUNCS2A(AllReduce)
};

enum { P2P_Segment=1, Coll_Segment=2 };

static ncclResult_t ncclScanKernelMaxStackSize(void* const* kernels, int count, void* lru[2], size_t* maxStackSize) {
  ncclResult_t result = ncclSuccess;
  for (int i = 0; i < count; i++) {
    void* fn = kernels[i];
    if (fn == nullptr || fn == lru[0] || fn == lru[1]) continue;
    lru[1] = lru[0];
    lru[0] = fn;
    if (maxStackSize) {
      hggcFuncAttributes attr = {0};
      HGGCCHECKGOTO(hggcFuncGetAttributes(&attr, fn), result, ignore);
      if (attr.localSizeBytes > *maxStackSize) *maxStackSize = attr.localSizeBytes;
    ignore:;
    }
  }
  return result;
}

// Returns maximum kernel stack size of all HGGC kernels
ncclResult_t ncclInitKernelsForDevice(size_t* maxStackSize) {
  constexpr int KernelCount = sizeof(ncclKerns)/sizeof(ncclKerns[0]);
  if (maxStackSize) *maxStackSize = 0;
  // Keep track if we already visited a function pointer.
  void* lru[2] = {nullptr, nullptr};
  NCCLCHECK(ncclScanKernelMaxStackSize(ncclKerns, KernelCount, lru, maxStackSize));
  auto* symKernels = supportsVariableKernelArgs() ? ncclSymkKernelList : ncclSymkFixedKernelList;
  NCCLCHECK(ncclScanKernelMaxStackSize(symKernels, ncclSymkKernelCount, lru, maxStackSize));
  return ncclSuccess;
}

static inline void pcclTaskCollToExtTaskColl(const struct ncclTaskColl* src, struct pcclExtTaskColl* dst) {
  dst->func = src->func;
  dst->op = src->opDev.op;
  dst->datatype = src->datatype;
  dst->count = src->count;
  dst->sendbuff = src->sendbuff;
  dst->recvbuff = src->recvbuff;
  dst->regUsed = src->regUsed;
  dst->sendbuffOffset = src->sendbuffOffset;
  dst->recvbuffOffset = src->recvbuffOffset;
  dst->sendbuffRmtAddrs = src->sendbuffRmtAddrs;
  dst->recvbuffRmtAddrs = src->recvbuffRmtAddrs;
}

/*****************************************************************************/
/*       Launch system : synchronization and HGGC kernel launch              */
/*****************************************************************************/

static ncclResult_t ncclSetDispatchStrategy(const void* ncclKernFunc, ncclComm_t comm, struct dispatchStrategyExAD &launchConfig, int funcIndex, int nChannels, bool isSymmetric) {
  int savedDev;
  HGGCCHECK(hggcGetDevice(&savedDev));
  HGGCCHECK(hggcSetDevice(comm->hggcDev));
  char funcStr[128] = {0};
  if (isSymmetric) {
    const char* symFuncName = ncclSymkKernelIdToString(funcIndex);
    sprintf(funcStr, "%s", symFuncName);
  } else {
    getKerFuncStr(funcIndex, funcStr);
  }
  dispatchInfo dInfo = {comm->collType, comm->nNodes, nChannels, comm->nBytes};
  if (const DispatchOps* ops = utilFindDispatchOps(comm->compCap)) {
    NCCLCHECK(ops->applyLegacy(ncclKernFunc, comm->defaultStrategy, funcStr, dInfo, &launchConfig));
  }
  HGGCCHECK(hggcSetDevice(savedDev));
  return ncclSuccess;
}

ncclResult_t dumpP2pWork(char* lineBuff, struct ncclDevWorkP2p* work, uint16_t index, int nRanks, int rank) {
  const char* indentStr = " ";
  int offset = strlen(lineBuff);
  offset += sprintf(lineBuff + offset, "%s%d: ", indentStr, index);
  offset += sprintf(lineBuff + offset, "sendRegUsed:%d, recvRegUsed:%d sendbuff %p recvbuff %p ",
    work->sendRegUsed, work->recvRegUsed, work->sendbuff, work->recvbuff);
  offset += sprintf(lineBuff + offset, "p2p, ");
  offset += sprintf(lineBuff + offset, "sendRank:%d, recvRank:%d, sendCount:%ld, recvCount:%ld, sendChunkSize:%d, recvChunkSize:%d, ",
    work->sendRank, work->recvRank, work->sendCount, work->recvCount, work->sendChunkSize, work->recvChunkSize);
  offset += sprintf(lineBuff + offset, "\n");
  return ncclSuccess;
}

ncclResult_t dumpCollWork(char* lineBuff, struct ncclDevWorkColl* work, uint16_t index) {
  const char* indentStr = " ";
  int offset = strlen(lineBuff);
  offset += sprintf(lineBuff + offset, "%s%d: ", indentStr, index);
  offset += sprintf(lineBuff + offset, "work nWarps:%d ", work->nWarps);
  offset += sprintf(lineBuff + offset, "sendRegUsed:%d, recvRegUsed:%d sendbuff %p recvbuff %p ",
    work->sendRegUsed, work->recvRegUsed, work->sendbuff, work->recvbuff);
  offset += sprintf(lineBuff + offset, "coll, countLo:%zu, countMid:%zu, countHi:%zu, chunkGrainsLo/Mid/Hi:%u/%u/%u, root:%u, channelLo:%u, channelHi:%u, ",
    work->cbd.countLo,
    work->cbd.countMid, work->cbd.countHi,
    unsigned(work->cbd.chunkGrainsLo),
    unsigned(work->cbd.chunkGrainsMid),
    unsigned(work->cbd.chunkGrainsHi), work->root, work->channelLo, work->channelHi);
  offset += sprintf(lineBuff + offset, "\n");
  return ncclSuccess;
}

ncclResult_t dumpCollRegWork(char* lineBuff, struct ncclDevWorkCollReg* work, uint16_t index) {
  return ncclSuccess;
}

ncclResult_t dumpWork(char* lineBuff, uint32_t workType, uint64_t offsetBitset, const struct DevWorkStorageRef& storage, int nRanks, int rank) {
  int workIdx = 0;;
  alignas(16) char localWork[sizeof(struct ncclDevWorkCollReg)];
  const size_t workSize = ncclDevWorkSize((enum ncclDevWorkType)workType);
  for (uint16_t i = 0; i < (NCCL_MAX_BIT_IDX_IN_OFFSET_BITSET + 1); i++) {
    if (offsetBitset & (1L << i)) {
      uint32_t workOffset = storage.offsetBase + i * workSize;
      char* workPtr = copyDevWorkFromStorage(localWork, storage, workOffset, workSize);
      if (workPtr == nullptr) continue;
      switch (workType) {
        case ncclDevWorkTypeP2p: {
          ncclDevWorkP2p* p2pWork = (ncclDevWorkP2p*)workPtr;
          NCCLCHECK(dumpP2pWork(lineBuff, p2pWork, workIdx, nRanks, rank));
          break;
        }
        case ncclDevWorkTypeColl: {
          ncclDevWorkColl* collWork = (ncclDevWorkColl*)workPtr;
          NCCLCHECK(dumpCollWork(lineBuff, collWork, workIdx));
          break;
        }
        case ncclDevWorkTypeCollReg:
        default: {
          ncclDevWorkCollReg* collRegWork = (ncclDevWorkCollReg*)workPtr;
          NCCLCHECK(dumpCollRegWork(lineBuff, collRegWork, workIdx));
          break;
        }
      }
      workIdx++;
    }
  }
  return ncclSuccess;
}

static ncclResult_t dumpChannelWorkBatch(ncclComm_t comm, struct ncclKernelPlan* plan, uint16_t channelId, uint16_t blkIdx, void* graphFifoBufHost) {
  uint16_t batchIx = blkIdx;
  constexpr int HeaderSize = 128;
  constexpr int PrintBuffSize = 32768;
  char lineHeader[HeaderSize];

  sprintf(lineHeader, "channel: %u, blkIdx %u, rank: %d, kernelIdx: %lu, channelMask %lx channelWorks %lu totalPreChannelWorks %lu",
   channelId, blkIdx, comm->rank, plan->kernelArgs->kernelIdx, plan->channelMask, plan->channelWorks[channelId], comm->channelWorks[channelId]);
  while (true) {
    char lineBuff[PrintBuffSize];
    int offset = 0;
    struct ncclDevWorkBatch batch = ((struct ncclDevWorkBatch*)(plan->kernelArgs+1))[batchIx];
    char func_str[128] = {0};
    getKerFuncStr(batch.funcId, func_str, NULL, NULL);
    offset += sprintf(lineBuff + offset, "%s batchIx %u workType:%u, funcId:%u(%s), nextJump:%u, nextExtends:%u ",
      lineHeader, batchIx, batch.workType, batch.funcId, func_str, batch.nextJump, batch.nextExtends);
    offset += sprintf(lineBuff + offset, "offsetBase:%x, offsetBitset:%lx ", batch.offsetBase, batch.offsetBitset);
    offset += sprintf(lineBuff + offset, "\n");

    // kernelArgs->workBuf is device addr if comm->workFifoBuf/comm->workFifoBufDev is allocated by ncclGdrCudaCalloc
    // kernelArgs->workBuf is equal to comm->workFifoBufDev if workStorageType is ncclDevWorkStorageTypeFifo.
    // The device masks offsets with workMask for Fifo storage, so the dumper must do the same
    // (offsetBase can exceed workFifoBytes once the circular Fifo wraps).
    char* workPtrBase = (char*)comm->workFifoBuf;
    if (plan->kernelArgs->workStorageType == ncclDevWorkStorageTypeArgs) {
      workPtrBase = (char*)plan->kernelArgs;
    } else if (plan->kernelArgs->workStorageType == ncclDevWorkStorageTypePersistent) {
      workPtrBase = (char*)graphFifoBufHost;
    }

    struct DevWorkStorageRef storage = { workPtrBase, batch.offsetBase, plan->kernelArgs->workMask, plan->kernelArgs->workStorageType };
    NCCLCHECK(dumpWork(lineBuff, batch.workType, batch.offsetBitset, storage, comm->nRanks, comm->rank));

    if (batch.nextExtends) {
      batchIx += batch.nextJump;
    } else {
      if (batch.nextJump == 0) {
        INFO(NCCL_COLL|NCCL_P2P, "\n%s", lineBuff);
        break;
      }
      batchIx += batch.nextJump;
    }
    INFO(NCCL_COLL|NCCL_P2P, "\n%s", lineBuff);
  }
  return ncclSuccess;
}

static ncclResult_t dumpNcclPlan(ncclComm_t comm, struct ncclKernelPlan* plan, void* graphFifoBufHost) {
  uint16_t blkIdx = 0;

  static_assert(MAXCHANNELS <= 64, "MAXCHANNELS must be <= 64");
  for (uint16_t i = 0; i < MAXCHANNELS; i++) {
    if (plan->channelMask & (1L << i)) {
      // coverity[overrun-buffer-arg]
      NCCLCHECK(dumpChannelWorkBatch(comm, plan, i, blkIdx, graphFifoBufHost));
      blkIdx++;
    }
  }
  return ncclSuccess;
}

struct ncclKernelPlanBudget {
  ssize_t inArgsBytes; // Space available within kernel args struct
  ssize_t outArgsBytes; // Space available outside of args struct (fifo or persistent buf)
};

static bool testBudget(
    struct ncclKernelPlanBudget* budget, int nWorkBatches, ssize_t workBytes
  ) {
  ssize_t batchBytes = nWorkBatches*sizeof(struct ncclDevWorkBatch);
  bool ok = false;
  ok |= (batchBytes + workBytes <= budget->inArgsBytes);
  ok |= (batchBytes <= budget->inArgsBytes) && (workBytes <= budget->outArgsBytes);
  return ok;
}

ncclResult_t ncclTasksRegAndEnqueue(ncclComm_t comm) {
  struct ncclKernelPlanner* planner = &comm->planner;
  struct ncclTaskColl *task = ncclIntruQueueHead(&planner->collTaskQueue);
  while (task != nullptr) {
    void* regBufSend[NCCL_MAX_LOCAL_RANKS];
    void* regBufRecv[NCCL_MAX_LOCAL_RANKS];

    struct ncclWorkList* workNode = NULL;
    struct ncclDevWorkColl devWork = {};

    NCCLCHECK(ncclRegisterCollBuffers(comm, task, regBufSend, regBufRecv, &comm->planner.collCleanupQueue));
    if (task->regBufType & NCCL_IPC_REG_BUFFER) {
      // External kernels consume registration state through pcclExtTaskColl.
      task->regUsed = 1;
      if (!task->isExtKernel) {
        devWork.sendRegUsed = 1;
        devWork.recvRegUsed = 1;
      }
    }

    // Standard kernel metadata is shared by every channel and CBD region.
    // External kernels build their parameters directly from task below.
    if (!task->isExtKernel) {
      devWork.sendbuff = (void*)task->sendbuff;
      devWork.recvbuff = (void*)task->recvbuff;
      devWork.sendbuffOffset = task->sendbuffOffset;
      devWork.recvbuffOffset = task->recvbuffOffset;
      devWork.sendbuffRmtAddrs = task->sendbuffRmtAddrs;
      devWork.recvbuffRmtAddrs = task->recvbuffRmtAddrs;
      devWork.root = task->root;
      devWork.profilerEnabled = ncclProfilerPluginLoaded() && (task->eActivationMask & ncclProfileKernelCh);
      devWork.nWarps = task->nThreads / WARP_SIZE;
      devWork.redOpArgIsPtr = task->opDev.scalarArgIsPtr;
      devWork.redOpArg = task->opDev.scalarArg;
#ifdef NO_TSM
      devWork.comm = comm->devComm;
#endif
    }

    workNode = ncclMemoryStackAllocInlineArray<ncclWorkList, ncclDevWorkColl>(&comm->memScoped, 1);
    workNode->workType = ncclDevWorkTypeColl;
    workNode->size = sizeof(struct ncclDevWorkColl);
    memcpy((void*)(workNode+1), (void*)&devWork, workNode->size);

    ncclIntruQueueEnqueue(&planner->collWorkQueue, workNode);

    // inject register info into ext kernel.
    if (task->isExtKernel) {
      struct pcclExtTaskColl extTask;
      pcclTaskCollToExtTaskColl(task, &extTask);
      NCCLCHECK(comm->extKernel->kernelPluginBuildParams(&extTask, comm->extKernelPluginWorkspace.extKernelPluginParams));
    }
    task = task->next;
  }
  return ncclSuccess;
}

ncclResult_t saveDevKernelArgs(ncclComm_t comm, struct ncclKernelPlan* plan) {
  KernelInfoMonitor* kernelInfoMonitorPtr = comm->kernelInfoMonitorPtr + comm->kernelNum % pcclDevKernelArgsFifoDepth();
  // A fixed-size symmetric argument can be larger than the monitor record.
  memcpy(&kernelInfoMonitorPtr->kernelArgs, plan->kernelArgs,
         std::min(plan->kernelArgsSize, sizeof(kernelInfoMonitorPtr->kernelArgs)));
  comm->kernelNum++;
  for (int i = 0; i < MAXCHANNELS; i++) {
    if (plan->channelMask & (1L << i)) {
      comm->channelKernelIdx[i] = comm->kernelNum;
    }
  }
  return ncclSuccess;
}

PCCL_PARAM(DumpWorkElems, "DUMP_WORK_ELEMS", 0);
ncclResult_t ncclLaunchKernel(ncclComm_t comm, struct ncclKernelPlan* plan) {
  struct ncclKernelPlanner* planner = &comm->planner;
  int nChannels = countOneBits(plan->channelMask);
  dim3 grid = {(unsigned)nChannels, 1, 1};
  dim3 block = {(unsigned)plan->threadPerBlock, 1, 1};
  int smem = ncclShmemDynamicSize();
  hggcStream_t launchStream = planner->streams->stream;
  NCCLCHECK(ncclProfilerStartKernelLaunchEvent(plan, launchStream));
  // todo: save hgtxMessage per ncclKernelPlan, need to confirm patpro uses.
  // now only one ncclKernelPlan for pccl group ops, so we save hgtxMessage per group.
  struct pcclHgtxInfo hgtxKernelInfo = pcclHgtxInfo(comm->hgtxMessage);

  if (plan->usingExtKernel) {
    NCCLCHECK(comm->extKernel->kernelPluginExecute(comm->extKernelPluginWorkspace.extKernelPluginParams, launchStream));
    NCCLCHECK(ncclProfilerStopKernelLaunchEvent(plan));
    return ncclSuccess;
  }

  if (nChannels == 0) return ncclSuccess;

  // kernelArgs aliases kernelSymkArgs in the plan's union, so this also covers symmetric launches.
  void* extra[] = {HG_LAUNCH_PARAM_BUFFER_POINTER, plan->kernelArgs,
                   HG_LAUNCH_PARAM_BUFFER_SIZE, &plan->kernelArgsSize, HG_LAUNCH_PARAM_END};
  struct dispatchStrategyExAD launchConfig = {0};
  if (!plan->isSymColl) {
    NCCLCHECK(ncclSetDispatchStrategy(plan->kernelFn, comm, launchConfig, plan->funcIndex, nChannels, false));
  } else {
    NCCLCHECK(ncclSetDispatchStrategy(plan->kernelFn, comm, launchConfig, plan->symFuncIndex, nChannels, true));
  }

  LAUNCH_KERNEL(plan->kernelFn, grid, block, nullptr, extra, smem, launchStream, 1, launchConfig);

  NCCLCHECK(ncclProfilerStopKernelLaunchEvent(plan));

  if (comm->hostDevComm.comm.stateMonitorLevel) {
    NCCLCHECK(saveDevKernelArgs(comm, plan));
  }

  return ncclSuccess;
}

ncclResult_t ncclAddProxyOpIfNeeded(ncclComm_t comm, struct ncclProxyOp* op) {
  bool needed = true;
  NCCLCHECK(ncclProxySaveOp(comm, op, &needed));
  if (needed) {
    struct ncclProxyOp* q = ncclMemoryPoolAlloc<struct ncclProxyOp>(
            &comm->memPool_ncclProxyOp, &comm->memPermanent);
    *q = *op; // C++ struct assignment
    ncclIntruQueueEnqueue(&comm->planner.wipPlan.channels[op->channelId].proxyOpQueue, q);
  }
  return ncclSuccess;
}

// When enabled, p2p operations from different epochs (schedule sweeps) are never
// merged into the same work batch. This enforces uniform batching across ranks and
// avoids hangs, matching NCCL. On by default (as in NCCL); set PCCL_P2P_EPOCH_ENABLE=0
// to disable.
PCCL_PARAM(P2pEpochEnable, "P2P_EPOCH_ENABLE", 1);
PCCL_PARAM(P2pUniformBatch, "P2P_UNIFORM_BATCH", 0);

static void addWorkBatchToPlan(
    ncclComm_t comm, struct ncclKernelPlan* plan, int channelId,
    enum ncclDevWorkType workType, int devFuncId, uint32_t workOffset,
    int p2pRound = -1, int maxP2pWorkPerBatch = NCCL_MAX_DEV_WORK_P2P_PER_BATCH,
    int p2pEpoch = 0
  ) {
  ncclKernelPlanner::WipPlan::Channel* chan = &comm->planner.wipPlan.channels[channelId];
  size_t workSize = ncclDevWorkSize(workType);
  // Conditions causing us to create a new blank batch.
  bool newBatch = (chan->workBatchQueue.tail == nullptr);
  struct ncclDevWorkBatch* batch = nullptr;
  if (!newBatch) {
    batch = &chan->workBatchQueue.tail->batch;
    // All of the conditions that prevent us from appending to current batch.
    newBatch |= batch->workType != (uint8_t)workType;
    newBatch |= batch->funcId != devFuncId;
    // The following ensure the device can handle a batch this large. They have to
    // account for all extension batches being fused together which is why
    // wipBatch.workBytes and wipBatch.nP2ps aren't reset to 0 for a new extension
    // batch further down.
    newBatch |= NCCL_MAX_DEV_WORK_BATCH_BYTES < chan->wipBatch.workBytes + workSize;
    if (workType == ncclDevWorkTypeP2p) {
      // Never merge p2p ops from different epochs (schedule sweeps) into one batch.
      // Enforces uniform batching across ranks; gated by param, off by default.
      if (pcclParamP2pEpochEnable()) newBatch |= chan->wipBatch.p2pEpoch != p2pEpoch;
      // We only allow NCCL_MAX_DEV_WORK_P2P_PER_BATCH ops per batch.
      newBatch |= chan->wipBatch.nP2ps == NCCL_MAX_DEV_WORK_P2P_PER_BATCH;
      // Enforce the stricter cap between the existing batch and the incoming work so small rounds cannot merge into a capped batch.
      int batchMaxP2pWork = std::min(chan->wipBatch.maxP2pWorkPerBatch, maxP2pWorkPerBatch);
      newBatch |= chan->wipBatch.nP2ps >= batchMaxP2pWork && chan->wipBatch.p2pRounds[chan->wipBatch.nP2ps - 1] != 0;

      for (int i = 0; i < chan->wipBatch.nP2ps; i++) {
        // Do not allow the same round twice in the same batch.
        newBatch |= p2pRound == chan->wipBatch.p2pRounds[i];

        // Avoid creating new batch in MNNVL-enabled AlltoAll to prevent performance degradation.
        // In rack-level MNNVL systems, comm->nNodes==1 thus bypassing new batch logic below.
        if (pcclParamP2pUniformBatch() || comm->nNodes > 1) {
          // Make sure we only aggregate p2p operations within the same p2p round
          // epoch (one epoch is NCCL_MAX_DEV_WORK_P2P_PER_BATCH ops). This enforces
          // uniform batching across ranks in the communicator and prevents hangs.
          newBatch |= (p2pRound / NCCL_MAX_DEV_WORK_P2P_PER_BATCH) !=
                      (chan->wipBatch.p2pRounds[i] / NCCL_MAX_DEV_WORK_P2P_PER_BATCH);
        }
      }
    }
  }

  // Conditions causing us to create an extension batch (prev->nextExtends=1)
  uint32_t offset = newBatch ? 0 : (workOffset - batch->offsetBase);
  bool extendBatch = NCCL_MAX_BIT_IDX_IN_OFFSET_BITSET * workSize < offset;
  extendBatch |= 0 != offset % workSize;
  if (newBatch || extendBatch) {
    if (!newBatch) batch->nextExtends = extendBatch; // Extending the previous batch.
    struct ncclWorkBatchList* batchNode = ncclMemoryStackAlloc<ncclWorkBatchList>(&comm->memScoped);
    // Coverity thinks that ncclIntruQueueEnqueue will access chan->workBatchQueue->tail, which might
    // be NULL.  But that code is guarded by chan->workBatchQueue->head not being NULL, in which
    // case tail won't be NULL either.
    // coverity[var_deref_model:FALSE]
    ncclIntruQueueEnqueue(&chan->workBatchQueue, batchNode);
    batch = &batchNode->batch;
    batch->nextExtends = 0;
    batch->workType = (uint32_t)workType;
    batch->funcId = devFuncId;
    batch->offsetBase = workOffset;
    batch->offsetBitset = 0;
    offset = 0;
    if (newBatch) {
      // Since extension batches are fused together on the device, and these values
      // account for constraints on the fused batch, we only reset the values on
      // a new batch
      chan->wipBatch.workBytes = 0;
      chan->wipBatch.nP2ps = 0;
      chan->wipBatch.maxP2pWorkPerBatch = NCCL_MAX_DEV_WORK_P2P_PER_BATCH;
      // We don't count extension batches since this is used to derive a proxyOpCount,
      // and we want all ops which are fused together to have the same value.
      chan->nWorkBatchesP2p += (workType == ncclDevWorkTypeP2p ? 1 : 0);
    }
    plan->nWorkBatches += 1;
  }
  batch->offsetBitset |= 1ull<<(offset/workSize);
  chan->wipBatch.workBytes += workSize;
  if (workType == ncclDevWorkTypeP2p) {
    // We need to ensure that a single batch doesn't have multiple p2p's
    // of the same round since they would use the same connections.
    chan->wipBatch.p2pRounds[chan->wipBatch.nP2ps++] = p2pRound;
    chan->wipBatch.p2pEpoch = p2pEpoch;
    chan->wipBatch.maxP2pWorkPerBatch = std::min(chan->wipBatch.maxP2pWorkPerBatch, maxP2pWorkPerBatch);
  }
}

static ncclResult_t uploadProxyOps(ncclComm_t comm, struct ncclKernelPlan* plan) {
  uint64_t collOpCount = comm->sharedRes->collOpCount;
  uint64_t p2pOpBump[MAXCHANNELS] = {/*0...*/};
  // Advance comm's collOpCount by number of colls in this plan.
  int hasp2p = 0;
  comm->sharedRes->collOpCount += plan->collOpCount;
  comm->collOpCount += plan->collOpCount;

  struct ncclProxyOp* op = ncclIntruQueueHead(&plan->proxyOpQueue);
  while (op != nullptr) {
    op->profilerContext = comm->profilerContext;
    op->eActivationMask = op->coll <= ncclFuncAllReduce ? op->task.coll->eActivationMask : op->task.p2p->eActivationMask;
    op->taskEventHandle = op->coll <= ncclFuncAllReduce ? op->task.coll->eventHandle : op->task.p2p->eventHandle;
    ncclProfilerAddPidToProxyOp(op);
    uint64_t oldId = op->opCount;
    // Ignoring the bottom tag bit, opCount's are zero-based within plan so
    // translate them to the tip of the comm's history.
    if (oldId & 1) { // p2p
      // opCount is monotonic increasing within a plan's channel so just
      // remember last value to compute max.
      p2pOpBump[op->channelId] = (oldId>>1) + 1; // +1 to ensure next plan doesn't collide
      op->opCount = (comm->sharedRes->p2pOpCount[op->channelId]<<1) + oldId;
      hasp2p = 1;
    } else { // coll
      op->opCount = (collOpCount<<1) + oldId;
    }

    NCCLCHECK(ncclProxySaveOp(comm, op, nullptr));
    op->opCount = oldId; // Restore for next uploadProxyOps()
    op = op->enqNext;
  }

  if (hasp2p) {
    for (int c=0; c < MAXCHANNELS; c++) {
      // Advance channel's p2pOpCount by number of p2p's in this plan channel.
      comm->sharedRes->p2pOpCount[c] += p2pOpBump[c];
    }
  }
  return ncclSuccess;
}

static ncclResult_t hostStreamPlanTask(ncclComm_t comm, struct ncclKernelPlan* plan) {
  NCCLCHECK(ncclProfilerStartGroupEvent(plan));
  NCCLCHECK(ncclProfilerStartTaskEvents(plan));
  NCCLCHECK(uploadProxyOps(comm, plan));
  NCCLCHECK(ncclProxyStart(comm));

  NCCLCHECK(ncclProfilerStopTaskEvents(plan));
  NCCLCHECK(ncclProfilerStopGroupEvent(plan));
  if (!plan->persistent) {
    // Notify main thread of our reclaiming. This will reclaim eqInfo concurrently.
    ncclIntruQueueMpscEnqueue(&comm->callbackQueue, &plan->reclaimer);
  }
  return ncclSuccess;
}

static void HGGCRT_CB hostStreamPlanCallback(void *plan_) {
  PCCL_HGTX3_FUNC_RANGE;
  struct ncclKernelPlan* plan = (struct ncclKernelPlan*)plan_;
  ncclResult_t result = hostStreamPlanTask(plan->comm, plan);
  if (result != ncclSuccess) {
    ERROR("hostStreamPlanCallback() failed : %s", pcclGetErrorString(result));
    // Group cleanup skips submitted callbacks. The task queued nothing on failure.
    (void)ncclCommSetAsyncError(plan->comm, result);
    if (!plan->persistent) ncclIntruQueueMpscEnqueue(&plan->comm->callbackQueue, &plan->reclaimer);
  }
}

ncclResult_t ncclLaunchKernelAfter_NoHggc(ncclComm_t comm, struct ncclKernelPlan* plan) {
  if (!plan->isHostCbEnq) {
    // We are not using the host stream for proxy ops and reclamation submission.
    NCCLCHECK(hostStreamPlanTask(comm, plan));
  }
  return ncclSuccess;
}

namespace {
  struct KernelFinishCallback {
    struct ncclCommEventCallback base;
    uint32_t workFifoConsumed;
  };
  ncclResult_t KernelFinishCallback_fn(
      ncclComm_t comm, struct ncclCommEventCallback* cb
    ) {
    struct KernelFinishCallback* me = (struct KernelFinishCallback*)cb;
    comm->workFifoConsumed = me->workFifoConsumed;
    HGGCCHECK(hggcEventDestroy(me->base.event));
    free(me);
    return ncclSuccess;
  }
}

ncclResult_t ncclLaunchFinish(ncclComm_t comm) {
  ncclResult_t result = ncclSuccess;
  struct ncclKernelPlanner* planner = &(comm->planner);

  if (ncclIntruQueueEmpty(&planner->planQueue)) {
    return ncclSuccess;
  }

  // Reset queue to empty without destroying plans since those will be sent
  // back to us for reclaiming via callbackQueue.
  ncclIntruQueueConstruct(&planner->planQueue);

  hggcStream_t launchStream = planner->streams->stream; // First user stream gets launch

  if (comm->workFifoProduced - comm->workFifoProducedLastRecorded > comm->workFifoBytes/8) {
    hggcEvent_t finishedEvent = comm->sharedRes->scratchEvent;
    HGGCCHECK(hggcEventRecord(finishedEvent, launchStream));

    comm->workFifoProducedLastRecorded = comm->workFifoProduced;
    struct KernelFinishCallback* cb;
    NCCLCHECK(ncclCalloc(&cb, 1));
    cb->base.event = finishedEvent;
    cb->base.fn = KernelFinishCallback_fn;
    cb->workFifoConsumed = comm->workFifoProduced;
    ncclIntruQueueEnqueue(&comm->eventCallbackQueue, &cb->base);

    // We just stole scratchEvent so must create a new one.
    // coverity[leaked_storage]
    HGGCCHECK(hggcEventCreateWithFlags(&comm->sharedRes->scratchEvent, hggcEventDisableTiming));

    // coverity[leaked_storage]
  }

  // Enqueue event after NCCL kernel

  // Create dependency for deviceStream on launchStream. We know that deviceStream
  // hasn't been modified since launchStream waited on it (in ncclLaunchPrepare),
  // so we can say that launchStream subsumes it.
  NCCLCHECKGOTO(ncclStrongStreamWaitStream(planner->capturingGraph, &comm->sharedRes->deviceStream, launchStream, /*b_subsumes_a=*/true), result, resume1);
  resume1:
    // Create dependency for other user streams (skip launch stream) on deviceStream.
    // Again, the user streams haven't been touched since deviceStream waited on them
    // so we can say they are subsumed by deviceStream.
    struct ncclCudaStreamList* sl = planner->streams->next;
    while (sl != nullptr) {
      NCCLCHECKGOTO(ncclStrongStreamWaitStream(planner->capturingGraph, sl->stream, &comm->sharedRes->deviceStream, /*b_subsumes_a=*/true), result, resume2);
    resume2:
      sl = sl->next;
    }
    // Release device stream as acquired in ncclLaunchPrepare()

    NCCLCHECKGOTO(ncclStrongStreamRelease(planner->capturingGraph, &comm->sharedRes->deviceStream), result, resume3);
  resume3:;
  return result;
}

ncclResult_t ncclLaunchReset(ncclComm_t comm) {
  comm->hgtxMessageIndex = 0;
  return ncclSuccess;
}

/*****************************************************************************/
/* Enqueueing system : computation of kernel and proxy operations parameters */
/*****************************************************************************/

static bool algoSupportsRedOp(ncclTaskColl* info, int algorithm) {
  if (algorithm == NCCL_ALGO_PAT && info->func == ncclFuncReduceScatter &&
      (info->opDev.op == ncclDevPreMulSum || info->opDev.op == ncclDevSumPostDiv)) return false;
  return true;
}

static ncclResult_t defaultGetAlgoInfo(ncclComm_t comm, ncclTaskColl* info) {
  float minTime = 3600000000.0; // Hopefully no operation will take an hour to complete.
  // Find algorithm / protocol.
  info->algorithm = NCCL_ALGO_UNDEF;
  info->protocol = NCCL_PROTO_UNDEF;
  for (int a=0; a<NCCL_NUM_ALGORITHMS; a++) {
    if (a == NCCL_ALGO_COLLNET) continue;
    /* PAT reduceScatter doesn't support scaling yet */
    if (!algoSupportsRedOp(info, a)) continue;
    for (int p=0; p<NCCL_NUM_PROTOCOLS; p++) {
      float time;
      NCCLCHECK(ncclTopoGetAlgoTime(comm, info->func, a, p, info->nBytes, info->nMaxChannels, &time));
      if (time >= 0 && time < minTime) {
        info->algorithm = a;
        info->protocol = p;
        minTime = time;
      }
    }
  }

  if (info->algorithm == NCCL_ALGO_UNDEF || info->protocol == NCCL_PROTO_UNDEF) {
    ERROR("Error : no algorithm/protocol available");
    return ncclInternalError;
  }

  if (comm->rank == 0) TRACE(NCCL_TUNING, "%ld Bytes -> Algo %d proto %d time %f", info->nBytes, info->algorithm, info->protocol, minTime);
  TRACE(NCCL_COLL, "%ld Bytes -> Algo %d proto %d time %f", info->nBytes, info->algorithm, info->protocol, minTime);

  int nc = (info->nMaxChannels > 0) ? info->nMaxChannels :
           (info->algorithm == NCCL_ALGO_FC) ? comm->fcnChannels : comm->nChannels;
  int nt = comm->maxThreads[info->algorithm][info->protocol];
  int threadThreshold = comm->threadThresholds[info->algorithm][info->protocol];
  while (info->nBytes < nc*nt*threadThreshold) {
    if (nc >= 2) nc--;
    else if ((nt % 128) == 0) nt/=2;
    else break;
  }
#ifndef NO_EXTRA_WARP
  if (info->protocol == NCCL_PROTO_SIMPLE || info->protocol == NCCL_PROTO_SIGNAL
      || info->protocol == NCCL_PROTO_SIMPLE_BULK || info->protocol == NCCL_PROTO_SIGNAL_BULK
      || info->protocol == NCCL_PROTO_SIMPLE_BULK_AR) {
    nt += WARP_SIZE; // Extra warp for sync
  }
  if ((info->protocol == NCCL_PROTO_SIMPLE || info->protocol == NCCL_PROTO_SIGNAL
        || info->protocol == NCCL_PROTO_SIMPLE_BULK || info->protocol == NCCL_PROTO_SIGNAL_BULK
        || info->protocol == NCCL_PROTO_SIMPLE_BULK_AR) &&
      info->algorithm == NCCL_ALGO_TREE) {
    nt += WARP_SIZE;
  }
#endif
  if (info->algorithm == NCCL_ALGO_PAT) nt = NCCL_MAX_NTHREADS;
  info->nMaxChannels = nc;
  info->nThreads = nt;
  return ncclSuccess;
}

// Use the default topo-based tuner if tuner plugin is not successful.
// Call the plugin first. Let it set algo+proto, and/or nChannels.
// Then, defaultGetAlgoInfo will set algo/proto if not set, then nChannels and nThreads based on algo/proto.
// Finally, nChannels will be overridden by the plugin setting.
static ncclResult_t getAlgoInfo(ncclComm_t comm, ncclTaskColl* info, ncclSimInfo_t* simInfo = NULL) {
  if (comm->nRanks == 1) {
#ifdef KERNEL_LOOPBACK
    info->nMaxChannels = 1;
    info->nThreads = NCCL_MIN_NTHREADS;
#endif
    // Single-rank: no inter-rank communication is performed, so the estimated
    // time is 0. Keep this aligned with NCCL upstream, where the single-rank
    // cost is explicitly set to 0.0 in updateCollCostTable.
    if (simInfo) simInfo->estimatedTime = 0.f;
    return ncclSuccess;
  }

  info->algorithm = NCCL_ALGO_RING;
  info->protocol = NCCL_PROTO_LL;
  int nChannels = 0;

  if (comm->tuner != NULL) {
    NCCLCHECK(comm->tuner->getCollInfo(
          info->func, comm->nRanks, info->nBytes,
          0, 0, 0,
          &info->algorithm, &info->protocol, &nChannels, &info->nThreads));

    if (nChannels > 0 && (info->algorithm < 0 || info->algorithm >= NCCL_NUM_ALGORITHMS ||
        info->algorithm == NCCL_ALGO_COLLNET ||
        info->protocol < 0 || info->protocol >= NCCL_NUM_PROTOCOLS)) {
      WARN("Tuner plugin selected unsupported v1 algorithm %d or protocol %d; using the internal tuner instead",
          info->algorithm, info->protocol);
      nChannels = 0;
    }

    if (nChannels > 0 && !algoSupportsRedOp(info, info->algorithm)) {
      WARN("Tuner plugin selected %s for %s, which does not support the requested reduction op; using the internal tuner instead",
          ncclAlgoStr[info->algorithm], ncclFuncStr[info->func]);
      nChannels = 0;
    }
  }
  // if plugin do not provide valid config, use default;
  if (nChannels <= 0) {
    NCCLCHECK(defaultGetAlgoInfo(comm, info));
  } else {
    info->nMaxChannels = nChannels;
  }
  // record dispatch strategy tuning info
  comm->collType = info->func;
  comm->nBytes = info->nBytes;

  if (simInfo) {
    // Estimate the time of the finally chosen (algorithm, protocol) by reusing
    // the same internal model as defaultGetAlgoInfo (ncclTopoGetAlgoTime).
    // This guarantees a sensible non-zero value regardless of whether the
    // tuner plugin participated in algo selection, and keeps the estimate
    // self-consistent with how algo/proto were selected.
    float time = -1.f;
    if (ncclTopoGetAlgoTime(comm, info->func, info->algorithm, info->protocol,
                            info->nBytes, info->nMaxChannels, &time) == ncclSuccess
        && time >= 0.f) {
      simInfo->estimatedTime = time;
    } else {
      simInfo->estimatedTime = 0.f;
    }
  }
  return ncclSuccess;
}

// Return payload chunk bytes and matching proxy parameters from task metadata.
// nBytes describes this CBD region; task remains the original collective.
static ncclResult_t calcCollChunking(
    ncclComm_t comm, const struct ncclTaskColl* task, int nChannels, size_t nBytes,
    uint32_t* outChunkSize, struct ncclProxyOp* proxyOp) {
  ncclPattern_t pattern;
  switch (task->func) {
    case ncclFuncBroadcast:
      pattern = task->algorithm == NCCL_ALGO_TREE ? ncclPatternTreeDown : ncclPatternPipelineFrom; break;
    case ncclFuncReduce:
      pattern = task->algorithm == NCCL_ALGO_TREE ? ncclPatternTreeUp : ncclPatternPipelineTo; break;
    case ncclFuncReduceScatter:
      pattern = task->algorithm == NCCL_ALGO_PAT ? ncclPatternPatUp : ncclPatternRing; break;
    case ncclFuncAllGather:
      pattern = task->algorithm == NCCL_ALGO_PAT ? ncclPatternPatDown : ncclPatternRing; break;
    case ncclFuncAllReduce:
      pattern = task->algorithm == NCCL_ALGO_TREE ? ncclPatternTreeUpDown : ncclPatternRingTwice;
      break;
    default:
      ERROR("Unknown pattern for collective %d algorithm %d", task->func, task->algorithm);
      return ncclInternalError;
  }
  int nstepsPerLoop, nchunksPerLoop;
  switch (pattern) {
    case ncclPatternTreeUp:
    case ncclPatternTreeDown:
    case ncclPatternTreeUpDown:
    case ncclPatternPipelineFrom:
    case ncclPatternPipelineTo:
    case ncclPatternPatUp:
    case ncclPatternPatDown:
      nstepsPerLoop = nchunksPerLoop = 1; break;
    case ncclPatternRing:
      nstepsPerLoop = comm->nRanks-1; nchunksPerLoop = comm->nRanks; break;
    case ncclPatternRingTwice:
      nstepsPerLoop = 2*(comm->nRanks-1); nchunksPerLoop = comm->nRanks; break;
    default:
      ERROR("Unknown pattern %d", pattern);
      return ncclInternalError;
  }

  int stepSize   = comm->buffSizes[task->protocol]/NCCL_STEPS;
  const bool useTaskChunkSteps = (task->algorithm == NCCL_ALGO_RING || task->algorithm == NCCL_ALGO_FC) &&
      (task->protocol == NCCL_PROTO_SIMPLE || task->protocol == NCCL_PROTO_SIGNAL ||
       task->protocol == NCCL_PROTO_SIMPLE_BULK || task->protocol == NCCL_PROTO_SIGNAL_BULK ||
       task->protocol == NCCL_PROTO_SIMPLE_BULK_AR);
  // Preserve FC's device chunk size now that CBD computes it on the host.
  int chunkSteps = useTaskChunkSteps ? task->chunkSteps : 1;
  // Host slice steps describe proxy progress; keep the existing Ring-only rule.
  int sliceSteps = useTaskChunkSteps && task->algorithm == NCCL_ALGO_RING ? task->sliceSteps : 1;
  int chunkSize  = stepSize*chunkSteps;

  // Choose the chunk size before encoding the per-channel payload.
  if (task->algorithm == NCCL_ALGO_TREE &&
      (task->protocol == NCCL_PROTO_SIMPLE || task->protocol == NCCL_PROTO_SIGNAL
       || task->protocol == NCCL_PROTO_SIMPLE_BULK || task->protocol == NCCL_PROTO_SIGNAL_BULK
       || task->protocol == NCCL_PROTO_SIMPLE_BULK_AR)) {
    if (pattern == ncclPatternTreeUpDown) {
      // Optimize chunkSize / nSteps
      while (nBytes / (nChannels*chunkSize) < comm->channels[0].tree.depth*8 && chunkSize > 131072) chunkSize /= 2;
      while (nBytes / (nChannels*chunkSize) < comm->channels[0].tree.depth*4 && chunkSize > 65536) chunkSize /= 2;
      while (nBytes / (nChannels*chunkSize) < comm->channels[0].tree.depth && chunkSize > 32768) chunkSize /= 2;
    }
  } else if (task->algorithm == NCCL_ALGO_PAT &&
      (task->protocol == NCCL_PROTO_SIMPLE || task->protocol == NCCL_PROTO_SIGNAL
       || task->protocol == NCCL_PROTO_SIMPLE_BULK || task->protocol == NCCL_PROTO_SIGNAL_BULK
       || task->protocol == NCCL_PROTO_SIMPLE_BULK_AR)) {
    // Optimize chunkSize / nSteps for PAT
    while ((size_t)chunkSize*nChannels*32 > nBytes && chunkSize > 65536) chunkSize /= 2;
  } else if (task->algorithm == NCCL_ALGO_TREE && task->protocol == NCCL_PROTO_LL128) {
    int nNodes = comm->nNodes;
    float ppn = comm->nRanks / (float)nNodes;
    float nstepsLL128 = 1+log2i(nNodes) + 0.1*ppn;
    while (nBytes / (nChannels*chunkSize) < nstepsLL128*64/ppn && chunkSize > 131072) chunkSize /= 2;
    while (nBytes / (nChannels*chunkSize) < nstepsLL128*16/ppn && chunkSize > 32768) chunkSize /= 2;
  }

  // Compute the payload once for both the device loop and proxy progress.
  int typeSize = ncclTypeSize(task->datatype);
  int chunkEffectiveSize = useTaskChunkSteps ? (stepSize / typeSize) * typeSize * chunkSteps :
      (chunkSize / typeSize) * typeSize;
  if (task->protocol == NCCL_PROTO_LL) {
    chunkEffectiveSize = (chunkEffectiveSize / sizeof(union ncclLLFifoLine)) * sizeof(uint64_t);
  } else if (task->protocol == NCCL_PROTO_LL128) {
    chunkEffectiveSize = ll128PayloadBytes(chunkEffectiveSize);
  }
  if (chunkEffectiveSize == 0) {
    WARN("Collective %s %s FIFO chunk is too small (%d bytes)", ncclFuncToString(task->func), ncclProtoStr[task->protocol], chunkSize);
    return ncclInvalidArgument;
  }
  const size_t grainSize = ncclProtoGrainSize(task->protocol);
  chunkEffectiveSize = chunkEffectiveSize / grainSize * grainSize;
  if (chunkEffectiveSize == 0 || size_t(chunkEffectiveSize) / grainSize >= (1u << 21)) {
    WARN("Collective chunk size %d cannot be represented in protocol grains %zu", chunkEffectiveSize, grainSize);
    return ncclInvalidArgument;
  }
  *outChunkSize = chunkEffectiveSize;
  if (comm->rank == 0) VERBOSE(NCCL_COLL, "Coll %d, size %ld -> nChannels: %d nThreads: %d, chunkSize %d (algo %d proto %d)\n",
      task->func, nBytes, nChannels, task->nThreads, chunkSize, task->algorithm, task->protocol);
  int nLoops = (int)(DIVUP(nBytes, (((size_t)(nChannels))*nchunksPerLoop*chunkEffectiveSize)));
  proxyOp->nsteps = nstepsPerLoop * nLoops * chunkSteps;
  proxyOp->sliceSteps = sliceSteps;
  proxyOp->chunkSteps = chunkSteps;
  proxyOp->chunkSize = chunkEffectiveSize;
  proxyOp->protocol = task->protocol;
  proxyOp->algorithm = task->algorithm;
  proxyOp->collAPI = task->func;
  proxyOp->nChannels = nChannels;
  proxyOp->nPeers = (pattern == ncclPatternTreeUp || pattern == ncclPatternTreeDown ||
                    pattern == ncclPatternTreeUpDown) ? (NCCL_MAX_TREE_ARITY - 1) * 2 : 1;
  proxyOp->dtype = task->datatype;
  proxyOp->redOp = ncclNumOps;
  proxyOp->pattern = pattern;
  proxyOp->root = task->root;
  proxyOp->peer = task->root;
  // This is used by P2P to reduce the receive buffer size. We don't use it in collectives
  // because some protocols need to transmit more than the total size, plus they sometimes
  // round up
  if (pattern == ncclPatternPatUp || pattern == ncclPatternPatDown)
    // nBytes already includes all ranks' data for this region. The proxy
    // divides by nRanks to recover the per-rank range for this channel.
    proxyOp->nbytes = DIVUP(nBytes, nChannels);
  else
    proxyOp->nbytes = stepSize*proxyOp->sliceSteps;

  TRACE(NCCL_COLL,"opCount %lx slicesteps %d spl %d cpl %d nbytes %zi -> protocol %d nchannels %d nthreads %d, nloops %d nsteps %d chunksize %d comm %p",
      proxyOp->opCount, sliceSteps, nstepsPerLoop, nchunksPerLoop, nBytes, task->protocol, nChannels, task->nThreads,
      nLoops, proxyOp->nsteps, chunkSize, comm);
  return ncclSuccess;
}

#define RMT_BULK_V4_ALIGN 128
static ncclResult_t ncclUserBuffAlignmentCheck(const void* sendbuff, void* recvbuff) {
  // check kernel input buffers alignment conditions
  uint64_t sendbuffAligned = (uint64_t)(sendbuff) % RMT_BULK_V4_ALIGN;
  uint64_t recvbuffAligned = (uint64_t)(recvbuff) % RMT_BULK_V4_ALIGN;
  if (sendbuffAligned != 0 || recvbuffAligned != 0) {
    TRACE(NCCL_COLL|NCCL_P2P, "sendbuff %p, recvbuff %p not both 128B aligned", sendbuff, recvbuff);
  }

  return ncclSuccess;
}

static ncclResult_t addProfilerProxyOpIfNeeded(ncclComm_t comm, struct ncclProxyOp* op) {
  int tmp = op->pattern;
  op->pattern = ncclPatternProfiler;
  ncclResult_t ret = ncclAddProxyOpIfNeeded(comm, op);
  op->pattern = tmp;
  return ret;
}

ncclResult_t ncclComputeP2pProto(ncclComm_t comm, int* protocol) {
  ncclResult_t ret = ncclSuccess;
  // fixed priority
  if (comm->p2pProtoEnable[NCCL_PROTO_SIMPLE_BULK]) *protocol = NCCL_PROTO_SIMPLE_BULK;
  else if (comm->p2pProtoEnable[NCCL_PROTO_SIMPLE_BULK_AR]) *protocol = NCCL_PROTO_SIMPLE_BULK_AR;
  else if (comm->p2pProtoEnable[NCCL_PROTO_SIMPLE]) *protocol = NCCL_PROTO_SIMPLE;
  else if (comm->p2pProtoEnable[NCCL_PROTO_SIGNAL_BULK]) *protocol = NCCL_PROTO_SIGNAL_BULK;
  else if (comm->p2pProtoEnable[NCCL_PROTO_SIGNAL]) *protocol = NCCL_PROTO_SIGNAL;
  else *protocol = NCCL_PROTO_SIMPLE;

  if (usingMemcpy() && NCCL_PROTO_SIMPLE != *protocol) {
    INFO(NCCL_P2P, "p2p use memcpy, fallback to Simple");
    *protocol = NCCL_PROTO_SIMPLE;
  }
  return ret;
}

uint16_t ncclComputeP2pFuncIndex(int protocol) {
  uint16_t funcIndex = FUNC_INDEX_P2P_SIMPLE;
  switch (protocol) {
    case NCCL_PROTO_SIMPLE_BULK:
      funcIndex = FUNC_INDEX_P2P_SIMPLE_BULK;
      break;
    case NCCL_PROTO_SIGNAL:
      funcIndex = FUNC_INDEX_P2P_SIGNAL;
      break;
    case NCCL_PROTO_SIGNAL_BULK:
      funcIndex = FUNC_INDEX_P2P_SIGNAL_BULK;
      break;
    case NCCL_PROTO_SIMPLE_BULK_AR:
      funcIndex = FUNC_INDEX_P2P_SIMPLE_BULK_AR;
      break;
    default:
      funcIndex = FUNC_INDEX_P2P_SIMPLE;
      break;
  }
  return funcIndex;
}

// Spin until its safe to increase comm->workFifoProduced to desiredProduced.
static ncclResult_t waitWorkFifoAvailable(ncclComm_t comm, uint32_t desiredProduced) {
  bool hasRoom = (desiredProduced - comm->workFifoConsumed) <= comm->workFifoBytes;
  if (!hasRoom) {
    while (true) {
      NCCLCHECK(ncclCommPollEventCallbacks(comm, /*waitSome=*/true));
      hasRoom = (desiredProduced - comm->workFifoConsumed) <= comm->workFifoBytes;
      if (hasRoom) break;
      sched_yield();
    }
  }
  return ncclSuccess;
}

namespace {
  struct uploadWork_cleanup_t {
    struct ncclCommEventCallback base;
    void *hostBuf;
  };
  ncclResult_t uploadWork_cleanup_fn(
      ncclComm_t comm, struct ncclCommEventCallback* cb
    ) {
    struct uploadWork_cleanup_t* me = (struct uploadWork_cleanup_t*)cb;
    NCCLCHECK(ncclFree(me->hostBuf));
    HGGCCHECK(hggcEventDestroy(me->base.event));
    NCCLCHECK(ncclFree(me));
    return ncclSuccess;
  }
}

static ncclResult_t uploadWork(ncclComm_t comm, struct ncclKernelPlan* plan) {
  // isCeP2p plans carry no ncclDevKernelArgs at all (kernelArgs is null);
  // their device-visible work list was already reserved from the work FIFO
  // and filled by pcclP2pDmaBuildPlan.
  if (plan->isSymColl || plan->isCeColl || plan->isCeP2p || plan->isRma) return ncclSuccess;

  size_t workBytes = plan->workBytes;
  size_t batchBytes = plan->nWorkBatches*sizeof(struct ncclDevWorkBatch);
  void* fifoBufHost;
  uint32_t fifoCursor, fifoMask;

  switch (plan->workStorageType) {
  case ncclDevWorkStorageTypeArgs:
    plan->kernelArgs->workBuf = nullptr;
    fifoBufHost = (void*)plan->kernelArgs;
    fifoCursor = sizeof(ncclDevKernelArgs) + batchBytes;
    fifoMask = ~0u;
    break;
  case ncclDevWorkStorageTypeFifo:
    fifoBufHost = comm->workFifoBuf;
    fifoCursor = comm->workFifoProduced;
    fifoMask = comm->workFifoBytes-1;
    NCCLCHECK(waitWorkFifoAvailable(comm, fifoCursor + workBytes));
    plan->kernelArgs->workBuf = comm->workFifoBufDev;
    break;
  case ncclDevWorkStorageTypePersistent:
    // We rely on 16-byte alignment
    #if __cplusplus >= 201103L
    fifoBufHost = aligned_alloc(16, ROUNDUP(workBytes, 16));
    #else
    static_assert(16 <= alignof(max_align_t), "We rely on 16-byte alignment.");
    fifoBufHost = malloc(workBytes);
    #endif
    fifoCursor = 0;
    fifoMask = ~0u;
    break;
  default:
    return ncclInternalError;
  }
  plan->kernelArgs->workMask = fifoMask;

  // Batches were placed after kernelArgs by finishPlan(). Only thing left to
  // do is translate the work offset from zero based (in plan) to:
  //  ncclDevWorkStorageTypeArgs: offset from beginning of kernel args
  //  ncclDevWorkStorageTypeFifo: offset from base of fifo
  //  ncclDevWorkStorageTypePersistent: no translation since our dedicated buffer will also begin at zero.
  struct ncclDevWorkBatch* batchZero = (struct ncclDevWorkBatch*)(plan->kernelArgs+1);
  for (int b=0; b < plan->nWorkBatches; b++) {
    batchZero[b].offsetBase += fifoCursor;
  }

  // Write the channel-shared work structs.
  struct ncclWorkList* workNode = ncclIntruQueueHead(&plan->workQueue);
  while (workNode != nullptr) {
    char* dst = (char*)fifoBufHost;
    char* src = (char*)(workNode+1);
    for (int n = workNode->size; n != 0; n -= 16) {
      memcpy(
        __builtin_assume_aligned(dst + (fifoCursor & fifoMask), 16),
        __builtin_assume_aligned(src, 16),
        16
      );
      fifoCursor += 16;
      src += 16;
    }
    workNode = workNode->next;
  }

  plan->kernelArgs->kernelIdx = comm->kernelNum + 1 + comm->planner.uploadKernelSeq++;
  if (pcclParamDumpWorkElems() == 1) {
    for(int i = 0; i < MAXCHANNELS; i++) {
      comm->channelWorks[i] += plan->channelWorks[i];
    }
    NCCLCHECK(dumpNcclPlan(comm, plan, fifoBufHost));
  }

  switch (plan->workStorageType) {
  case ncclDevWorkStorageTypeFifo:
    comm->workFifoProduced = fifoCursor;
    if (comm->workFifoBufGdrHandle != nullptr) wc_store_fence();
    break;
  case ncclDevWorkStorageTypePersistent:
    { ncclResult_t result = ncclSuccess;
      struct uploadWork_cleanup_t* cleanup = nullptr;
      hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
      void* fifoBufDev = nullptr;
      hggcStream_t deviceStream = comm->sharedRes->deviceStream.hggcStream; // todo

      HGGCCHECKGOTO(hggcThreadExchangeStreamCaptureMode(&mode), result, fail);

      NCCLCHECKGOTO(ncclStrongStreamAcquire(ncclCudaGraphNone(comm->config.graphUsageMode), &comm->sharedRes->deviceStream), result, fail);

      HGGCCHECKGOTO(hggcMallocAsync(&fifoBufDev, workBytes, comm->memPool, deviceStream), result, fail);
      plan->workBufPersistent = fifoBufDev;
      plan->kernelArgs->workBuf = fifoBufDev;

      // coverity[uninit_use_in_call:FALSE] => fifoBufHost is never NULL
      HGGCCHECKGOTO(hggcMemcpyAsync(fifoBufDev, fifoBufHost, workBytes, hggcMemcpyDefault, deviceStream), result, fail);
      hggcEvent_t memcpyDone;
      HGGCCHECKGOTO(hggcEventCreateWithFlags(&memcpyDone, hggcEventDisableTiming), result, fail);
      HGGCCHECKGOTO(hggcEventRecord(memcpyDone, deviceStream), result, fail);

      NCCLCHECKGOTO(ncclCalloc(&cleanup, 1), result, fail);
      cleanup->base.fn = uploadWork_cleanup_fn;
      cleanup->base.event = memcpyDone;
      cleanup->hostBuf = fifoBufHost;
      ncclIntruQueueEnqueue(&comm->eventCallbackQueue, (struct ncclCommEventCallback *)cleanup);

      NCCLCHECKGOTO(ncclStrongStreamRelease(ncclCudaGraphNone(comm->config.graphUsageMode), &comm->sharedRes->deviceStream), result, fail);
      NCCLCHECKGOTO(ncclCommPollEventCallbacks(comm, /*waitSome=*/false), result, fail);

    finish_scope:
      if (mode != hggcStreamCaptureModeRelaxed) (void)hggcThreadExchangeStreamCaptureMode(&mode);
      return result;
    fail:
      if (!cleanup) free(fifoBufHost);
      goto finish_scope;
    } break;
  default: break;
  }
  return ncclSuccess;
}

ncclResult_t ncclLaunchKernelBefore_NoUncapturedHggc(ncclComm_t comm, struct ncclKernelPlan* plan) {
  // This code is called after we've checked in to the intra-process barrier
  // but before launching the kernel. We are not allowed to call HGGC unless the
  // kernel launch is captured.
  NCCLCHECK(uploadWork(comm, plan));
  return ncclSuccess;
}

static ncclResult_t reclaimPlan(ncclComm_t comm, struct ncclCommCallback* me) {
  struct ncclKernelPlan* plan = (struct ncclKernelPlan*)me; // cast from first member `reclaim`
  if (plan->persistent) {
    comm->sharedRes->persistentRefs -= 1;
    comm->localPersistentRefs -= 1;
    if (plan->workStorageType == ncclDevWorkStorageTypePersistent) {
      hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
      HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
      HGGCCHECK(hggcFree(plan->workBufPersistent));
      HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
    }
  }
  // Free coll tasks
  struct ncclTaskColl* ct = ncclIntruQueueHead(&plan->collTaskQueue);
  while (ct != nullptr) {
    struct ncclTaskColl* ct1 = ct->next;
    ncclMemoryPoolFree(&comm->memPool_ncclTaskColl, ct);
    ct = ct1;
  }
  // Free p2p tasks
  struct ncclTaskP2p* pt = ncclIntruQueueHead(&plan->p2pTaskQueue);
  while (pt != nullptr) {
    struct ncclTaskP2p* pt1 = pt->next;
    ncclMemoryPoolFree(&comm->memPool_ncclTaskP2p, pt);
    pt = pt1;
  }
  // Free any RMA tasks the launch path did not consume, e.g. an aborted group.
  while (!ncclIntruQueueEmpty(&plan->rmaTaskQueueCe)) {
    ncclMemoryPoolFree(&comm->memPool_ncclTaskRma, ncclIntruQueueDequeue(&plan->rmaTaskQueueCe));
  }
  // Free proxy ops

  struct ncclProxyOp* q = ncclIntruQueueHead(&plan->proxyOpQueue);
  while (q != nullptr) {
    struct ncclProxyOp* q1 = q->enqNext;
    ncclMemoryPoolFree(&comm->memPool_ncclProxyOp, q);
    q = q1;
  }

  // Run other free callbacks
  ncclResult_t result = ncclSuccess;
  while (!ncclIntruQueueEmpty(&plan->cleanupQueue)) {
    struct ncclCommCallback* cb = ncclIntruQueueDequeue(&plan->cleanupQueue);
    ncclResult_t res1 = cb->fn(comm, cb); // Expect to reclaim memory of cb
    if (res1 != ncclSuccess) result = res1;
  }
  NCCLCHECK(result);

  // Symk always owns a 4 KiB pool slot, even when the launch uses a shorter prefix.
  if (plan->isSymColl && plan->workStorageType == ncclDevWorkStorageTypeArgs
      && plan->kernelSymkArgs != nullptr) {
    ncclMemoryPoolFree<pcclSymkDevWorkArgs4K>(&comm->memPool_kernelSymkArgs,
        reinterpret_cast<pcclSymkDevWorkArgs4K*>(plan->kernelSymkArgs));
    plan->kernelSymkArgs = nullptr;
  }

  // // Free plan struct
  ncclMemoryPoolFree(&comm->memPool_ncclKernelPlan, plan);
  return ncclSuccess;
}

static void persistentDestructor(void* plans_) {
  struct ncclKernelPlan* plan = (struct ncclKernelPlan*)plans_;
  if (plan == nullptr) return;
  ncclComm_t comm = plan->comm;
  while (plan != nullptr) {
    struct ncclKernelPlan* next = plan->next;
    ncclIntruQueueMpscEnqueue(&comm->callbackQueue, &plan->reclaimer);
    plan = next;
  }
}

#define PCCL_DEFAULT_LL_THRESHOLD 8192
#define PCCL_DEFAULT_LL_THRESHOLD_PPU0015 16384
NCCL_PARAM(P2pLLThreshold, "P2P_LL_THRESHOLD", -2);
static ncclResult_t addP2pToPlan(
    ncclComm_t comm, struct ncclKernelPlan* plan, int baseProtocol, int funcIndex,
    int p2pRound, int p2pEpoch, int channelId,
    int sendRank, void* sendAddr, ssize_t sendBytes,
    int recvRank, void* recvAddr, ssize_t recvBytes,
    ssize_t totSendBytes, ssize_t totRecvBytes,
    struct ncclTaskP2p** p2pTasks, int maxP2pWorkPerBatch,
    const int* nChannels, const int* concurrentTasks
  ) {
  constexpr int connIndex = 1;
  bool selfSend = (sendRank == comm->rank);
  if (selfSend && totSendBytes != totRecvBytes) return ncclInvalidUsage;
  // recv: dir=0, send: dir=1
  void* addrs[2] = {recvAddr, sendAddr};
  ssize_t bytes[2] = {recvBytes, sendBytes};
  const ssize_t totBytes[2] = {totRecvBytes, totSendBytes};
  bool protoLL[2] = {!selfSend, !selfSend};
  bool network[2] = {false, false};
  struct ncclProxyOp proxyOps[2] = {};
  int nProxyOps = selfSend ? 0 : 2;
  if (!selfSend) {
    struct ncclChannelPeer** channelPeers = comm->channels[channelId].peers;
    for (int dir = 0; dir <= 1; dir++) {
      int peerRank = dir ? sendRank : recvRank;
      struct ncclConnector* conn = dir ? &channelPeers[peerRank]->send[connIndex]
                                       : &channelPeers[peerRank]->recv[connIndex];
      protoLL[dir] &= conn->conn.buffs[NCCL_PROTO_LL] != nullptr;
      network[dir] |= conn->transportComm == (dir ? &netTransport.send : &netTransport.recv);
    }
  }

  // Arrays indexed by dir where recv=0, send=1:
  int protocol[2];
  int stepSize[2];
  int chunkSize[2];
  int chunkDataSize[2];
  bool ipcRegistered[2] = {false, false};
  ssize_t llThreshold = ncclParamP2pLLThreshold() >= 0 ? ncclParamP2pLLThreshold() :
                                                         (comm->compCap < 89 ? PCCL_DEFAULT_LL_THRESHOLD : PCCL_DEFAULT_LL_THRESHOLD_PPU0015);
  for (int dir = 0; dir < 2; dir++) { // 0=recv, 1=send
    // Only SIMPLE/SIMPLE_BULK kernels host the runtime LL switch.
    protoLL[dir] &= (baseProtocol == NCCL_PROTO_SIMPLE || baseProtocol == NCCL_PROTO_SIMPLE_BULK || baseProtocol == NCCL_PROTO_SIMPLE_BULK_AR);
    // Runtime LL switch gated by NCCL_P2P_LL_THRESHOLD on the total p2p payload across channels.
    protoLL[dir] &= totBytes[dir] <= llThreshold;
    protocol[dir] = protoLL[dir] ? NCCL_PROTO_LL : baseProtocol;

    stepSize[dir]  = comm->buffSizes[protocol[dir]] / NCCL_STEPS / SENDRECV_SLICEFACTOR;
    chunkSize[dir] = stepSize[dir];
    if (network[dir]) {
      // Tune chunk size for the network
      if (protocol[dir] != NCCL_PROTO_LL && bytes[dir] < stepSize[dir]) chunkSize[dir] /= 4;
      else if (bytes[dir] < 8 * stepSize[dir]) chunkSize[dir] /= 2;
    }
    chunkDataSize[dir] = chunkSize[dir];
    if (protocol[dir] == NCCL_PROTO_LL) chunkDataSize[dir] /= 2;

    if (bytes[dir] > 0 && addrs[dir] && PROTO_IS_SIMPLE_CLASS(protocol[dir]) && !selfSend) {
      int peerRank = dir ? sendRank : recvRank;
      int regFlag = 0;
      struct ncclChannelPeer** channelPeers = comm->channels[channelId].peers;
      struct ncclConnector* conn = dir ? &channelPeers[peerRank]->send[connIndex]
        : &channelPeers[peerRank]->recv[connIndex];
      void* regAddr = NULL;
      if (conn->conn.direct & NCCL_DIRECT_GPU) {
        // We require users registering buffers on both sides
        // as we do not use direct_read for now, send side only need set regUsed flag.
        NCCLCHECK(ncclRegisterP2pIpcBuffer(comm, addrs[dir], bytes[dir], peerRank, &regFlag, &regAddr, &plan->cleanupQueue));
        if (regFlag) {
          if (dir == 0) recvAddr = regAddr;
        }
      }
      ipcRegistered[dir] = regFlag ? true : false;
    }
  }

  VERBOSE(NCCL_P2P, "P2P rank=%d ch=%d recv[peer=%d bytes=%ld/%ld proto=%s] send[peer=%d bytes=%ld/%ld proto=%s]",
          comm->rank, channelId,
          recvRank, bytes[0], totBytes[0], ncclProtoStr[protocol[0]],
          sendRank, bytes[1], totBytes[1], ncclProtoStr[protocol[1]]);

  struct ncclWorkList* workNode = ncclMemoryStackAllocInlineArray<ncclWorkList, ncclDevWorkP2p>(&comm->memScoped, 1);
  workNode->workType = ncclDevWorkTypeP2p;
  workNode->size = sizeof(struct ncclDevWorkP2p);
  ncclIntruQueueEnqueue(&plan->workQueue, workNode);
  uint32_t workOffset = plan->workBytes;
  plan->workBytes += sizeof(struct ncclDevWorkP2p);

  struct ncclDevWorkP2p* work = (struct ncclDevWorkP2p*)(workNode+1);
  work->comm = comm->devComm;
  work->sendbuff = sendAddr;
  work->sendChunkSize = chunkSize[1];
  work->sendCount = sendBytes;
  work->sendRegUsed = ipcRegistered[1];
  work->sendProtoLL = protoLL[1];
  work->sendRank = sendRank;
  work->recvbuff = recvAddr;
  work->recvChunkSize = chunkSize[0];
  work->recvCount = recvBytes;
  work->recvRank = recvRank;
  work->recvRegUsed = ipcRegistered[0];
  work->recvProtoLL = protoLL[0];
  work->profilerEnabled = ncclProfilerPluginLoaded() && ((p2pTasks[0] ? p2pTasks[0] : p2pTasks[1])->eActivationMask & ncclProfileKernelCh);

  plan->channelMask |= uint64_t(1)<<channelId;
  // Add batch first.
  addWorkBatchToPlan(comm, plan, channelId, ncclDevWorkTypeP2p, funcIndex, workOffset, p2pRound, maxP2pWorkPerBatch, p2pEpoch);
  plan->channelWorks[channelId]++;
  plan->threadPerBlock = std::max<unsigned>(plan->threadPerBlock, NCCL_MAX_NTHREADS);

  // Record the first kernel to launch
  // Just for HGGC kernel to know this is a P2P operation
  // The HGGC kernel does not use the inlined first work element as fastpath argument
  if (plan->kernelFn == NULL) {
    plan->kernelFn = ncclKerns[funcIndex];
    plan->funcIndex = funcIndex;
  }

  for (int dir = 0; dir < nProxyOps; dir++) {
    struct ncclProxyOp* op = &proxyOps[dir];
    op->root = dir ? sendRank : recvRank;
    op->sliceSteps = 1;
    op->chunkSteps = 1;
    op->dtype = ncclInt8;
    op->redOp = ncclSum;
    op->protocol = protocol[dir];
    op->pattern = dir ? ncclPatternSend : ncclPatternRecv;
    op->chunkSize = chunkSize[dir];
    op->coll = p2pTasks[dir] ? p2pTasks[dir]->func : 0;
    op->collAPI = p2pTasks[dir] ? p2pTasks[dir]->collAPI : 0;
    op->nChannels = nChannels[dir];
    op->nPeers = concurrentTasks[dir];
    op->task.p2p = p2pTasks[dir];
    op->rank = comm->rank;
    op->eActivationMask = p2pTasks[dir] ? p2pTasks[dir]->eActivationMask : 0;
    // The following are modified per channel below:
    // op->channelId, op->opCount, op->nsteps, op->nbytes.
  }

  int incWorkCounter = -1;
  for (int dir = 0; dir < nProxyOps; dir++) {
    ssize_t bytes = dir ? work->sendCount : work->recvCount;
    if (bytes < 0) {
      proxyOps[dir].nsteps = 0;
    } else if (bytes == 0) {
      proxyOps[dir].nsteps = 1;
      proxyOps[dir].nbytes = 0;
    } else {
      proxyOps[dir].nsteps = DIVUP(bytes, chunkDataSize[dir]);
      proxyOps[dir].nbytes = bytes;
      if (proxyOps[dir].protocol == NCCL_PROTO_LL) {
        proxyOps[dir].nbytes *= 2;
        proxyOps[dir].nbytes = ROUNDUP(proxyOps[dir].nbytes, sizeof(union ncclLLFifoLine));
      }
    }

    // Increment work counter for <send, recv> pair rather than individual p2p
    if (proxyOps[dir].nsteps && incWorkCounter < 0) {
      proxyOps[dir].incWorkCounter = true;
      incWorkCounter = dir;
    }

    if (proxyOps[dir].nsteps != 0) {
      // Calculate the opCount after adding batch since then the batch count will
      // equal one plus the batch index this p2p settled in.
      proxyOps[dir].channelId = channelId;
      proxyOps[dir].opCount = uint64_t(comm->planner.wipPlan.channels[channelId].nWorkBatchesP2p)<<1 | 1;
      NCCLCHECK(ncclAddProxyOpIfNeeded(comm, &proxyOps[dir]));
      NCCLCHECK(addProfilerProxyOpIfNeeded(comm, &proxyOps[dir]));
      // Update number of channels propagated to the profiler
      if (p2pTasks[dir]) p2pTasks[dir]->nChannels++;
    }
  }

  return ncclSuccess;
}

static constexpr int64_t kDefaultP2pSwitchSerialThreshold = 65536;
PCCL_PARAM(P2pSwitchSerialThreshold, "P2P_SWITCH_SERIAL_THRESHOLD", kDefaultP2pSwitchSerialThreshold);
PCCL_PARAM(P2pSwitchSerialFactor, "P2P_SWITCH_SERIAL_FACTOR", -2);
PCCL_PARAM(P2pSwitchMaxWorkPerBatch, "P2P_SWITCH_MAX_WORK_PER_BATCH", -2);

static int getP2pSwitchMaxWorkPerBatch(ncclComm_t comm, ssize_t maxPeerBytes) {
  const int64_t configuredMaxWorks = pcclParamP2pSwitchMaxWorkPerBatch();
  if (configuredMaxWorks != -2) {
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(
        NCCL_MAX_DEV_WORK_P2P_PER_BATCH, configuredMaxWorks)));
  }
  struct BatchConfig {
    int nRanks;
    ssize_t minPeerBytes, maxPeerBytes;
    int maxWorks;
  };
  static constexpr BatchConfig configs[] = {
    {16,  64_MB, 128_MB, 2},
    {32,  64_MB, 128_MB, 2},
    {32, 256_MB, 256_MB, 2},
    {64,  64_MB,  64_MB, 2},
    {64, 128_MB, 256_MB, 2},
  };
  for (const BatchConfig& config : configs) {
    if (comm->nRanks == config.nRanks &&
        config.minPeerBytes <= maxPeerBytes && maxPeerBytes <= config.maxPeerBytes) {
      return config.maxWorks;
    }
  }
  return 1;
}

static size_t getP2pChunkSize(ncclComm_t comm, size_t totalSize, int minChannels, int maxChannels, size_t minSize, size_t maxSize, int *nChannelsPtr,
                              bool isGatherScatter = false) {
  // The caller passes -1 for a missing send or receive (SIZE_MAX); return 0 channels to avoid overflow and false full-channel capping, and 1 channel for 0-byte sync.
  if (totalSize == 0 || totalSize == SIZE_MAX) {
    *nChannelsPtr = (totalSize == 0) ? 1 : 0;
    return minSize;
  }

  size_t size = std::max(minSize, DIVUP(totalSize, minChannels));
  int nChannels = minChannels;
  while (size > maxSize && nChannels <= maxChannels/2) {
    nChannels *= 2;
    size = DIVUP(totalSize, nChannels);
  }

  // Share the 512 B fine alignment granularity with autoTiling, capped at minSize for small buffers.
  constexpr size_t kSwitchP2pFineAlign = 512;
  const size_t fineAlign = std::min(minSize, kSwitchP2pFineAlign);
  const bool switchOpt = pcclEnableGlobalIcnP2pThroughSwitchOpt(comm);
  if (switchOpt && isGatherScatter) {
    // Clamp to channels actually needed at minSize so small Gather/Scatter transfers avoid over-allocating channels.
    const size_t maxUsedChannels = DIVUP(totalSize, minSize);
    if (maxUsedChannels < (size_t)nChannels) nChannels = (int)maxUsedChannels;
    if (nChannels > 1 && (nChannels & 1)) {
      // Keep an even channel count (>1) to avoid uneven channel distribution, then re-expand if chunks exceed maxSize.
      nChannels -= 1;
      size = std::max(minSize, DIVUP(totalSize, nChannels));
      while (size > maxSize && nChannels <= maxChannels/2) {
        nChannels *= 2;
        size = DIVUP(totalSize, nChannels);
      }
    }
    ALIGN_SIZE(size, fineAlign);
  } else {
    ALIGN_SIZE(size, minSize);
  }

  const int channelsPerPeer = *nChannelsPtr;
  *nChannelsPtr = nChannels;
  if (!switchOpt || nChannels >= channelsPerPeer) return size;

  const int64_t threshold = pcclParamP2pSwitchSerialThreshold();
  if (threshold <= 0) return size;

  const int64_t factor = pcclParamP2pSwitchSerialFactor();
  // Large automatic tiles skip serial alignment, so require the default serial threshold and factor.
  const bool autoTiling =
      comm->nRanks > 8 && factor == -2 && threshold == kDefaultP2pSwitchSerialThreshold;

  size_t checkSize, tileSize;
  if (autoTiling) {
    if (totalSize < 4_MB * channelsPerPeer) return size;

    const size_t sizePerChannel = DIVUP(totalSize, channelsPerPeer);
    tileSize = ROUNDUP(sizePerChannel, fineAlign);
    if (totalSize < 8_MB * channelsPerPeer) {
      // In the middle range, serial and transport-step alignment must also leave every channel occupied.
      const size_t interval = size_t(threshold) * comm->nRanks;
      if (interval == 0 || sizePerChannel < interval) return size;
      checkSize = ROUNDUP(sizePerChannel, interval);
      ALIGN_SIZE(checkSize, minSize);
    } else {
      checkSize = tileSize;
    }
  } else {
    const size_t sizePerChannel = DIVUP(totalSize, channelsPerPeer);
    size_t interval = size_t(threshold) * comm->nRanks;
    if (comm->nRanks > 8) interval *= factor == -2 ? 8 : std::max<int64_t>(1, factor);
    if (interval == 0 || sizePerChannel < interval) return size;
    if (isGatherScatter) {
      // Unidirectional Gather/Scatter skips serial-interval coarse alignment to avoid tail-channel skew on large messages.
      tileSize = ROUNDUP(sizePerChannel, fineAlign);
    } else {
      tileSize = ROUNDUP(sizePerChannel, interval);
      ALIGN_SIZE(tileSize, minSize);
    }
    checkSize = tileSize;
  }
  const size_t channelsNeeded = DIVUP(totalSize, checkSize);
  if (channelsNeeded != size_t(channelsPerPeer)) return size;
  *nChannelsPtr = channelsPerPeer;
  return tileSize;
}

static ncclResult_t scheduleP2pTasksToPlan(ncclComm_t comm, int* p2pEpoch, int* p2pRound,
                                           bool pureAlltoallGroup, bool bidirectionalGroup,
                                           struct ncclKernelPlan* plan, struct ncclKernelPlanBudget* budget) {
  struct ncclKernelPlanner* planner = &comm->planner;
  int nRanks = comm->nRanks;
  struct ncclKernelPlanner::Peer* peers = planner->peers;

  int protocol;
  NCCLCHECK(ncclComputeP2pProto(comm, &protocol));
  int funcIndex = ncclComputeP2pFuncIndex(protocol);

  // Compute how much to split operations
  // Natural step size matching buffer steps.
  ssize_t stepSize = comm->buffSizes[protocol] / NCCL_STEPS;
  // Try to use all channels
  int nChannelsMax = comm->p2pnChannelsPerPeer;
  int nChannelsMin = nChannelsMax;
  // Try to use all channels, but one channel per operation.
  while (nChannelsMin*comm->nRanks > comm->p2pnChannels && nChannelsMin > 1) nChannelsMin /= 2;
  if (comm->nNodes == 1 || (comm->config.nChannelsPerNetPeer == PCCL_CONFIG_UNDEF_INT && comm->p2pMaxPeers == 0)) {
    while (nChannelsMax*comm->nRanks > comm->p2pnChannels*4 && nChannelsMax > 1) nChannelsMax /= 2;
  }

  // Snapshot the remaining task counts before this plan starts dequeuing tasks.
  const int planTotalTasks[2] = {planner->nTasksP2pRecv, planner->nTasksP2pSend};

  // Traverse the pre-computed p2p schedule. p2pRound (0..nRanks-1) and p2pEpoch
  // persist across plans via pointer args, so after a budget-triggered split the
  // next plan resumes exactly where we left off. The schedule is swept repeatedly
  // (p2pRound resets to 0, p2pEpoch increments) until all tasks are drained,
  // supporting queue depth > 1 (multiple send/recv to the same peer).
  while (planner->nTasksP2p != 0) {
    for (; *p2pRound < nRanks; (*p2pRound)++) {
      int sendRank = comm->p2pSchedule[*p2pRound].sendRank;
      int recvRank = comm->p2pSchedule[*p2pRound].recvRank;
      struct ncclTaskP2p* send = ncclIntruQueueHead(&peers[sendRank].sendQueue);
      struct ncclTaskP2p* recv = ncclIntruQueueHead(&peers[recvRank].recvQueue);
      if (send == NULL && recv == NULL) continue;

      if (sendRank == comm->rank) {
        if (send != NULL && recv == NULL) {
          WARN("Trying to send to self without a matching recv");
          return ncclInvalidUsage;
        }
        if (send == NULL && recv != NULL) {
          WARN("Trying to recv to self without a matching send");
          return ncclInvalidUsage;
        }
      }
      ssize_t totSendBytes = -1, totRecvBytes = -1;
      if (send != NULL) totSendBytes = send->bytes;
      if (recv != NULL) totRecvBytes = recv->bytes;
      if (sendRank == comm->rank && send->buff == recv->buff) {
        // Skip send to self in-place (we don't need to support this).
        ncclIntruQueueDequeue(&peers[sendRank].sendQueue);
        ncclIntruQueueDequeue(&peers[recvRank].recvQueue);
        ncclMemoryPoolFree(&comm->memPool_ncclTaskP2p, send);
        ncclMemoryPoolFree(&comm->memPool_ncclTaskP2p, recv);
        planner->nTasksP2p -= 2;
        planner->nTasksP2pSend -= 1;
        planner->nTasksP2pRecv -= 1;
      } else {
        int nChannelsSend = comm->p2pnChannelsPerPeer, nChannelsRecv = comm->p2pnChannelsPerPeer;
        // Gate switch channel/alignment tuning per task so mixed groups keep matching send/recv partitioning.
        const bool isSendGatherScatter = send != NULL &&
            (send->collAPI == ncclFuncGather || send->collAPI == ncclFuncScatter);
        const bool isRecvGatherScatter = recv != NULL &&
            (recv->collAPI == ncclFuncGather || recv->collAPI == ncclFuncScatter);
        ssize_t sendChunkSize = getP2pChunkSize(comm, totSendBytes, nChannelsMin, nChannelsMax, stepSize, SENDRECV_SLICEFACTOR*stepSize, &nChannelsSend, isSendGatherScatter);
        ssize_t recvChunkSize = getP2pChunkSize(comm, totRecvBytes, nChannelsMin, nChannelsMax, stepSize, SENDRECV_SLICEFACTOR*stepSize, &nChannelsRecv, isRecvGatherScatter);
        int nChannels[2] = {recv ? nChannelsRecv : 0, send ? nChannelsSend : 0};
        int concurrentTasks[2] = {0, 0};
        if (comm->ncclNet->setNetAttr) {
          int maxConcurrent = comm->p2pnChannels / std::max(nChannels[0], nChannels[1]) * NCCL_MAX_DEV_WORK_P2P_PER_BATCH;
          concurrentTasks[0] = std::min(planTotalTasks[0], maxConcurrent);
          concurrentTasks[1] = std::min(planTotalTasks[1], maxConcurrent);
        }
        // Ensure room for worst case of one new batch per channel.
        int maxNBatches = 0;
        if (send && (nChannelsSend > maxNBatches)) {
          maxNBatches = nChannelsSend;
        }
        if (recv && (nChannelsRecv > maxNBatches)) {
          maxNBatches = nChannelsRecv;
        }
        if (!testBudget(budget, plan->nWorkBatches+maxNBatches, plan->workBytes + maxNBatches * sizeof(struct ncclDevWorkP2p))) {
          if (plan->nWorkBatches == 0 && plan->workBytes == 0) {
            ERROR("P2P operation with %d channels cannot fit in an empty plan: %zu batch bytes and %zu work bytes, "
                  "with %zd bytes available in args and %zd bytes outside args",
                  maxNBatches, maxNBatches * sizeof(struct ncclDevWorkBatch),
                  maxNBatches * sizeof(struct ncclDevWorkP2p), budget->inArgsBytes, budget->outArgsBytes);
            for (int r = 0; r < nRanks; r++) {
              while (!ncclIntruQueueEmpty(&peers[r].sendQueue)) {
                struct ncclTaskP2p* task = ncclIntruQueueDequeue(&peers[r].sendQueue);
                ncclMemoryPoolFree(&comm->memPool_ncclTaskP2p, task);
              }
              while (!ncclIntruQueueEmpty(&peers[r].recvQueue)) {
                struct ncclTaskP2p* task = ncclIntruQueueDequeue(&peers[r].recvQueue);
                ncclMemoryPoolFree(&comm->memPool_ncclTaskP2p, task);
              }
            }
            planner->nTasksP2p = 0;
            planner->nTasksP2pSend = 0;
            planner->nTasksP2pRecv = 0;
            planner->nTasksP2pAlltoall = 0;
            ncclMemoryPoolFree(&comm->memPool_ncclKernelPlan, plan);
            return ncclInvalidUsage;
          }
          return ncclSuccess;
        }
        ssize_t sendOffset = 0;
        ssize_t recvOffset = 0;
        int sendRemaining = 1, recvRemaining = 1;
        int chunk = 0;
        do {
          int channelId = pcclP2pChannelId(comm, *p2pRound, chunk);
          ssize_t sendBytes = totSendBytes - sendOffset;
          ssize_t recvBytes = totRecvBytes - recvOffset;
          if (sendBytes > sendChunkSize) { sendBytes = sendChunkSize; } else { sendRemaining = 0; }
          if (recvBytes > recvChunkSize) { recvBytes = recvChunkSize; } else { recvRemaining = 0; }
          // 0-bytes send/recv are considered as syncs. Make sure we only add syncs when requested
          // (total size == 0), otherwise set size to -1 so that the kernel skips the operation.
          if (sendBytes == 0 && totSendBytes != 0) sendBytes = -1;
          if (recvBytes == 0 && totRecvBytes != 0) recvBytes = -1;
          if (sendBytes >= 0 || recvBytes >= 0) {
            struct ncclTaskP2p* p2pTasks[2] = { recv, send };
            int maxP2pWorkPerBatch = NCCL_MAX_DEV_WORK_P2P_PER_BATCH;
            if (pcclEnableGlobalIcnP2pThroughSwitchOpt(comm) &&
                (nChannelsRecv == comm->p2pnChannelsPerPeer || nChannelsSend == comm->p2pnChannelsPerPeer)) {
              if (pureAlltoallGroup) {
                // Only native AllToAll has communicator-wide symmetric peer sizes.
                maxP2pWorkPerBatch = getP2pSwitchMaxWorkPerBatch(comm, std::max(totSendBytes, totRecvBytes));
              } else if (bidirectionalGroup) {
                // Cap bidirectional non-AllToAll groups to 1 work/batch; unidirectional Gather/Scatter keeps the default batch limit.
                maxP2pWorkPerBatch = 1;
              }
            }
            NCCLCHECK(addP2pToPlan(comm, plan, protocol, funcIndex, *p2pRound, *p2pEpoch, channelId,
                  sendRank, send ? ((char*)(send->buff)) + sendOffset : NULL, sendBytes,
                  recvRank, recv ? ((char*)(recv->buff)) + recvOffset : NULL, recvBytes,
                  totSendBytes, totRecvBytes,
                  p2pTasks, maxP2pWorkPerBatch, nChannels, concurrentTasks));
          }
          sendOffset += sendChunkSize;
          recvOffset += recvChunkSize;
          chunk++;
        } while (sendRemaining || recvRemaining);
        if (send) {
          // Profiler - We can overwrite groupAPI event handles here since all operations here belong to the same group
          plan->groupApiEventHandle = send->groupApiEventHandle;
          ncclIntruQueueDequeue(&peers[sendRank].sendQueue);
          ncclIntruQueueEnqueue(&plan->p2pTaskQueue, send);
          planner->nTasksP2p -= 1;
          planner->nTasksP2pSend -= 1;
        }
        if (recv) {
          // Profiler - We can overwrite groupAPI event handles here since all operations here belong to the same group
          plan->groupApiEventHandle = recv->groupApiEventHandle;
          ncclIntruQueueDequeue(&peers[recvRank].recvQueue);
          ncclIntruQueueEnqueue(&plan->p2pTaskQueue, recv);
          planner->nTasksP2p -= 1;
          planner->nTasksP2pRecv -= 1;
        }
      }
    }
    *p2pRound = 0;
    (*p2pEpoch)++;
  }
  return ncclSuccess;
}

// Traffic accounting follows NCCL's continuous-byte distribution planner.
static size_t collTrafficPerByte(ncclFunc_t func, int nRanks, int protocol) {
  size_t traffic = func == ncclFuncAllReduce ? 2 :
      (func == ncclFuncAllGather || func == ncclFuncReduceScatter ? nRanks : 1);
  return protocol == NCCL_PROTO_LL ? 4 * traffic : traffic;
}

static constexpr size_t ncclMinTrafficPerChannel = 16 << 10;

struct ncclCollChannelLayout {
  size_t cellsLo, cellsHi;
  size_t countLo, countMid, countHi;
  size_t elementsPerCell;
  int channelOffset, nChannels;
};

static ncclCollChannelLayout ncclComputeCollChannelLayout(
    size_t count, size_t elementsPerCell, size_t trafficPerCell, size_t trafficPerChannel,
    size_t currentTraffic, int channelId, int channelLimit) {
  ncclCollChannelLayout layout = {};
  layout.elementsPerCell = elementsPerCell;
  const size_t cells = DIVUP(count, elementsPerCell);
  if (cells == 0) return layout;

  size_t cellsPerChannel = std::min(cells, DIVUP(trafficPerChannel, trafficPerCell));
  layout.cellsLo = channelId + 1 == channelLimit ? cells :
      std::min(cells, DIVUP(trafficPerChannel - currentTraffic, trafficPerCell));
  int nMid = (cells - layout.cellsLo) / cellsPerChannel;
  layout.cellsHi = (cells - layout.cellsLo) % cellsPerChannel;
  const int used = (layout.cellsLo != 0) + nMid + (layout.cellsHi != 0);
  if (channelId + used > channelLimit) {
    nMid = channelLimit - channelId - 2;
    cellsPerChannel = (cells - layout.cellsLo) / (nMid + 1);
    layout.cellsHi = cellsPerChannel + (cells - layout.cellsLo) % (nMid + 1);
  }
  if (layout.cellsHi == 0 && nMid != 0) {
    layout.cellsHi = cellsPerChannel;
    --nMid;
  }
  if (layout.cellsLo == 0) {
    layout.channelOffset = 1;
    if (nMid == 0) {
      layout.cellsLo = layout.cellsHi;
      layout.cellsHi = 0;
    } else {
      layout.cellsLo = cellsPerChannel;
      --nMid;
    }
  }

  layout.countLo = layout.cellsLo * layout.elementsPerCell;
  layout.countMid = nMid != 0 ? cellsPerChannel * layout.elementsPerCell : 0;
  layout.countHi = layout.cellsHi * layout.elementsPerCell;
  (layout.countHi != 0 ? layout.countHi : layout.countLo) -= cells * layout.elementsPerCell - count;
  layout.nChannels = (layout.countLo != 0) + nMid + (layout.cellsHi != 0);
  return layout;
}

// Ring AllGather and ReduceScatter pass a channel's slice directly to the LL128 primitive.
// Round the fair share to a complete LL128 payload grain within a FIFO chunk.
static void alignSingleLl128RingLayout(const ncclTaskColl* task, size_t eltSize, size_t trafficPerByte,
                                      int channelBudget, int fifoStepBytes, size_t quantum, bool singleNode,
                                      ncclCollChannelLayout& layout) {
  const size_t elemsPerChunk = ll128PayloadBytes(fifoStepBytes) / eltSize;
  if (channelBudget <= 0 || task->count > size_t(channelBudget) * elemsPerChunk) return;

  // Each rank must derive the same channel boundaries from the protocol grain.
  const size_t grainElems = ncclProtoGrainSize(NCCL_PROTO_LL128) / eltSize;
  const size_t targetGrains = DIVUP(DIVUP(task->count, size_t(channelBudget)), grainElems);
  // Keep shallow Ring channels on a shared LL128 payload quantum.
  // The last active channel alone absorbs the fractional grain.
  if (quantum > 1 && targetGrains <= quantum && quantum * grainElems <= elemsPerChunk) {
    const size_t trafficPerGrain = grainElems * eltSize * trafficPerByte;
    // A full quantum may discard useful local channels. Keep the fair share
    // in whole LL128 grains on a single node and retain the shared stride across nodes.
    const size_t strideGrains = singleNode ? targetGrains : quantum;
    layout = ncclComputeCollChannelLayout(task->count, grainElems, trafficPerGrain,
        strideGrains * trafficPerGrain, 0, 0, channelBudget);
    return;
  }
  const size_t targetCount = targetGrains * grainElems;
  const size_t busiestCount = std::max({layout.countLo, layout.countMid, layout.countHi});
  if (targetCount > elemsPerChunk || DIVUP(busiestCount, grainElems) <= targetGrains) return;

  const size_t trafficPerGrain = grainElems * eltSize * trafficPerByte;
  layout = ncclComputeCollChannelLayout(task->count, grainElems, trafficPerGrain,
      targetCount * eltSize * trafficPerByte, 0, 0, channelBudget);
}

// The proxy keeps its full FIFO capacity and original step count. Only the
// device stride of the final, incomplete Ring AllReduce round is shortened.
static uint32_t ringTailGrains(size_t partBytes, int nranks, size_t grainBytes,
                               uint32_t capacity, uint32_t quantum) {
  const size_t bytesPerGrain = grainBytes * nranks;
  const size_t tail = partBytes % (bytesPerGrain * capacity);
  if (tail == 0) return capacity;
  const uint32_t needed = DIVUP(tail, bytesPerGrain);
  return std::min(capacity, ROUNDUP(needed, quantum));
}

static ncclResult_t scheduleCollTasksToPlan(ncclComm_t comm, struct ncclKernelPlan* plan, struct ncclKernelPlanBudget* budget) {
  struct ncclKernelPlanner* planner = &comm->planner;
  size_t trafficBytes = 0, workBytes = 0;
  int nPlanColls = 0, nChannels = 0;
  auto task = ncclIntruQueueHead(&planner->collTaskQueue);
  auto node = ncclIntruQueueHead(&planner->collWorkQueue);
  // Estimate the tasks fitting in this plan before assigning channel loads.
  while (task != nullptr) {
    if (!testBudget(budget, plan->nWorkBatches + DIVUP(nPlanColls, 4), plan->workBytes + workBytes + node->size)) break;
    ++nPlanColls;
    workBytes += node->size;
    trafficBytes += std::max(ncclMinTrafficPerChannel, task->count * ncclTypeSize(task->datatype) *
        collTrafficPerByte(task->func, comm->nRanks, task->protocol));
    nChannels = std::min(comm->nChannels, nChannels + task->nMaxChannels);
    task = task->next;
    node = node->next;
  }
  const size_t trafficPerChannel = std::max(ncclMinTrafficPerChannel, trafficBytes / std::max(1, nChannels));
  const bool singleColl = nPlanColls == 1;
  int channelId = 0;
  size_t currentTraffic = 0;
  while (nPlanColls != 0 && !ncclIntruQueueEmpty(&planner->collTaskQueue)) {
    struct ncclTaskColl* head = ncclIntruQueueHead(&planner->collTaskQueue);
    struct ncclWorkList* workNode = ncclIntruQueueHead(&planner->collWorkQueue);
    struct ncclDevWorkColl* devWork = (struct ncclDevWorkColl*)(workNode+1);
    if (!plan->usingExtKernel) {
      int channelLimit = head->algorithm == NCCL_ALGO_FC ? comm->fcnChannels : comm->nChannels;
      // Keep a partial final cell within the tuned budget. Grouped tasks share channels.
      if (singleColl) channelLimit = std::min(channelLimit, head->nMaxChannels);
#ifdef KERNEL_LOOPBACK
      if (comm->nRanks == 1) channelLimit = 1;
#endif
      if (channelLimit <= 0) return ncclInternalError;
      if (channelId >= channelLimit) {
        channelId = 0;
        currentTraffic = 0;
      } else if (currentTraffic >= trafficPerChannel && channelId + 1 < channelLimit) {
        ++channelId;
        currentTraffic = 0;
      }
      const size_t eltSize = ncclTypeSize(head->datatype);
      const size_t trafficPerByte = collTrafficPerByte(head->func, comm->nRanks, head->protocol);
      const size_t cellBytes = ROUNDUP(DIVUP(ncclMinTrafficPerChannel, trafficPerByte), size_t(16));
      ncclCollChannelLayout layout = ncclComputeCollChannelLayout(head->count, cellBytes / eltSize,
          cellBytes * trafficPerByte, trafficPerChannel, currentTraffic, channelId, channelLimit);
      uint32_t arQuantum = comm->ll128RingQuantum;
      if (singleColl && comm->nNodes == 1 && comm->ll128HalfWidth && head->func == ncclFuncAllReduce &&
          head->algorithm == NCCL_ALGO_RING && head->protocol == NCCL_PROTO_LL128 && arQuantum > 1) {
        // Within one Ring loop, balance channels in payload grains.
        // Use a half-round minimum stride. Beyond the first worker round,
        // keep half-round alignment to avoid short extra iterations.
        const size_t grainElems = ncclProtoGrainSize(NCCL_PROTO_LL128) / eltSize;
        const size_t grains = DIVUP(DIVUP(head->count, size_t(channelLimit)), grainElems);
        const size_t perRank = DIVUP(grains, size_t(comm->nRanks));
        const size_t capacity = ll128PayloadBytes(comm->buffSizes[NCCL_PROTO_LL128] / NCCL_STEPS);
        if (perRank <= capacity / ncclProtoGrainSize(NCCL_PROTO_LL128)) {
          const uint32_t halfRound = arQuantum / 2;
          arQuantum = perRank <= arQuantum ? std::max(halfRound, uint32_t(perRank)) : halfRound;
          const size_t traffic = grainElems * eltSize * trafficPerByte;
          layout = ncclComputeCollChannelLayout(head->count, grainElems, traffic,
              grains * traffic, 0, 0, channelLimit);
        }
      }
      if (singleColl && head->algorithm == NCCL_ALGO_RING && head->protocol == NCCL_PROTO_LL128 &&
          (head->func == ncclFuncAllGather || head->func == ncclFuncReduceScatter)) {
        alignSingleLl128RingLayout(head, eltSize, trafficPerByte, channelLimit,
            comm->buffSizes[NCCL_PROTO_LL128] / NCCL_STEPS, comm->ll128RingQuantum, comm->nNodes == 1, layout);
      }
      const int nChannels = layout.nChannels;
      if (nChannels == 0) return ncclInternalError;

      // Ensure room for worst case of one new batch per channel.
      if (!testBudget(budget, plan->nWorkBatches + nChannels, plan->workBytes + workNode->size)) {
        return ncclSuccess;
      }

      channelId += layout.channelOffset;
      head->nChannels = 0;
      devWork->channelLo = channelId;
      devWork->channelHi = channelId + nChannels - 1;
      devWork->cbd.countLo = layout.countLo;
      devWork->cbd.countMid = layout.countMid;
      devWork->cbd.countHi = layout.countHi;
      NCCLCHECK(ncclUserBuffAlignmentCheck(head->sendbuff, head->recvbuff));

      struct ncclProxyOp proxyOp = {}, proxyRegions[3] = {};
      const uint16_t funcIndex = FUNC_INDEX(head->func, head->opDev.op, head->datatype, head->algorithm, head->protocol);
      const size_t counts[3] = {devWork->cbd.countLo, devWork->cbd.countMid, devWork->cbd.countHi};
      uint32_t chunks[3] = {};
      for (int part = 0; part < 3; ++part) {
        if (counts[part] == 0) continue;
        const size_t partBytes = ncclFuncMaxSendRecvCount(head->func, comm->nRanks, counts[part]) * eltSize;
        uint32_t chunkSize;
        NCCLCHECK(calcCollChunking(comm, head, 1, partBytes, &chunkSize, &proxyRegions[part]));
        const size_t grainBytes = ncclProtoGrainSize(head->protocol);
        chunks[part] = chunkSize / grainBytes;
        if (head->func == ncclFuncAllReduce && head->algorithm == NCCL_ALGO_RING &&
            head->protocol == NCCL_PROTO_LL128) {
          chunks[part] = ringTailGrains(partBytes, comm->nRanks, grainBytes, chunks[part], arQuantum);
        } else if (head->func == ncclFuncAllReduce && head->algorithm == NCCL_ALGO_RING &&
                   head->protocol == NCCL_PROTO_LL) {
          // One LL payload round at the minimum Ring width. The stride
          // must agree across ranks even when their worker counts differ.
          constexpr uint32_t quantum = 2 * WARP_SIZE * sizeof(uint64_t) / ncclProtoGrainSize(NCCL_PROTO_LL);
          chunks[part] = ringTailGrains(partBytes, comm->nRanks, grainBytes, chunks[part], quantum);
        }
      }
      devWork->cbd.chunkGrainsLo = chunks[0];
      devWork->cbd.chunkGrainsMid = chunks[1];
      devWork->cbd.chunkGrainsHi = chunks[2];
      const size_t trafficPerCell = layout.elementsPerCell * eltSize * trafficPerByte;
      if (layout.cellsHi != 0) {
        channelId += nChannels - 1;
        currentTraffic = layout.cellsHi * trafficPerCell;
      } else {
        currentTraffic += layout.cellsLo * trafficPerCell;
      }
      if (currentTraffic >= trafficPerChannel && channelId + 1 != channelLimit) {
        ++channelId;
        currentTraffic = 0;
      }

      if (devWork->channelLo + nChannels > channelLimit) return ncclInternalError;
      uint64_t opCount = uint64_t(plan->collOpCount++) << 1;
      for (int bid = 0; bid < nChannels; ++bid) {
        const int channelId = devWork->channelLo + bid;
        const int region = channelId == devWork->channelLo ? 0 : channelId == devWork->channelHi ? 2 : 1;
        proxyOp = proxyRegions[region];
#ifdef ENABLE_TRACE
        if (ncclDebugLevel >= NCCL_LOG_TRACE && (ncclDebugMask & NCCL_COLL)) {
          size_t count, offset, bytes, chunkCount;
          ncclCollCbdPart(devWork, channelId, head->protocol, eltSize, &count, &offset, &bytes, &chunkCount);
          TRACE(NCCL_COLL, "CBD %s %s: channels [%u,%u] channel %d offset %zu bytes %zu payload %zu steps %d workBytes %zu",
                  ncclFuncToString(head->func), ncclProtoStr[head->protocol], unsigned(devWork->channelLo),
                  unsigned(devWork->channelHi), channelId, offset * eltSize, bytes * eltSize,
                  chunkCount * eltSize, proxyOp.nsteps, sizeof(*devWork));
        }
#endif
        // Proxy
        proxyOp.task.coll = head;
        proxyOp.coll = head->func;
        proxyOp.rank = comm->rank;
        proxyOp.eActivationMask = head->eActivationMask;
        proxyOp.incWorkCounter = true;
        proxyOp.channelId = channelId;
        if (proxyOp.nsteps) {
          ++head->nChannels; // Count channels with profiler proxy work.
          proxyOp.opCount = opCount;
          NCCLCHECK(ncclAddProxyOpIfNeeded(comm, &proxyOp));
          NCCLCHECK(addProfilerProxyOpIfNeeded(comm, &proxyOp));
        }

        addWorkBatchToPlan(comm, plan, channelId, workNode->workType, funcIndex, plan->workBytes);
        plan->channelWorks[channelId]++;

        plan->channelMask |= uint64_t(1)<<channelId;
      }

      plan->threadPerBlock = std::max<unsigned>(plan->threadPerBlock, head->nThreads);

      // Inline the first kernel
      if (plan->kernelFn == NULL) {
        plan->kernelFn = ncclKerns[funcIndex];
        plan->funcIndex = funcIndex;
      }
    }

    // Profiler
    plan->groupApiEventHandle = head->groupApiEventHandle;

    for (int i=0; i < head->nCleanupQueueElts; i++) {
      ncclIntruQueueEnqueue(&plan->cleanupQueue, ncclIntruQueueDequeue(&planner->collCleanupQueue));
    }

    --nPlanColls;
    ncclIntruQueueDequeue(&planner->collTaskQueue);
    ncclIntruQueueDequeue(&planner->collWorkQueue);

    planner->nTasksColl -= 1;
    ncclIntruQueueEnqueue(&plan->collTaskQueue, head);
    ncclIntruQueueEnqueue(&plan->workQueue, workNode);
    plan->workBytes += workNode->size;
  }

  return ncclSuccess;
}

bool supportsVariableKernelArgs() {
  // Variable-length kernel arguments require HGGC driver 7.1 or later.
  static const bool supported = [] {
    uint version = PCCL_UNDEF_DRIVER_VERSION;
    return ncclHggcDriverVersion(&version) == ncclSuccess &&
           version != PCCL_UNDEF_DRIVER_VERSION &&
           version >= PCCL_HGGC_DRIVER_VERSION(7, 1, 0);
  }();
  return supported;
}

static ncclResult_t finishPlan(ncclComm_t comm, struct ncclKernelPlan* plan) {
  ncclKernelPlanner::WipPlan::Channel* wipChannels = comm->planner.wipPlan.channels;
  size_t workBytes = plan->workBytes;
  size_t batchBytes = plan->nWorkBatches*sizeof(struct ncclDevWorkBatch);

  if (plan->isSymColl) return ncclSuccess;
  plan->threadPerBlock = std::max(plan->threadPerBlock, NCCL_MIN_NTHREADS);

  // Debug: dump the sizes that decide whether we promote to Args mode, and
  // guard against the batch table alone overflowing the fixed kernel-args
  // budget (device-side loadWorkBatchToShmem indexes batches without any
  // bounds check, so a too-large table would silently corrupt following
  // args/work bytes).
  constexpr size_t kMaxKernelArgsBytes = ncclMaxKernelArgsSize();
  VERBOSE(NCCL_COLL,
       "finishPlan sizes: sizeof(pcclDevKernelArgs)=%zu batchBytes=%zu workBytes=%zu "
       "nWorkBatches=%d workArgsBytes=%zu kernelArgsBudget=%zu",
       sizeof(ncclDevKernelArgs), batchBytes, workBytes, plan->nWorkBatches,
       (size_t)comm->workArgsBytes, kMaxKernelArgsBytes);
  if (sizeof(ncclDevKernelArgs) + batchBytes > kMaxKernelArgsBytes) {
    ERROR("finishPlan: sizeof(pcclDevKernelArgs)(%zu) + batchBytes(%zu) = %zu exceeds "
          "the %zu-byte kernel-args budget (nWorkBatches=%d). "
          "Device-side batch indexing would OOB; aborting launch.",
          sizeof(ncclDevKernelArgs), batchBytes,
          sizeof(ncclDevKernelArgs) + batchBytes, kMaxKernelArgsBytes,
          plan->nWorkBatches);
    return ncclInternalError;
  }

  // If we can fit everything into the kernel args we do so.
  if (sizeof(ncclDevKernelArgs) + batchBytes + workBytes <= comm->workArgsBytes) {
    plan->workStorageType = ncclDevWorkStorageTypeArgs;
  }

  plan->kernelArgsSize = sizeof(struct ncclDevKernelArgs) + batchBytes;
  plan->kernelArgsSize += (plan->workStorageType == ncclDevWorkStorageTypeArgs) ? workBytes : 0;
  plan->kernelArgsSize = alignUp(plan->kernelArgsSize, 16);
  if (!supportsVariableKernelArgs()) plan->kernelArgsSize = kMaxKernelArgsBytes;
  plan->kernelArgs = (struct ncclDevKernelArgs*)ncclMemoryStackAlloc(&comm->memScoped, plan->kernelArgsSize, /*align=*/16);
  plan->kernelArgs->comm = comm->devComm;
  plan->kernelArgs->channelMask = plan->channelMask;
  plan->kernelArgs->workStorageType = plan->workStorageType;
  plan->kernelArgs->persistent = plan->persistent;
  INFO(NCCL_COLL, "workStorageType %d, persistent %d", plan->workStorageType, plan->persistent);

  // Put batches into the kernel arguments. The first batch for each channel
  // must be located at batchZero[blockIdx.x]. To achieve this we round robin
  // over the channels in ascending order until they're exhausted.
  uint64_t hasBatchMask = plan->channelMask;
  struct ncclDevWorkBatch* batchPrev[MAXCHANNELS] = {}; // {0...}
  struct ncclDevWorkBatch* batchZero = (struct ncclDevWorkBatch*)(plan->kernelArgs+1);
  int batchIx = 0;
  while (hasBatchMask != 0) {
    uint64_t tmpMask = hasBatchMask; // channels with a batch for this round.
    do {
      int c = popFirstOneBit(&tmpMask);
      if (!ncclIntruQueueEmpty(&wipChannels[c].workBatchQueue)) {
        struct ncclWorkBatchList* batchNode = ncclIntruQueueDequeue(&wipChannels[c].workBatchQueue);
        if (batchPrev[c] != nullptr) {
          batchPrev[c]->nextJump = int(&batchZero[batchIx] - batchPrev[c]);
        }
        batchPrev[c] = &batchZero[batchIx];
        batchZero[batchIx++] = batchNode->batch;
      }
      if (ncclIntruQueueEmpty(&wipChannels[c].workBatchQueue)) {
        hasBatchMask ^= 1ull<<c;
      }
    } while (tmpMask != 0);
  }

  // Merge-sort per-channel proxy-op lists by opCount when merging them into plan->proxyOpQueue
  // Phase 1: scan first op of each channel, store opCount in headIds[c].
  uint64_t headIds[MAXCHANNELS];
  int nHeads = 0;
  int channelUbound = 0;
  for (int c=0; c < MAXCHANNELS; c++) {
    struct ncclProxyOp* op = ncclIntruQueueHead(&wipChannels[c].proxyOpQueue);
    headIds[c] = op ? op->opCount : uint64_t(-1);
    if (op) nHeads += 1;
    if (op) plan->hasProxyOps = true;
    if (op) channelUbound = c+1;
  }
  // Phase 2: Dequeue from planner->channels[c], enqueue in merged order to plan
  while (nHeads != 0) {
    int c = -1;
    uint64_t minId = uint64_t(-1);
    // Find channel with least proxy-op id. We store the heads[c]->opCount in
    // headIds[c] to remove indirect loads from this loop.
    for (int c1=0; c1 < channelUbound; c1++) {
      uint64_t id = headIds[c1];
      id = (id>>1 | id<<63); // Move tag bit to order collectives before p2p's
      if (id < minId) { c = c1; minId = id; }
    }
    struct ncclProxyOp* op = ncclIntruQueueDequeue(&wipChannels[c].proxyOpQueue);
    struct ncclProxyOp* opNext = ncclIntruQueueHead(&wipChannels[c].proxyOpQueue);
    headIds[c] = opNext ? opNext->opCount : uint64_t(-1);
    nHeads -= opNext ? 0 : 1;
    ncclIntruQueueEnqueue(&plan->proxyOpQueue, op);
  }
  return ncclSuccess;
}

PCCL_PARAM(SymOpAccPrecisionInc, "SYM_OP_ACC_PRECISION_INC", 0);
ncclResult_t ncclLaunchPrepare(ncclComm_t comm) {
  ncclResult_t result = ncclSuccess;
  struct ncclKernelPlanner* planner = &comm->planner;
  bool persistent = ncclCudaGraphValid(planner->capturingGraph);
  planner->persistent = persistent;
  planner->uploadKernelSeq = 0;
  int nPlans = 0;
  hggcStream_t launchStream = planner->streams->stream;
  struct ncclKernelPlan* planHead = nullptr;

  if (planner->nTasksColl + planner->nTasksP2p != 0 ||
      !ncclIntruQueueEmpty(&planner->collSymTaskQueue) ||
      !ncclIntruQueueEmpty(&planner->collCeTaskQueue) ||
      planner->nTasksRma != 0) {
    // p2pEpoch and p2pRound persist across plans within one launch (passed by
    // pointer to scheduleP2pTasksToPlan), so after a budget-triggered split the
    // next plan resumes from where we left off.
    int p2pEpoch = 0, p2pRound = 0;
    // All p2p tasks came from Alltoall, so every rank picks the same batch limit.
    bool pureAlltoallGroup = planner->nTasksP2p == planner->nTasksP2pAlltoall;
    // Classify bidirectional traffic once before the plan loop so budget splits keep uniform batching.
    bool bidirectionalGroup = false;
    if (planner->nTasksP2p != 0 && !pureAlltoallGroup && pcclEnableGlobalIcnP2pThroughSwitchOpt(comm)) {
      bool hasSendPeer = false, hasRecvPeer = false;
      for (int r = 0; r < comm->nRanks; r++) {
        if (r == comm->rank) continue;
        if (!ncclIntruQueueEmpty(&planner->peers[r].sendQueue)) hasSendPeer = true;
        if (!ncclIntruQueueEmpty(&planner->peers[r].recvQueue)) hasRecvPeer = true;
        if (hasSendPeer && hasRecvPeer) {
          bidirectionalGroup = true;
          break;
        }
      }
    }
    do {
      struct ncclKernelPlan* plan = ncclMemoryPoolAlloc<struct ncclKernelPlan>(&comm->memPool_ncclKernelPlan, &comm->memPermanent);
      plan->comm = comm;
      plan->reclaimer.fn = reclaimPlan;
      plan->persistent = persistent;
      // finishPlan() promotes ncclDevWorkStorageType[Fifo|Persistent]->Args if the work can fit.
      plan->workStorageType = persistent ? ncclDevWorkStorageTypePersistent
                                         : ncclDevWorkStorageTypeFifo;

      if (planner->nTasksRma != 0) {
        // RMA plans carry no device work, so they bypass finishPlan and the work-FIFO
        // budget; scheduleRmaTasksToPlan drains the planner queues itself.
        NCCLCHECKGOTO(scheduleRmaTasksToPlan(comm, plan), result, failure);
        if (plan->isRma && plan->rmaArgs != nullptr && plan->rmaArgs->nRmaTasks > 0) {
          ncclIntruQueueEnqueue(&planner->planQueue, plan);
          nPlans += 1;
        }
      } else if (!ncclIntruQueueEmpty(&planner->collCeTaskQueue)) {
        struct ncclTaskColl* task = ncclIntruQueueHead(&planner->collCeTaskQueue);
        plan->isCeColl = true;
        plan->ceCollArgs.rootRank = task->root;
        plan->ceCollArgs.nElts = task->count;
        plan->ceCollArgs.eltSize = ncclTypeSize(task->datatype);
        plan->ceCollArgs.datatype = task->datatype;
        // opHost, not opDev: opDev rewrites ncclAvg into PreMulSum/SumPostDiv for the generic
        // kernels, while the CE reduce path implements avg itself by pre-scaling.
        plan->ceCollArgs.redOp = task->opHost;
        plan->ceCollArgs.sendBuff = (uint8_t*)task->sendbuff;
        plan->ceCollArgs.recvBuff = (uint8_t*)task->recvbuff;
        plan->ceCollArgs.func = task->func;
        plan->ceCollArgs.comm = comm->ceColl.symDevComm;
        plan->ceCollArgs.nBlocks = 1;
        plan->ceCollArgs.collApiEventHandle = task->collApiEventHandle;
        plan->ceCollArgs.sendWin = task->sendWin;
        plan->ceCollArgs.recvWin = task->recvWin;

        ncclIntruQueueEnqueue(&planner->planQueue, plan);
        ncclIntruQueueDequeue(&planner->collCeTaskQueue);
        ncclMemoryPoolFree(&comm->memPool_ncclTaskColl, task);
        nPlans += 1;
      } else if (planner->nTasksP2p != 0 && ncclIntruQueueEmpty(&planner->collSymTaskQueue)
                 && !persistent && pcclP2pDmaEligible(comm)) {
        // A DMA-carried p2p batch is its own plan kind, isolated from the
        // generic kernel-arg/budget machinery below, the same way isCeColl
        // is: pcclP2pDmaBuildPlan fills in everything the plan needs
        // (including dequeuing the tasks it consumes) and we enqueue as-is.
        // Any p2p left over (more than pcclP2pDmaOpsPerPeer per peer) stays
        // queued, so the outer do-while keeps building batches.
        // !persistent: the mailbox seq numbers and host CE exchange are
        // captured by value, so a replayed graph would silently reuse stale
        // handshakes -- under capture we fall through to the kernel p2p path.
        NCCLCHECKGOTO(pcclP2pDmaBuildPlan(comm, plan), result, failure);
        ncclIntruQueueEnqueue(&planner->planQueue, plan);
        nPlans += 1;
      } else {
        if (!ncclIntruQueueEmpty(&planner->collSymTaskQueue)) {
          result = ncclSymmetricTaskScheduler(comm, &planner->collSymTaskQueue, plan);
          if (result != ncclSuccess || plan->workBytes == 0) {
            // This plan never reached the queue or acquired a graph reference.
            plan->persistent = false;
            NCCLCHECKIGNORE(reclaimPlan(comm, &plan->reclaimer), result);
            if (result != ncclSuccess) goto failure;
            continue;
          }
        }
        else {
          if (planner->isExtKernel) {
            plan->usingExtKernel = true;
          }

          struct ncclKernelPlanBudget budget;
          budget.inArgsBytes = comm->workArgsBytes - sizeof(struct ncclDevKernelArgs);
          // Non-persistent kernels fill up at most half of our fifo per kernel.
          budget.outArgsBytes = plan->persistent ? (1<<30) : comm->workFifoBytes/2;

          // Collective placement must agree across ranks even when P2P queues differ.
          if (planner->nTasksColl != 0) {
            NCCLCHECKGOTO(scheduleCollTasksToPlan(comm, plan, &budget), result, failure);
          }
          if (planner->nTasksColl == 0 && planner->nTasksP2p != 0) {
            NCCLCHECKGOTO(scheduleP2pTasksToPlan(comm, &p2pEpoch, &p2pRound, pureAlltoallGroup, bidirectionalGroup, plan, &budget), result, failure);
          }
        }

        NCCLCHECKGOTO(finishPlan(comm, plan), result, failure);
        if (plan->workBytes != 0) {
          ncclIntruQueueEnqueue(&planner->planQueue, plan);
          nPlans += 1;
        }
      }
    } while ((planner->nTasksColl + planner->nTasksP2p != 0) ||
             !ncclIntruQueueEmpty(&planner->collSymTaskQueue) ||
             !ncclIntruQueueEmpty(&planner->collCeTaskQueue) ||
             planner->nTasksRma != 0);
  }

  planHead = ncclIntruQueueHead(&planner->planQueue);
  planner->unlaunchedPlansHead = planHead;

  // Nothing enqueued: no kernel to launch and nothing persistent to reclaim.
  if (nPlans == 0) return ncclSuccess;

  // Semantically we want these dependencies for the kernels launched:
  //   1. Launch host task on hostStream.
  //   2. Launch kernel, depends on all of {deviceStream, hostStream, userStream[i]...}
  //   3. {deviceStream, userStream[i]...} depend on kernel.
  // We achieve this by:
  //   1. deviceStream waits on each of userStream[1...]
  //   2. userStream[0] waits on deviceStream
  //   3. host task launch on hostStream
  //   4. userStream[0] waits on hostStream
  //   5. kernel launch on userStream[0]
  //   6. deviceStream waits on userStream[0]
  //   7. userStream[1...] each waits on deviceStream
  // The two-level fan-in fan-out is because ncclStrongStreamWaitStream() requires
  // at least one of the two streams to be strong-stream.

  NCCLCHECKGOTO(ncclStrongStreamAcquire(planner->capturingGraph, &comm->sharedRes->deviceStream), result, failure);

  // Create dependency for device stream on user streams. First from extra user
  // streams to deviceStream. Then deviceStream to first user stream.
  for (struct ncclCudaStreamList* l = planner->streams->next; l != nullptr; l = l->next) {
    NCCLCHECKGOTO(ncclStrongStreamWaitStream(planner->capturingGraph, &comm->sharedRes->deviceStream, l->stream), result, failure);
  }

  NCCLCHECKGOTO(ncclStrongStreamWaitStream(planner->capturingGraph, launchStream, &comm->sharedRes->deviceStream), result, failure);

  // A captured host node retains a plan pointer. Give the graph the entire
  // list before adding any such node, including for mixed Symk/proxy groups.
  if (persistent) {
    // Creation transfers the list to the user object, even if moving it to the graph fails.
    hggcUserObject_t object;
    HGGCCHECKGOTO(hggcUserObjectCreate(&object, planHead, persistentDestructor, 1,
                                       hggcUserObjectNoDestructorSync), result, failure);
    comm->sharedRes->persistentRefs += nPlans;
    comm->localPersistentRefs += nPlans;
    hggcError_t retained = hggcGraphRetainUserObject(planner->capturingGraph.graph, object, 1,
                                                     hggcGraphUserObjectMove);
    if (retained != hggcSuccess) {
      // Releasing the initial reference runs persistentDestructor. Never reclaim the list twice.
      planner->unlaunchedPlansHead = nullptr;
      HGGCCHECKIGNORE(hggcUserObjectRelease(object, 1));
      HGGCCHECK(retained);
    }
  }

  if (persistent || ncclCudaLaunchBlocking || comm->sharedRes->persistentRefs != 0) {
    // We have to launch host tasks to push proxy args. We are careful to only
    // do this if necessary since host tasks impose a high performance cost in HGGC.

    for (struct ncclKernelPlan* plan=planHead; plan != nullptr; plan = plan->next) {
      if (plan->hasProxyOps) {
        NCCLCHECK(ncclStrongStreamAcquire(planner->capturingGraph, &comm->sharedRes->hostStream));
        NCCLCHECK(ncclStrongStreamLaunchHost(planner->capturingGraph, &comm->sharedRes->hostStream, hostStreamPlanCallback, plan));
        plan->isHostCbEnq = true;
        // Make to-be-launched kernels dependent on just-launched host stream tasks.
        NCCLCHECK(ncclStrongStreamWaitStream(planner->capturingGraph, launchStream, &comm->sharedRes->hostStream));
        NCCLCHECK(ncclStrongStreamRelease(planner->capturingGraph, &comm->sharedRes->hostStream));
      }
    }
  }

  return ncclSuccess;

failure:
  // No host task or graph destructor owns these plans yet.
  planner->unlaunchedPlansHead = ncclIntruQueueHead(&planner->planQueue);
  if (persistent) {
    for (struct ncclKernelPlan* plan = planner->unlaunchedPlansHead; plan != nullptr; plan = plan->next)
      plan->persistent = false;
  }
  return result;
}

const char* opInfoFormatStr = "pccl:%s, p:%d, c:%zi, d:%d, r:%d, w:%d, h:%lx, t:%d, b:%p/%p.";
ncclResult_t constructHgtxInfo(struct ncclInfo* info) {
  // hgtxMessage buffer size should be equal or bigger than MAX_HGTX_MSG_LENGTH + ONE_HGTX_MSG_LENGTH(max one op message size).
  if (info->comm->hgtxMessageIndex < MAX_HGTX_MSG_LENGTH) {
    int opHgtxMessageSize = snprintf(
    info->comm->hgtxMessage+info->comm->hgtxMessageIndex, MAX_HGTX_MSG_LENGTH-info->comm->hgtxMessageIndex,
      opInfoFormatStr, info->opName, info->root, info->count, info->datatype, info->comm->rank,
      info->comm->nRanks, info->comm->commHash, info->comm->maxConnType, info->sendbuff, info->recvbuff);
    info->comm->hgtxMessageIndex += opHgtxMessageSize;
    if (opHgtxMessageSize > ONE_HGTX_MSG_LENGTH) {
      WARN("one op's hgtx info size(%d) excced pre defined max message size(%d)", opHgtxMessageSize, ONE_HGTX_MSG_LENGTH);
    }
  }
  return ncclSuccess;
}

static ncclResult_t ncclPlannerSetCapturingGraph(ncclComm_t comm, struct ncclInfo* info) {
  struct ncclKernelPlanner *planner = &comm->planner;
  if (info->stream != planner->streamRecent || planner->streams == nullptr) {
    planner->streamRecent = info->stream;
    struct ncclCudaStreamList* l = planner->streams;
    while (true) {
      if (l == nullptr) { // Got to the end, this must be a new stream.
        struct ncclCudaGraph graph;
        NCCLCHECK(ncclCudaGetCapturingGraph(&graph, info->stream, comm->config.graphUsageMode));
        if (comm->config.graphUsageMode == 0 && ncclCudaGraphValid(graph) &&
            !__atomic_exchange_n(&comm->graphUsageModeWarned, true, __ATOMIC_RELAXED)) {
          WARN("Graph capture detected with graphUsageMode=0. Use graphUsageMode=1 for a single graph "
               "or 2 for multiple graphs or mixed graph and non-graph execution.");
        }
        if (planner->streams != nullptr && !ncclCudaGraphSame(planner->capturingGraph, graph)) {
          ERROR("Streams given to a communicator within a PCCL group must either be all uncaptured or all captured by the same graph.");
          return ncclInvalidUsage;
        }
        planner->capturingGraph = graph; // C++ struct assignment
        // Add stream to list
        l = ncclMemoryStackAlloc<struct ncclCudaStreamList>(&comm->memScoped);
        l->stream = info->stream;
        l->next = planner->streams;
        planner->streams = l;
        break;
      }
      if (l->stream == info->stream)
        break; // Already seen stream.
      l = l->next;
    }
  }
  return ncclSuccess;
}

static ncclResult_t p2pTaskAppend(
    ncclComm_t comm,
    struct ncclInfo* info,
    ncclFunc_t coll, // for alltoall/scatter/gather, extra info needed belong info.
    ncclFunc_t collAPI, // reserved, used for determine net strategy(algo/proto) in net.cc for (coll vs p2p[sendrecv/alltoall/scatter/gather])
    void* buff,
    size_t count,
    ncclDataType_t datatype,
    int peer) {
  struct ncclKernelPlanner *planner = &comm->planner;

  // Determine peer and basic parameters.
  ssize_t nBytes = count * ncclTypeSize(datatype);
  bool isSendNotRecv = coll == ncclFuncSend;

  // Must be in thread local group before tasks can be alloc'd in `comm->memScoped`.
  ncclGroupCommJoin(comm, ncclGroupTaskTypeCollective);
  // Set capturing graph. Called here so that profiler can emit a group API event with this information
  NCCLCHECK(ncclPlannerSetCapturingGraph(comm, info));
  bool isGraphCaptured = ncclCudaGraphValid(planner->capturingGraph);
  NCCLCHECK(ncclProfilerStartGroupApiEvent(info, isGraphCaptured));
  NCCLCHECK(ncclProfilerRecordGroupApiEventState(ncclProfilerGroupStartApiStop));

  NCCLCHECK(ncclProfilerStartP2pApiEvent(info, isGraphCaptured));

  struct ncclTaskP2p* p2p = ncclMemoryPoolAlloc<struct ncclTaskP2p>(&comm->memPool_ncclTaskP2p, &comm->memPermanent);
  p2p->func = coll;
  p2p->collAPI = collAPI;
  p2p->buff = buff;
  p2p->count = count;
  p2p->datatype = datatype;
  p2p->root = peer;
  p2p->bytes = nBytes;
  p2p->eActivationMask = ncclProfilerApiState.eActivationMask;
  p2p->groupApiEventHandle = ncclProfilerApiState.groupApiEventHandle;
  p2p->p2pApiEventHandle = ncclProfilerApiState.p2pApiEventHandle;
  p2p->nChannels = 0;
  ncclIntruQueueEnqueue(
    isSendNotRecv ? &planner->peers[peer].sendQueue : &planner->peers[peer].recvQueue,
    p2p);
  planner->nTasksP2p += 1;
  if (isSendNotRecv) planner->nTasksP2pSend += 1;
  else planner->nTasksP2pRecv += 1;
  if (collAPI == ncclFuncAlltoAll) planner->nTasksP2pAlltoall += 1;

  // Mark channels that need pre-connect
  if (comm->rank != peer) {
    int round = 0;
    while (peer != (isSendNotRecv ? comm->p2pSchedule[round].sendRank
                                  : comm->p2pSchedule[round].recvRank)) {
      round += 1;
    }
    for (int c = 0; c < comm->p2pnChannelsPerPeer; c++) {
      int channelId = pcclP2pChannelId(comm, round, c);
      if (isSendNotRecv) {
        if (comm->channels[channelId].peers[peer]->send[1].connected == 0) {
          comm->channels[channelId].peers[peer]->send[1].p2pOnly = 1;
          comm->connectSend[peer] |= (1UL<<channelId);
          ncclGroupCommPreconnect(comm);
        }
      }
      else {
        if (comm->channels[channelId].peers[peer]->recv[1].connected == 0) {
          comm->channels[channelId].peers[peer]->recv[1].p2pOnly = 1;
          comm->connectRecv[peer] |= (1UL<<channelId);
          ncclGroupCommPreconnect(comm);
        }
      }
    }
  }
  ncclProfilerStopP2pApiEvent();
  // Mark channels that need pre-connect
  return ncclSuccess;
}

static ncclResult_t collTaskAppend(
    ncclComm_t comm,
    struct ncclInfo* info,
    struct ncclDevRedOpFull opDev) {
  struct ncclKernelPlanner *planner = &comm->planner;

  // Must be in thread local group before tasks can be alloc'd in `comm->memScoped`.
  ncclGroupCommJoin(info->comm, ncclGroupTaskTypeCollective);
  // Set capturing graph. Called here so that profiler can emit a group API event with this information
  NCCLCHECK(ncclPlannerSetCapturingGraph(comm, info));
  bool isGraphCaptured = ncclCudaGraphValid(planner->capturingGraph);
  NCCLCHECK(ncclProfilerStartGroupApiEvent(info, isGraphCaptured));
  NCCLCHECK(ncclProfilerRecordGroupApiEventState(ncclProfilerGroupStartApiStop));
  NCCLCHECK(ncclProfilerStartCollApiEvent(info, isGraphCaptured));

  struct ncclTaskColl* t = ncclMemoryPoolAlloc<struct ncclTaskColl>(&comm->memPool_ncclTaskColl, &comm->memPermanent);
  t->func = info->coll;
  t->sendbuff = info->sendbuff;
  t->recvbuff = info->recvbuff;
  t->count = info->count;
  t->root = info->root;
  t->datatype = info->datatype;
  t->opHost = info->op;
  t->opDev = opDev; // C++ struct assignment
  t->nBytes = info->nBytes;
  t->chunkSteps = info->chunkSteps;
  t->sliceSteps = info->sliceSteps;
  t->eActivationMask = ncclProfilerApiState.eActivationMask;
  t->groupApiEventHandle = ncclProfilerApiState.groupApiEventHandle;
  t->collApiEventHandle = ncclProfilerApiState.collApiEventHandle;

  ncclIntruQueueEnqueue(&planner->collTaskQueue, t);
  planner->nTasksColl += 1;

  ncclProfilerStopCollApiEvent();
  return ncclSuccess;
}

static ncclResult_t ceCollTaskAppend(
    ncclComm_t comm,
    struct ncclInfo* info,
    struct ncclDevrWindow* sendWin,
    struct ncclDevrWindow* recvWin,
    struct ncclDevRedOpFull opDev) {
  struct ncclKernelPlanner *planner = &comm->planner;

  // Must be in thread local group before tasks can be alloc'd in `comm->memScoped`.
  ncclGroupCommJoin(info->comm, ncclGroupTaskTypeCollective);
  NCCLCHECK(ncclPlannerSetCapturingGraph(comm, info));
  struct ncclTaskColl* t = ncclMemoryPoolAlloc<struct ncclTaskColl>(&comm->memPool_ncclTaskColl, &comm->memPermanent);

  t->func = info->coll;
  t->sendbuff = info->sendbuff;
  t->recvbuff = info->recvbuff;
  t->count = info->count;
  t->root = info->root;
  t->datatype = info->datatype;
  t->opHost = info->op;
  t->opDev = opDev; // C++ struct assignment
  t->chunkSteps = info->chunkSteps;
  t->sliceSteps = info->sliceSteps;
  t->eActivationMask = __atomic_load_n(&ncclProfilerEventMask, __ATOMIC_RELAXED);
  t->sendWin = sendWin;
  t->recvWin = recvWin;

  ncclIntruQueueEnqueue(&planner->collCeTaskQueue, t);

  return ncclSuccess;
}

static ncclResult_t hostToDevRedOp(
    ncclDevRedOpFull *opFull, ncclRedOp_t op, ncclDataType_t datatype, ncclComm *comm
  ) {
  union {
    int8_t   i8; uint8_t   u8;
    int32_t i32; uint32_t u32;
    int64_t i64; uint64_t u64;
    __half f16; float f32; double f64;
    __ppu_bfloat16 bf16;
    __hg_fp8_storage_t f8;
    void *ptr;
  };
  u64 = 0;
  opFull->scalarArgIsPtr = false;

  switch (int(op)) {
  case ncclSum:  opFull->op = ncclDevSum;  break;
  case ncclProd: opFull->op = ncclDevProd; break;
  case ncclMax:  opFull->op = ncclDevMax;  break;
  case ncclMin:  opFull->op = ncclDevMin;  break;
  case ncclAvg:
    switch ((int)datatype) {
    case ncclInt8:  case ncclInt32:  case ncclInt64:
    case ncclUint8: case ncclUint32: case ncclUint64:
      opFull->op = ncclDevSumPostDiv;
      u64 = comm->nRanks;
      break;
#if defined(__HGGC_FP8_TYPES_EXIST__)
    case ncclFloat8e4m3:
      opFull->op = ncclDevPreMulSum;
      f8 = __hg_cvt_float_to_fp8(float(1.0/comm->nRanks), __HG_SATFINITE, __HG_E4M3);
      break;
    case ncclFloat8e5m2:
      opFull->op = ncclDevPreMulSum;
      f8 = __hg_cvt_float_to_fp8(float(1.0/comm->nRanks), __HG_SATFINITE, __HG_E5M2);
      break;
#endif
    case ncclFloat16:
      opFull->op = ncclDevPreMulSum;
      f16 = __float2half(float(1.0/comm->nRanks));
      break;
    case ncclBfloat16:
      opFull->op = ncclDevPreMulSum;
#if defined(PCCL_HAS_SDK_HEADER_REFACTOR)
      bf16 = __hg_float2bfloat16(float(1.0/comm->nRanks));
#else
      bf16 = __float2bfloat16(float(1.0/comm->nRanks));
#endif
      break;
    case ncclFloat32:
      opFull->op = ncclDevPreMulSum;
      f32 = float(1.0/comm->nRanks);
      break;
    case ncclFloat64:
      opFull->op = ncclDevPreMulSum;
      f64 = 1.0/comm->nRanks;
      break;
    }
    opFull->scalarArgIsPtr = false;
    opFull->scalarArg = u64;
    break;
  default: // user created
    int ix = int(ncclUserRedOpMangle(comm, op)) - int(ncclNumOps);
    ncclUserRedOp *user = &comm->userRedOps[ix];
    if (datatype != user->datatype) {
      ERROR("Data type supplied to user-created pcclRedOp_t does not match type "
           "given to reduction operation");
      return ncclInvalidArgument;
    }
    *opFull = user->opFull;
    break;
  }
  return ncclSuccess;
}

// Converts a one-sided RMA `info` into one or more ncclTaskRma and enqueues them on
// the per-context queues of comm->planner.
static ncclResult_t rmaTaskAppend(ncclComm_t comm, struct ncclInfo* info) {
  struct ncclKernelPlanner* planner = &comm->planner;
  void const* srcBuff = info->sendbuff;

  if (!comm->hostRmaSupport) {
    ERROR("One sided RMA: host RMA is not supported in this communicator.");
    return ncclInvalidArgument;
  }

  int driverVersion;
  HGGCCHECK(hggcDriverGetVersion(&driverVersion));
  if (driverVersion < 12050) {
    ERROR("One-sided RMA requires HGGC driver 12.5 or later (found %d.%d).",
      driverVersion / 1000, (driverVersion % 1000) / 10);
    return ncclInvalidUsage;
  }

  // Check if context is valid (must be 0 for now)
  if (info->ctx != 0) {
    ERROR("Context %d is invalid (must be 0)", info->ctx);
    return ncclInvalidArgument;
  }

  // Check if signal index is valid (must be 0 for now)
  if (info->sigIdx != 0) {
    ERROR("Signal index %d is invalid (must be 0)", info->sigIdx);
    return ncclInvalidArgument;
  }

  // Check if flags is valid
  if (info->flags != 0) {
    ERROR("Flags %u is invalid (must be 0)", info->flags);
    return ncclInvalidArgument;
  }

  // Initialize window pointers - only needed for Put and Signal
  struct ncclDevrWindow* peerWinHost = NULL;
  struct ncclDevrWindow* srcWinHost = NULL;
  size_t srcWinOffset = 0;

  if (info->coll == ncclFuncPutSignal) {
    // Validate peer window with detailed debugging
    if (info->peerWin == NULL) {
      ERROR("ncclPutSignal: peerWin is NULL");
      return ncclInvalidArgument;
    }

    struct ncclWindow_vidmem* peerWinDevHost = NULL;
    NCCLCHECK(ncclShadowPoolToHost(&comm->devrState.shadows, info->peerWin, &peerWinDevHost));
    peerWinHost = (struct ncclDevrWindow*)peerWinDevHost->winHost;
    if (!ncclDevrWinRegEnabled(peerWinHost->winFlags, ncclDevrRegisterRma)) {
      WARN("pcclPutSignal requires a peer window registered for host RMA");
      return ncclInvalidArgument;
    }

    // Validate source buffer and window
    if (srcBuff == NULL) {
      ERROR("ncclPutSignal: srcBuff is NULL");
      return ncclInvalidArgument;
    }
    NCCLCHECK(ncclDevrFindWindow(comm, srcBuff, &srcWinHost));
    if (srcWinHost == NULL || !(srcWinHost->winFlags & NCCL_WIN_COLL_SYMMETRIC)) {
      ERROR("ncclPutSignal: srcWinHost is not in a valid symmetric window");
      return ncclInvalidArgument;
    }
    srcWinOffset = (char*)srcBuff - (char*)srcWinHost->userPtr;

    bool isMultiSegment = ncclDevrWindowIsMultiSegment(srcWinHost) || ncclDevrWindowIsMultiSegment(peerWinHost);
    bool hasSysmemSegment = ncclDevrWindowHasSysmemSegment(srcWinHost) || ncclDevrWindowHasSysmemSegment(peerWinHost);

    if (isMultiSegment) {
      ERROR("ncclPutSignal currently does not support VAs backed by multiple physical cuMem segments");
      return ncclInvalidArgument;
    }
    if (hasSysmemSegment) {
      ERROR("ncclPutSignal currently does not support VAs with host-backed cuMem segments");
      return ncclInvalidArgument;
    }
  }
  else if (info->coll == ncclFuncSignal) {
    // Check if count is valid
    if (info->count != 0) {
      ERROR("ncclSignal: count must be 0");
      return ncclInvalidArgument;
    }
  }
  else if (info->coll == ncclFuncWaitSignal) {
    // Check if signalDescs is valid
    if (info->signalDescs == NULL || info->nDesc <= 0) {
      ERROR("ncclWaitSignal: invalid arguments");
      return ncclInvalidArgument;
    }
    // Validate each descriptor
    for (int i = 0; i < info->nDesc; i++) {
      if (info->signalDescs[i].opCnt <= 0) {
        ERROR("ncclWaitSignal: descriptor %d has invalid opCnt %d", i, info->signalDescs[i].opCnt);
        return ncclInvalidArgument;
      }
      if (info->signalDescs[i].sigIdx != 0) {
        ERROR("ncclWaitSignal: descriptor %d has invalid sigIdx %d (must be 0)", i, info->signalDescs[i].sigIdx);
        return ncclInvalidArgument;
      }
      if (info->signalDescs[i].ctx != 0) {
        ERROR("ncclWaitSignal: descriptor %d has invalid context %d (must be 0)",
             i, info->signalDescs[i].ctx);
        return ncclInvalidArgument;
      }
      if (info->signalDescs[i].peer < 0 || info->signalDescs[i].peer >= comm->nRanks) {
        ERROR("pcclWaitSignal: descriptor %d has invalid peer %d (must be in [0, %d))", i, info->signalDescs[i].peer,
             comm->nRanks);
        return ncclInvalidArgument;
      }
    }
  }

  // pcclSignal / pcclWaitSignal take no window, so they cannot trigger the collective RMA init that
  // runs at the first window registration. Initializing here for a subset of ranks would deadlock,
  // so instead require the user to register a symmetric window first.
  if ((info->coll == ncclFuncSignal || info->coll == ncclFuncWaitSignal) && !ncclRmaInitialized(comm)) {
    ERROR("pcclSignal/pcclWaitSignal called before RMA is initialized. Register a symmetric window first "
         "and complete the registration group before issuing RMA operations.");
    return ncclInvalidUsage;
  }

  // Must be in thread local group before tasks can be alloc'd in `comm->memScoped`.
  ncclGroupCommJoin(info->comm, ncclGroupTaskTypeCollective);
  NCCLCHECK(ncclPlannerSetCapturingGraph(comm, info));
  if (ncclCudaGraphValid(planner->capturingGraph) && !ncclDevrIsOneLsaTeam(comm)) {
    WARN("One sided RMA: graph capture requires a single LSA team");
    return ncclInvalidUsage;
  }

  // Handle WaitSignal separately
  if (info->coll == ncclFuncWaitSignal) {
    struct ncclTaskRma* t = ncclMemoryPoolAlloc<struct ncclTaskRma>(&comm->memPool_ncclTaskRma, &comm->memPermanent);

    t->func = ncclFuncWaitSignal;
    t->ctx = 0;
    t->count = 0;
    t->bytes = 0;
    t->srcBuff = NULL;
    t->srcWinOffset = 0;
    t->srcWinHost = NULL;
    t->peer = 0;
    t->peerWinOffset = 0;
    t->peerWinHost = NULL;
    t->signalMode = NCCL_SIGNAL;

    // Convert descriptors to peers and nsignals arrays
    t->npeers = info->nDesc;
    t->peers = ncclMemoryStackAlloc<int>(&comm->memScoped, info->nDesc);
    t->nsignals = ncclMemoryStackAlloc<int>(&comm->memScoped, info->nDesc);

    for (int i = 0; i < info->nDesc; i++) {
      t->peers[i] = info->signalDescs[i].peer;
      t->nsignals[i] = info->signalDescs[i].opCnt;
    }

    t->eActivationMask = __atomic_load_n(&ncclProfilerEventMask, __ATOMIC_RELAXED);
    planner->nTasksRma++;
    ncclIntruQueueEnqueue(&planner->rmaTaskQueues[t->ctx], t);

  } else if (info->coll == ncclFuncPutSignal || info->coll == ncclFuncSignal) {

    // Calculate total bytes for the operation
    size_t totalBytes = info->count * ncclTypeSize(info->datatype);

    // Define 1GB chunk size for splitting large put operations
    const size_t chunkSize = 1ULL << 30; // 1GB = 1073741824 bytes

    // Determine if we need to split the operation
    int numChunks = 1;
    if (info->coll == ncclFuncPutSignal && totalBytes > chunkSize) {
      numChunks = (totalBytes + chunkSize - 1) / chunkSize;
    }

    // Create tasks for each chunk
    for (int chunkIdx = 0; chunkIdx < numChunks; chunkIdx++) {
      struct ncclTaskRma* t = ncclMemoryPoolAlloc<struct ncclTaskRma>(&comm->memPool_ncclTaskRma, &comm->memPermanent);

      // Calculate chunk-specific size and offsets
      size_t chunkBytes = (chunkIdx == numChunks - 1)
                          ? (totalBytes - chunkIdx * chunkSize)
                          : chunkSize;

      size_t chunkOffset = chunkIdx * chunkSize;

      t->func = info->coll;
      t->srcBuff = (const char*)srcBuff + chunkOffset;
      t->srcWinOffset = srcWinOffset + chunkOffset;
      t->srcWinHost = srcWinHost;
      t->count = chunkBytes / ncclTypeSize(info->datatype);
      t->datatype = info->datatype;
      t->bytes = chunkBytes;
      t->ctx = info->ctx;
      t->peer = info->root;
      t->peerWinOffset = info->peerWinOffset + chunkOffset;
      t->peerWinHost = peerWinHost;

      // Signal handling: only the last chunk gets the signal
      bool isLastChunk = (chunkIdx == numChunks - 1);
      if (isLastChunk) {
        t->signalMode = NCCL_SIGNAL;
      } else {
        // Earlier chunks: no signal
        t->signalMode = NCCL_SIGNAL_NONE;
      }
      t->peers = NULL;
      t->nsignals = NULL;
      t->npeers = 0;

      t->eActivationMask = __atomic_load_n(&ncclProfilerEventMask, __ATOMIC_RELAXED);

      planner->nTasksRma++;
      // Enqueue the task into the appropriate context queue
      ncclIntruQueueEnqueue(&planner->rmaTaskQueues[t->ctx], t);
    }
  }

  return ncclSuccess;
}

// Converts `info` to a task and adds it to `comm->planner`. The exception is with
// single rank communicators, collectives are issued as `ncclMemcpyAsync`s and
// thus don't need a task.
static ncclResult_t taskAppend(ncclComm_t comm, struct ncclInfo* info) {
  ncclFunc_t collAPI = info->coll;

  if (info->coll == ncclFuncSend || info->coll == ncclFuncRecv) { //p2p stored separately
    NCCLCHECK(p2pTaskAppend(comm, info, info->coll, collAPI, (void*)info->recvbuff, info->count, info->datatype, info->root));
  } else if (info->coll == ncclFuncPutSignal || info->coll == ncclFuncSignal || info->coll == ncclFuncWaitSignal) {
    NCCLCHECK(rmaTaskAppend(comm, info));
  } else {
    if (info->datatype == ncclFloat8e4m3 || info->datatype == ncclFloat8e5m2) {
      if (ncclHggcCompCap() < 89 && info->coll != ncclFuncAllGather && info->coll != ncclFuncBroadcast && info->coll != ncclFuncAlltoAll && info->coll != ncclFuncScatter && info->coll != ncclFuncGather) {
        WARN("FP8 reduction support begins with sm89 capable devices.");
        return ncclInvalidArgument;
      }
    }

    // Copy reduction op state from op handle into info struct here since the
    // op handle may be destroyed before ncclGroupEnd().
    struct ncclDevRedOpFull opDev = {};
    NCCLCHECK(hostToDevRedOp(&opDev, info->op, info->datatype, comm));

#ifndef KERNEL_LOOPBACK
    if (info->comm->nRanks == 1) {
      struct pcclHgtxInfo hgtxKernelInfo = pcclHgtxInfo(comm->hgtxMessage);
      if (info->count != 0) {
        NCCLCHECK(ncclLaunchOneRank(info->recvbuff, info->sendbuff, info->count, opDev, info->datatype, info->stream));
      }
      NCCLCHECK(ncclLaunchReset(info->comm));
      return ncclSuccess;
    }
#endif

    struct ncclDevrWindow* sendWin = nullptr;
    struct ncclDevrWindow* recvWin = nullptr;
    ncclDevrFindWindow(comm, info->sendbuff, &sendWin);
    ncclDevrFindWindow(comm, info->recvbuff, &recvWin);
    // Join first: it resets the planner and opens the scope used by stream tracking.
    // Capture state is needed before selecting the default kernel/CE path.
    ncclGroupCommJoin(comm, ncclGroupTaskTypeCollective);
    NCCLCHECK(ncclPlannerSetCapturingGraph(comm, info));
    // Empty ranks still participate in GROUP launch barriers and stream tracking.
    if (info->count == 0) return ncclSuccess;
    // Prefer explicit ZERO policy, then eligible large AllGather CE tasks.
    ncclSymRegType_t winRegType;
    NCCLCHECK(ncclGetSymRegType(sendWin, recvWin, &winRegType));
    bool ceAvailable = ncclCeAvailable(comm, info->coll, info->op, info->datatype, info->count, winRegType, info->recvbuff);
    bool hasSysmemSegment = ncclDevrWindowHasSysmemSegment(sendWin) || ncclDevrWindowHasSysmemSegment(recvWin);

    // AllGather count is normalized to bytes. In-place input is this rank's
    // output slice, not necessarily the start of the receive buffer.
    bool inPlace = info->coll == ncclFuncAllGather &&
                   info->sendbuff == (char*)info->recvbuff + comm->rank * info->count;
    if (pcclCeShouldUseCollective(comm, info->coll, info->count, ceAvailable, hasSysmemSegment, inPlace)) {
      NCCLCHECK(ceCollTaskAppend(comm, info, sendWin, recvWin, opDev));
    } else {
      if (info->coll == ncclFuncAlltoAll) {
        for (int r=0; r<comm->nRanks; r++) {
          NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncSend, collAPI, (void*)((char*)info->sendbuff+r*info->count*ncclTypeSize(info->datatype)), info->count, info->datatype, r));
          NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncRecv, collAPI, (void*)((char*)info->recvbuff+r*info->count*ncclTypeSize(info->datatype)), info->count, info->datatype, r));
        }
      } else if (info->coll == ncclFuncGather){
        size_t offset = 0;
        NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncSend, collAPI, (void*)info->sendbuff, info->count, info->datatype, info->root));
        if (comm->rank == info->root) {
          for (int r=0; r<comm->nRanks; r++) {
            void* buff = (void*)((char*)info->recvbuff + offset);
            NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncRecv, collAPI, buff, info->count, info->datatype, r));
            offset += info->count * ncclTypeSize(info->datatype);
          }
        }
      } else if (info->coll == ncclFuncScatter) {
        size_t offset = 0;
        if (comm->rank == info->root) {
          for (int r = 0; r < comm->nRanks; r++) {
            void* buff = (void*)((char*)info->sendbuff + offset);
            NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncSend, collAPI, buff, info->count, info->datatype, r));
            offset += info->count * ncclTypeSize(info->datatype);
          }
        }
        NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncRecv, collAPI, (void*)info->recvbuff, info->count, info->datatype, info->root));
      } else {
        NCCLCHECK(collTaskAppend(comm, info, opDev));
      }
    }
  }

  return ncclSuccess;
}

ncclResult_t ncclEnqueueCheck(struct ncclInfo* info) {
  if (info->comm && info->comm->revokedFlag) {
    ERROR("%s: communicator was revoked", info->opName);
    return ncclGroupErrCheck(ncclInvalidUsage);
  }
  NCCLCHECK(ncclGroupStartInternal());
  ncclResult_t ret = ncclSuccess;
  int savedDev = -1;
  // Check arguments
  NCCLCHECK(PtrCheck(info->comm, info->opName, "comm"));
  // Check whether communicator is ready to communicate
  NCCLCHECKGOTO(ncclCommEnsureReady(info->comm), ret, fail);
  if (info->comm->checkPointers) {
    HGGCCHECKGOTO(hggcGetDevice(&savedDev), ret, fail);
    HGGCCHECKGOTO(hggcSetDevice(info->comm->hggcDev), ret, fail);
  }
  // assign info init elems.
  info->nChannels = 0;
  NCCLCHECKGOTO(ArgsCheck(info), ret, fail);

  if (pcclCeUsesOkiRings(info->comm)) {
    NCCLCHECKGOTO(pcclCeHintMemcpyStream(info->stream, 0), ret, fail);
  }

  INFO(NCCL_COLL,"%s: opCount %lx sendbuff %p recvbuff %p count %zi datatype %d op %d root %d comm %p [nranks=%d] stream %p rank %d",
      info->opName, info->comm->opCount, info->sendbuff, info->recvbuff, info->count,
      info->datatype, info->op, info->root, info->comm, info->comm->nRanks, info->stream, info->comm->rank);
  NCCLCHECKGOTO(constructHgtxInfo(info), ret, fail);

  NCCLCHECKGOTO(taskAppend(info->comm, info), ret, fail);

exit:
  if (savedDev != -1) HGGCCHECK(hggcSetDevice(savedDev));
  ncclGroupErrCheck(ret);
  NCCLCHECK(ncclGroupEndInternal());
  /* if depth is 1, ncclGroupEndInternal() will trigger group ops. The state can change
   * so we have to check state here. */
  if (info->comm && !info->comm->config.blocking) { NCCLCHECK(pcclCommGetAsyncError(info->comm, &ret)); };
  return ret;
fail:
  if (info->comm && !info->comm->config.blocking) (void) ncclCommSetAsyncError(info->comm, ret);
  goto exit;
}

static size_t ncclTaskCollTrafficBytes(const ncclTaskColl* task) {
  // nBytes already includes the rank multiplier for AllGather/ReduceScatter.
  return task->func == ncclFuncAllReduce ?
      task->nBytes + std::min(task->nBytes, SIZE_MAX-task->nBytes) : task->nBytes;
}

static int ncclTaskCollFnOpTy(const ncclTaskColl* task) {
  return (task->func*ncclNumDevRedOps + task->opDev.op)*ncclNumTypes + task->datatype;
}

// Scan traffic buckets from largest to smallest, keeping (function, op, datatype) groups in first-seen order.
// Within each group, schedule tasks from smaller traffic buckets first.
// Rebuild the execution queue BEFORE registration creates its matching work
// and cleanup queues. Only rank-invariant collective metadata is a sort key;
// roots and reduction scalars remain attached to the original task.
static void sortCollTasksByTrafficAndType(ncclIntruQueue<ncclTaskColl, &ncclTaskColl::next>* queue) {
  constexpr int unitLog2 = 10, maxLog2 = 30, bitsPerPow2 = 2;
  constexpr int sizeBinCount = 1 + (maxLog2-unitLog2)*(1<<bitsPerPow2);
  ncclTaskColl* sizeBins[sizeBinCount] = {};
  while (!ncclIntruQueueEmpty(queue)) {
    ncclTaskColl* task = ncclIntruQueueDequeue(queue);
    int bin = u32fpEncode(std::min(size_t(1)<<maxLog2, ncclTaskCollTrafficBytes(task))>>unitLog2,
        bitsPerPow2);
    task->next = sizeBins[bin];
    sizeBins[bin] = task;
  }

  constexpr int fnOpTyBinCount = NCCL_NUM_FUNCTIONS*ncclNumDevRedOps*ncclNumTypes;
  ncclTaskColl* tasksByFnOpTy[fnOpTyBinCount] = {};
  int fnOpTyIndices[fnOpTyBinCount];
  int fnOpTyCount = 0;
  for (int bin = sizeBinCount-1; bin >= 0; --bin) {
    for (ncclTaskColl* task = sizeBins[bin]; task != nullptr;) {
      ncclTaskColl* next = task->next;
      int index = ncclTaskCollFnOpTy(task);
      if (tasksByFnOpTy[index] == nullptr) fnOpTyIndices[fnOpTyCount++] = index;
      task->next = tasksByFnOpTy[index];
      tasksByFnOpTy[index] = task;
      task = next;
    }
  }
  for (int cursor = 0; cursor < fnOpTyCount; ++cursor) {
    for (ncclTaskColl* task = tasksByFnOpTy[fnOpTyIndices[cursor]]; task != nullptr;) {
      ncclTaskColl* next = task->next;
      ncclIntruQueueEnqueue(queue, task);
      task = next;
    }
  }
}

static ncclResult_t tuneCollTask(ncclComm_t comm, ncclTaskColl* task, ncclSimInfo_t* simInfo) {
  NCCLCHECK(getAlgoInfo(comm, task, simInfo));
  if (task->nThreads <= 0 || task->nThreads % WARP_SIZE != 0 || task->nThreads / WARP_SIZE >= 256) {
    ERROR("Cannot encode collective nThreads=%d as 1-255 whole warps of %d threads", task->nThreads, WARP_SIZE);
    return ncclInternalError;
  }
  return ncclSuccess;
}

// Called once per ncclGroup to organize the user submitted tasks in
// comm->planner so that they can be peeled off into plans.
ncclResult_t ncclPrepareTasks(ncclComm_t comm, bool* algoNeedConnect, bool* needConnect, ncclSimInfo_t* simInfo) {
  struct ncclKernelPlanner* planner = &comm->planner;
  planner->persistent = ncclCudaGraphValid(planner->capturingGraph);
  ncclTaskColl* task = ncclIntruQueueHead(&planner->collTaskQueue);
  planner->isExtKernel = false;

  // Symmetric kernel path
  if (comm->symmetricSupport) {
    struct ncclTaskColl* remainTasksHead = nullptr;
    NCCLCHECK(ncclMakeSymmetricTaskList(comm, &planner->collTaskQueue, &planner->collSymTaskQueue, &remainTasksHead));
    // Re-enqueue non-symk-eligible tasks back into collTaskQueue
    while (remainTasksHead != nullptr) {
      struct ncclTaskColl* next = remainTasksHead->next;
      remainTasksHead->next = nullptr;
      ncclIntruQueueEnqueue(&planner->collTaskQueue, remainTasksHead);
      remainTasksHead = next;
    }
  }

  // If all tasks went to symk path, nothing left for standard scheduling
  if (planner->nTasksColl == 0) return ncclSuccess;

  task = ncclIntruQueueHead(&planner->collTaskQueue);

  if (planner->nTasksColl == 1 && planner->nTasksP2p == 0) {
    if (comm->extKernel != NULL && !simInfo &&
        task->func >= 0 && task->func < NCCL_NUM_FUNCTIONS_WITH_P2P && !comm->tuningContext.forced[task->func]) {
      struct pcclExtTaskColl extTask;
      pcclTaskCollToExtTaskColl(task, &extTask);
      NCCLCHECK(comm->extKernel->kernelPluginAvailCheck(&extTask, comm->extKernelPluginWorkspace.extKernelPluginParams, &task->isExtKernel));
    }
    if (!task->isExtKernel) {
      NCCLCHECK(tuneCollTask(comm, task, simInfo));
      if (comm->runtimeConn && comm->initAlgoChannels[task->algorithm] == false) {
        comm->initAlgoChannels[task->algorithm] = true;
        algoNeedConnect[task->algorithm] = true;
        *needConnect = true;
      }
    } else {
      if (task->eActivationMask) {
        static bool profilerKernelPluginLogged = false;
        if (!__atomic_exchange_n(&profilerKernelPluginLogged, true, __ATOMIC_RELAXED)) {
          INFO(NCCL_PROFILE, "Profiler is not supported for kernel plugin; skipping.");
        }
        task->eActivationMask = 0;
      }
      if (simInfo) {
        WARN("pcclGroupSimulateEnd() is not currently supported for kernel plugin.");
      }
    }
    planner->isExtKernel = task->isExtKernel;
    return ncclSuccess;
  }

  // Tune the ordinary queue before sorting so plugins and simulation observe the same order.
  while(task) {
    NCCLCHECK(tuneCollTask(comm, task, simInfo));
    task = task->next;
  }
  if (planner->nTasksColl > 1) sortCollTasksByTrafficAndType(&planner->collTaskQueue);

  task = ncclIntruQueueHead(&planner->collTaskQueue);
  while(task) {
    if (comm->runtimeConn && comm->initAlgoChannels[task->algorithm] == false) {
      comm->initAlgoChannels[task->algorithm] = true;
      algoNeedConnect[task->algorithm] = true;
      *needConnect = true;
    }
    task = task->next;
  }
  return ncclSuccess;
}

NCCL_API(ncclResult_t, pcclRedOpCreatePreMulSum, ncclRedOp_t *op, void *scalar, ncclDataType_t datatype, ncclScalarResidence_t residence, ncclComm_t comm);
ncclResult_t pcclRedOpCreatePreMulSum(ncclRedOp_t *op, void *scalar, ncclDataType_t datatype, ncclScalarResidence_t residence, ncclComm_t comm) {
  INFO_CALL("PCCL API: pcclRedOpCreatePreMulSum(op=%d, scalar=%p, datatype=%d, residence=%d, comm=%p)", *op, scalar, datatype, residence, comm);

  NCCLCHECK(CommCheck(comm, "pcclRedOpCreatePreMulSum", "comm"));
  /* join init thread before creating PreMulSum op. */
  NCCLCHECK(ncclCommEnsureReady(comm));

  if (comm->userRedOpFreeHead == comm->userRedOpCapacity) {
    // double capacity and resize
    int cap = 2*comm->userRedOpCapacity;
    if (cap < 4) cap = 4;
    ncclUserRedOp *ops = new ncclUserRedOp[cap];
    if (comm->userRedOpCapacity > 0)
      std::memcpy(ops, comm->userRedOps, comm->userRedOpCapacity*sizeof(ncclUserRedOp));
    for(int ix=comm->userRedOpCapacity; ix < cap; ix++)
      ops[ix].freeNext = ix + 1;
    delete[] comm->userRedOps;
    comm->userRedOps = ops;
    comm->userRedOpCapacity = cap;
  }
  // pop from free list
  int ix = comm->userRedOpFreeHead;
  ncclUserRedOp *user = &comm->userRedOps[ix];
  comm->userRedOpFreeHead = user->freeNext;

  user->freeNext = -1; // allocated
  user->datatype = datatype;
  user->opFull.op = ncclDevPreMulSum;
  if (residence == ncclScalarHostImmediate) {
    int size = ncclTypeSize(datatype);
    if (size < 1) return ncclInternalError;
    user->opFull.scalarArgIsPtr = false;
    std::memcpy(&user->opFull.scalarArg, scalar, size);
  } else {
    user->opFull.scalarArgIsPtr = true;
    user->opFull.scalarArg = reinterpret_cast<uint64_t>(scalar);
  }
  *op = ncclRedOp_t(int(ncclNumOps) + ix);
  *op = ncclUserRedOpMangle(comm, *op);

  return ncclSuccess;
}

NCCL_API(ncclResult_t, pcclRedOpDestroy, ncclRedOp_t op, ncclComm_t comm);
ncclResult_t pcclRedOpDestroy(ncclRedOp_t op, ncclComm_t comm) {
  INFO_CALL("PCCL API: pcclRedOpDestroy(op=%d, comm=%p)", op, comm);

  if (0 <= int(op) && int(op) < int(ncclNumOps)) {
    ERROR("pcclRedOpDestroy : operator is a PCCL builtin.");
    return ncclInvalidArgument;
  }
  // int(ncclMaxRedOp) < int(op) will always be false due to the sizes of
  // the datatypes involved, and that's by design.  We keep the check though
  // just as a reminder.
  // coverity[result_independent_of_operands]
  if (int(op) < 0 || int(ncclMaxRedOp) < int(op)) {
    ERROR("pcclRedOpDestroy :  operator is garbage.");
    return ncclInvalidArgument;
  }
  if (comm == NULL) {
    ERROR("pcclRedOpDestroy : invalid communicator passed.");
    return ncclInvalidArgument;
  }

  int ix = int(ncclUserRedOpMangle(comm, op)) - int(ncclNumOps);
  if (comm->userRedOpCapacity <= ix || comm->userRedOps[ix].freeNext != -1) {
    ERROR("pcclRedOpDestroy : operator unknown to this communicator.");
    return ncclInvalidArgument;
  }
  // push to free list
  comm->userRedOps[ix].freeNext = comm->userRedOpFreeHead;
  comm->userRedOpFreeHead = ix;

  return ncclSuccess;
}
