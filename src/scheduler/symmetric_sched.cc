/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/
// symmetric_sched.cc: Multi-task symmetric kernel scheduling.

#include "scheduler.h"
#include "sym_kernels.h"
#include "check_items.h"
#include "dev_runtime.h"
#include "comm.h"
#include "core.h"
#include "param.h"
#include "bitops.h"
#include "profiler.h"
#include "allocator.h"
#include "transport.h"
#include <cstring>

#include <hggc_fp16.h>

NCCL_PARAM(SymNoWinEnable, "SYM_NOWIN_ENABLE", 0);

extern int64_t pcclParamSymOpAccPrecisionInc();

////////////////////////////////////////////////////////////////////////////////
// Helper: Convert ncclRedOp_t to the reduction op used by symmetric kernels

static ncclDevRedOp_t symkRedOp(ncclRedOp_t redOp, ncclDevRedOp_t devRedOp) {
  if (redOp == ncclAvg) {
    return ncclDevSumPostDiv;
  }
  return devRedOp;
}

////////////////////////////////////////////////////////////////////////////////
// Helper: Convert collective task to symmetric task format.
// Adjusts the scalar argument for SumPostDiv (average) operations.

static void convertCollTaskToSymmetricTask(struct pcclComm* comm, struct ncclTaskColl* task) {
  task->opDev.op = symkRedOp(task->opHost, task->opDev.op);
  if (task->opDev.op == ncclDevSumPostDiv) {
    union {
      __half f16;
      float f32;
      uint64_t u64;
      void *ptr;
    };
    u64 = 0;
    switch (task->datatype) {
      // 16-bit floats use float accumulator
      case ncclFloat16:
      case ncclBfloat16:
        f32 = float(1.0/comm->nRanks);
        task->opDev.scalarArg = u64;
        return;
      case ncclFloat8e4m3:
      case ncclFloat8e5m2:
        f16 = __float2half(float(1.0/comm->nRanks));
        task->opDev.scalarArg = u64;
        return;
      default:
        break;
    }
  }
}

////////////////////////////////////////////////////////////////////////////////
// ncclMakeSymmetricTaskList: Classify tasks into symmetric-eligible and remaining.

ncclResult_t ncclMakeSymmetricTaskList(
    struct pcclComm* comm,
    struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next>* collTaskQueue,
    struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next>* symTaskQueue,
    struct ncclTaskColl** remainTasksHead
  ) {
  ncclResult_t ret = ncclSuccess;
  int fnOpTySymCount = 0;
  struct ncclTaskColl* tasksSymByFnOpTy[ncclNumFuncs * ncclNumDevRedOps * ncclNumTypes * ncclNumSymRegTypes];
  int fnOpTySymIndices[ncclNumFuncs * ncclNumDevRedOps * ncclNumTypes * ncclNumSymRegTypes];
  struct ncclKernelPlanner* planner = &comm->planner;
  struct ncclTaskColl* remainTasksTail = nullptr;
  bool foundSymm = false;
  // Fixed-size drivers select and submit one task per launch.
  const bool singleOnly = !ncclSupportsVariableKernelArgs();

  memset(tasksSymByFnOpTy, 0, sizeof(tasksSymByFnOpTy));
  *remainTasksHead = nullptr;

  // Keep the ordinary queue intact if the budget cannot fit one Symk work.
  if (comm->workArgsBytes < pcclSymkDevWorkArgs::calcArgsSize(MAXCHANNELS, 1)) return ncclSuccess;

  if (!ncclIntruQueueEmpty(collTaskQueue)) {
    NCCLCHECK(ncclDevrInitOnce(comm));
  }

  // Dequeue all tasks from collTaskQueue and classify them
  while (!ncclIntruQueueEmpty(collTaskQueue)) {
    struct ncclTaskColl* task = ncclIntruQueueDequeue(collTaskQueue);
    ncclDevRedOp_t symkOp = symkRedOp(task->opHost, task->opDev.op);
    bool symAvailable = ncclSymkAvailable(comm, task->func, symkOp, task->datatype, task->count);

    if (symAvailable) {
      NCCLCHECK(ncclDevrFindWindow(comm, task->sendbuff, &task->sendWin));
      NCCLCHECK(ncclDevrFindWindow(comm, task->recvbuff, &task->recvWin));
      NCCLCHECK(ncclGetSymRegType(task->sendWin, task->recvWin, &task->winRegType));
      // LSA kernels cannot dereference sysmem segments.
      symAvailable = !ncclDevrWindowHasSysmemSegment(task->sendWin) &&
                     !ncclDevrWindowHasSysmemSegment(task->recvWin);
    }

    if (symAvailable) {
      int index = (((int)task->func * ncclNumDevRedOps + symkOp) * ncclNumTypes + (int)task->datatype) * ncclNumSymRegTypes + (int)task->winRegType;
      if (tasksSymByFnOpTy[index] == nullptr) fnOpTySymIndices[fnOpTySymCount++] = index;
      task->next = tasksSymByFnOpTy[index];
      tasksSymByFnOpTy[index] = task;
      planner->nTasksColl--;
      foundSymm = true;
    } else {
      task->next = nullptr;
      if (*remainTasksHead) {
        remainTasksTail->next = task;
        remainTasksTail = task;
      } else {
        *remainTasksHead = remainTasksTail = task;
      }
    }
  }
  if (!foundSymm) goto exit;

  for (int cursor = 0; cursor < fnOpTySymCount; cursor++) {
    struct ncclTaskColl* task = tasksSymByFnOpTy[fnOpTySymIndices[cursor]];
    while (task != nullptr) {
      ncclSymkKernelId kernelId = ncclSymkKernelId_Count;
      int nChannels = MAXCHANNELS;
      int nWarps = 0;
      int nWorks = 0;
      float estTimeUs = 1.e18f;
      size_t countTotal = 0, countMax = 0;
      struct ncclTaskColl* headTask = task;
      size_t cellCount = NCCL_SYM_KERNEL_CELL_SIZE / ncclTypeSize(headTask->datatype);
      bool forced = false;
      ncclDevRedOp_t symkOp = symkRedOp(task->opHost, task->opDev.op);

      while (task != nullptr) {
        size_t count;
        nWorks++;
        count = alignUp(task->count, cellCount);
        countTotal += count;
        if (count > countMax) countMax = count;
        bool overflow = pcclSymkDevWorkArgs::calcArgsSize(MAXCHANNELS, nWorks + 1) > comm->workArgsBytes;
        // Empty tasks have no cells to share with a multi-work channel range.
        if (singleOnly || overflow || task->count == 0 || task->next == nullptr || task->next->count == 0) {
          task->isSymLast = 1;
          break;
        }
        task = task->next;
      }

      NCCLCHECK(ncclSymkPickKernel(comm, headTask->func, symkOp, headTask->datatype,
                                   countTotal, countMax, nWorks, headTask->winRegType,
                                   &estTimeUs, &kernelId, &nChannels, &nWarps, &forced));
      task = headTask;
      bool isLLKernel = (1u << (int)kernelId) & ncclSymkLLKernelMask();
      bool needFallback = false;

      // Fallback logic for symmetric LL kernels:
      // - If both src and dst are registered, we don't fall back if a symmetric kernel is available.
      // - Otherwise, we have to fall back to a legacy kernel if running the selected symmetric LL
      //   kernel is not possible (if the buffers are not registered and we manage multiple GPUs
      //   in a single process, i.e. intraRanks > 1).
      // - If the user forced a symmetric kernel via PCCL_SYM_KERNEL or requested preference for
      //   using symmetric kernels even without symmetric buffers via NCCL_SYM_NOWIN_ENABLE, we
      //   respect that.
      if (headTask->winRegType == ncclSymSendRegRecvReg || headTask->algorithm == NCCL_ALGO_UNDEF) {
        needFallback = false;
      } else if (isLLKernel) {
        needFallback = comm->intraRanks > 1 && headTask->winRegType == ncclSymSendNonregRecvNonreg;
        if (!needFallback && !forced) {
          needFallback = !ncclParamSymNoWinEnable() && headTask->winRegType == ncclSymSendNonregRecvNonreg;
        }
      }

      if (kernelId == ncclSymkKernelId_Count || needFallback) {
        // Cannot find appropriate symmetric kernel; fallback to legacy
        while (task != nullptr) {
          struct ncclTaskColl* next = task->next;
          int isSymLast = task->isSymLast;
          task->next = nullptr;
          if (*remainTasksHead) {
            remainTasksTail->next = task;
            remainTasksTail = task;
          } else {
            *remainTasksHead = remainTasksTail = task;
          }
          planner->nTasksColl++;
          task = next;
          if (isSymLast) break;
        }
        continue;
      }

      // Initialize symmetric objects for LL kernels without registered buffers
      if (isLLKernel && headTask->winRegType == ncclSymSendNonregRecvNonreg) {
        NCCLCHECK(ncclSymkInitOnce(comm));
      }

      // Set all symmetric tasks in this group to the selected kernel
      while (task != nullptr) {
        struct ncclTaskColl* next = task->next;
        int isSymLast = task->isSymLast;
        task->devFuncId = (uint32_t)kernelId;
        task->nMaxChannels = nChannels;
        task->nWarps = nWarps;
        convertCollTaskToSymmetricTask(comm, task);
        ncclIntruQueueEnqueue(symTaskQueue, task);
        task = next;
        if (isSymLast) break;
      }
    }
  }

exit:
  return ret;
}

ncclResult_t ncclSymmetricTaskScheduler(
    struct pcclComm* comm,
    struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next>* symTaskQueue,
    struct ncclKernelPlan* plan
  ) {
  struct ncclTaskColl* headTask = ncclIntruQueueHead(symTaskQueue);
  uint32_t devFuncId = headTask->devFuncId;
  struct ncclTaskColl* task = nullptr;
  ssize_t totalCount = 0;
  ssize_t logCount = 0;
  ssize_t remainCell = 0;
  ssize_t cellPerChannel = 0;
  int workCount = 0, workIndex = 0;
  size_t cellCount = NCCL_SYM_KERNEL_CELL_SIZE / ncclTypeSize(headTask->datatype);
  ncclResult_t ret = ncclSuccess;
  int curChannel = 0;
  int curChannelWork = 0;
  int launchChannels;
  int nMaxChannels = headTask->nMaxChannels;
  ncclDataType_t datatype = headTask->datatype;
  struct pcclSymkDevWork* workBufPtr = nullptr;
  struct pcclSymkChannelWorkRange* workRangePtr = nullptr;
  const char* funcName = ncclFuncToString(headTask->func);
  const char* kName = ncclSymkKernelIdToString(headTask->devFuncId);
  struct pcclSymkDevWorkArgs* argsBuf = nullptr;

  plan->isSymColl = true;
  plan->threadPerBlock = headTask->nWarps * WARP_SIZE;
  plan->hasProxyOps = false;
  ncclSymkKernelId kernelId = (ncclSymkKernelId)headTask->devFuncId;
  plan->symFuncIndex = (uint16_t)kernelId;
  int kernelIndex = ncclSymkGetKernelIndex(kernelId, headTask->opDev.op, headTask->datatype);
  const bool fixed = !ncclSupportsVariableKernelArgs();
  plan->kernelFn = (fixed ? ncclSymkFixedKernelList : ncclSymkKernelList)[kernelIndex];

  task = headTask;
  while (task != nullptr && task->devFuncId == devFuncId) {
    workCount++;
    totalCount += alignUp(task->count, cellCount);
    logCount += task->count;
    if (task->isSymLast == 1) break;
    task = task->next;
  }

  size_t actualSize = pcclSymkDevWorkArgs::calcArgsSize(nMaxChannels, workCount);
  if (actualSize > sizeof(pcclSymkDevWorkArgs4K)) {
    WARN("Symmetric kernel args (%zu bytes) exceed 4KB by-value capacity (nMaxChannels=%d, workCount=%d)",
         actualSize, nMaxChannels, workCount);
    return ncclInternalError;
  }
  if (fixed && workCount != 1) {
    WARN("Fixed Symk entry requires exactly one work, got %d", workCount);
    return ncclInternalError;
  }
  plan->kernelArgsSize = fixed ? sizeof(pcclSymkFixedArgs) : actualSize;
  argsBuf = (struct pcclSymkDevWorkArgs*)
      ncclMemoryPoolAlloc<pcclSymkDevWorkArgs4K>(&comm->memPool_kernelSymkArgs, &comm->memPermanent);
  if (!argsBuf) {
    WARN("Failed to allocate symmetric kernel args buffer (%zu bytes)", plan->kernelArgsSize);
    return ncclSystemError;
  }

  remainCell = cellPerChannel = DIVUP(DIVUP(totalCount, nMaxChannels), (ssize_t)cellCount);
  workRangePtr = argsBuf->getWorkRange();
  workBufPtr = argsBuf->getWorks(nMaxChannels);
  argsBuf->nMaxChannels = nMaxChannels;
  argsBuf->maxDynamicSmem = 0;

  while (!ncclIntruQueueEmpty(symTaskQueue)) {
    struct pcclSymkDevWork devWork = {};
    size_t cellLeft = 0, taskCell = 0;
    uint8_t isSymLast = 0;

    if (ncclIntruQueueHead(symTaskQueue)->devFuncId != devFuncId) break;

    task = ncclIntruQueueDequeue(symTaskQueue);
    isSymLast = task->isSymLast;

    ret = ncclSymkMakeDevWork(comm, task, fixed, &devWork);
    if (ret != ncclSuccess) {
      ncclMemoryPoolFree(&comm->memPool_ncclTaskColl, task);
      goto fail;
    }
    devWork.flags = pcclParamSymOpAccPrecisionInc() != 0 ? pcclSymkWorkFlagIncPrecision : 0;

    cellLeft = taskCell = DIVUP(task->count, cellCount);
    for (; curChannel < nMaxChannels;) {
      workRangePtr[curChannel].workHi = workIndex;
      if (curChannelWork == 0) {
        if (devWork.nChannels == 0) {
          devWork.sChannelId = curChannel;
          devWork.nChannels = 1;
        } else if ((ssize_t)cellLeft <= remainCell) {
          if ((remainCell - (ssize_t)cellLeft) * NCCL_SYM_KERNEL_CELL_SIZE <= (1 << 10) || ncclIntruQueueEmpty(symTaskQueue)) {
            devWork.nChannels++;
          }
        } else {
          devWork.nChannels++;
        }
      } else {
        if ((ssize_t)taskCell <= remainCell) {
          devWork.sChannelId = curChannel;
          devWork.nChannels = 1;
        }
      }
      if ((ssize_t)cellLeft < remainCell) {
        workRangePtr[curChannel].fracHi = uint16_t(0x10000UL - 1);
        remainCell -= cellLeft;
        curChannelWork++;
        break;
      } else if ((ssize_t)cellLeft == remainCell) {
        workRangePtr[curChannel].fracHi = uint16_t(0x10000UL - 1);
        remainCell = cellPerChannel;
        curChannel++;
        curChannelWork = 0;
        break;
      } else {
        cellLeft -= remainCell;
        workRangePtr[curChannel].fracHi = uint16_t(DIVUP(0x10000L * (ssize_t)(taskCell - cellLeft), (ssize_t)taskCell) - 1);
        remainCell = cellPerChannel;
        curChannel++;
        curChannelWork = 0;
      }
    }
    memcpy(workBufPtr + workIndex, &devWork, sizeof(struct pcclSymkDevWork));
    workIndex++;

    plan->groupApiEventHandle = task->groupApiEventHandle;

    ncclMemoryPoolFree(&comm->memPool_ncclTaskColl, task);
    if (isSymLast == 1) break;
    if (curChannel == nMaxChannels) {
      WARN("pcclSymmetricTaskScheduler ran out of channel space (nMaxChannels=%d, workCount=%d, workIndex=%d)",
           nMaxChannels, workCount, workIndex);
      ret = ncclInternalError;
      goto fail;
    }
  }
  if (remainCell < cellPerChannel) curChannel++;
  argsBuf->wholeWork = workIndex == 1 && curChannel != 0 && workBufPtr[0].sChannelId == 0 &&
                       workBufPtr[0].nChannels == curChannel && workRangePtr[curChannel-1].fracHi == 0xffff;

  plan->workBytes = totalCount * ncclTypeSize(datatype);
  launchChannels = curChannel;
  // Keep the tuned parallelism for a single cell on a multi-node LSA team.
  if (kernelId == ncclSymkKernelId_ReduceScatter_LL && comm->MNNVL &&
      workIndex == 1 && curChannel == 1 && logCount == (ssize_t)cellCount && nMaxChannels > 1) {
    // The fabric clique can be a single topology node across physical hosts.
    const uint64_t host = comm->peerInfo[comm->rank].hostHash;
    for (int rank = 0; rank < comm->nRanks; rank++) {
      if (comm->peerInfo[rank].hostHash != host) {
        launchChannels = nMaxChannels;
        break;
      }
    }
  }
  // A 1 KiB cell can require several RS_LL send passes on Zhenwu 810E. Use at most
  // the tuned CTA budget, and keep the regular table when one pass suffices.
  if (comm->compCap == 80 && kernelId == ncclSymkKernelId_ReduceScatter_LL &&
      workIndex == 1 && curChannel > 0 && curChannel < nMaxChannels &&
      size_t(totalCount) == size_t(curChannel)*cellCount) {
    const size_t packs = DIVUP(size_t(logCount)*ncclTypeSize(datatype), size_t(8));
    auto const* device = pcclGetPpuDevInfo();
    if (device && device->ppuType == _PPU_ZW810E) {
      const int blocks = int(DIVUP(packs*comm->nRanks, size_t(plan->threadPerBlock)));
      launchChannels = std::max(launchChannels, std::min(blocks, nMaxChannels));
    }
    // A zero end boundary would wrap to 0xffff in the inclusive encoding.
    launchChannels = std::min(launchChannels, int(packs));
    if (launchChannels > curChannel) {
      // Rewrite every launched channel, including any fabric expansion above.
      // At most 64 cells (8192 packs) fit here, so 16-bit fractions decode exactly.
      for (int c=0; c < launchChannels; ++c) {
        const size_t end = (c+1)*packs/launchChannels;
        workRangePtr[c].workHi = 0;
        workRangePtr[c].fracHi = uint16_t(DIVUP(end*65536, packs)-1);
      }
      workBufPtr[0].nChannels = launchChannels;
    }
  }
  plan->channelMask = launchChannels == 0 ? 0 : uint64_t(-1) >> (64 - launchChannels);
  if (fixed) {
    pcclSymkFixedArgs single = {};
    single.work = workBufPtr[0];
    if ((ncclSymkLLKernelMask() >> kernelId) & 1) {
      // Normal LL partitions use integral 1 KiB cells. One LL pack is 8 bytes.
      single.ll.packsPerCtaQ16 = (uint64_t(cellPerChannel) * (NCCL_SYM_KERNEL_CELL_SIZE / 8)) << 16;
      single.ll.kcomm = comm->symkState.kcomm;
      if (comm->compCap == 80 && launchChannels > curChannel) {
        // floor(c*packs/launchChannels) is exact with the rounded-up Q16
        // stride: both c and launchChannels are at most 64.
        const size_t packs = DIVUP(size_t(logCount)*ncclTypeSize(datatype), size_t(8));
        single.ll.packsPerCtaQ16 = DIVUP(packs << 16, launchChannels);
      }
    } else {
      single.args.kcomm = comm->symkState.kcomm;
      // getWorks(0) points immediately after the header. All CTAs run the
      // one bulk callback, so no channel table is read.
      single.args.nMaxChannels = 0;
      single.args.wholeWork = 1;
      single.work.nChannels = launchChannels;
    }
    memcpy(argsBuf, &single, sizeof(single));
  } else {
    memcpy(&argsBuf->kcomm, &comm->symkState.kcomm, sizeof(comm->symkState.kcomm));
  }
  plan->kernelSymkArgs = (void*)argsBuf;
  plan->workStorageType = ncclDevWorkStorageTypeArgs;

  if (comm->rank == 0) {
    INFO(NCCL_TUNING, "%s [Symmetric]: %ld Bytes -> Kernel %s nchannels %d nthreads %d nWorks %d",
         funcName, (long)(logCount * ncclTypeSize(datatype)),
         kName, launchChannels, plan->threadPerBlock, workCount);
  }

exit:
  return ret;
fail:
  if (argsBuf) {
    ncclMemoryPoolFree<pcclSymkDevWorkArgs4K>(&comm->memPool_kernelSymkArgs,
        reinterpret_cast<pcclSymkDevWorkArgs4K*>(argsBuf));
  }
  goto exit;
}
