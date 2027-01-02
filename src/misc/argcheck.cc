/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "argcheck.h"
#include "comm.h"
#include "bootstrap.h"
#include "dev_runtime.h"
#include "group.h"

ncclResult_t CommCheck(ncclComm_t comm, const char* opname, const char* ptrname) {
  NCCLCHECK(PtrCheck(comm, opname, ptrname));
  return ncclSuccess;
}

ncclResult_t HggcPtrCheck(const void* pointer, ncclComm_t comm, const char* ptrname, const char* opname) {
  hggcPointerAttributes attr;
  hggcError_t err = hggcPointerGetAttributes(&attr, pointer);
  if (err != hggcSuccess || attr.devicePointer == NULL) {
    ERROR("%s : %s is not a valid pointer", opname, ptrname);
    return ncclInvalidArgument;
  }
  if (attr.type == hggcMemoryTypeDevice && attr.device != comm->hggcDev) {
    ERROR("%s : %s allocated on device %d mismatchs with PCCL device %d", opname, ptrname, attr.device, comm->hggcDev);
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

ncclResult_t PtrCheck(const void* ptr, const char* opname, const char* ptrname) {
  if (ptr == NULL) {
    ERROR("%s : %s argument is NULL", opname, ptrname);
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

static ncclResult_t registrationCheck(struct ncclInfo* info) {
  struct symBufInfo {
    bool isSymRegistered;
    bool isCeGather;
    uintptr_t bigOffset;
    uintptr_t userOffset;
  };

  ncclResult_t ret = ncclSuccess;
  ncclComm_t comm = info->comm;
  struct symBufInfo *bufInfo = nullptr;
  struct ncclDevrWindow* sendWin = nullptr;
  struct ncclDevrWindow* recvWin = nullptr;
  struct symBufInfo cmpBufInfo[2] = {};
  bool sendWinMismatch = false;
  bool recvWinMismatch = false;
  bool sendUserMismatch = false;
  bool recvUserMismatch = false;
  int sendWinMismatchRank = -1;
  int recvWinMismatchRank = -1;
  int sendUserMismatchRank = -1;
  int recvUserMismatchRank = -1;
  size_t size = info->count * ncclTypeSize(info->datatype);
  int myInfoIdx = comm->rank * 2;

  NCCLCHECKGOTO(ncclCalloc(&bufInfo, comm->nRanks * 2), ret, fail);
  NCCLCHECKGOTO(ncclDevrFindWindow(comm, info->sendbuff, &sendWin), ret, fail);
  NCCLCHECKGOTO(ncclDevrFindWindow(comm, info->recvbuff, &recvWin), ret, fail);

  if (sendWin && (sendWin->winFlags & NCCL_WIN_COLL_SYMMETRIC)) {
    bufInfo[myInfoIdx].isSymRegistered = true;
    bufInfo[myInfoIdx].bigOffset = sendWin->bigOffset;
    bufInfo[myInfoIdx].userOffset = (uintptr_t)info->sendbuff - (uintptr_t)sendWin->userPtr;
    INFO(NCCL_COLL, "SymCheck: coll %s size %ld rank %d bigOffset %lx userOffset %lx info->sendbuff %p sendWin->userPtr %p", info->opName, size, comm->rank, bufInfo[myInfoIdx].bigOffset, bufInfo[myInfoIdx].userOffset, info->sendbuff, sendWin->userPtr);
  }

  if (recvWin && (recvWin->winFlags & NCCL_WIN_COLL_SYMMETRIC)) {
    bufInfo[myInfoIdx + 1].isSymRegistered = true;
    bufInfo[myInfoIdx + 1].bigOffset = recvWin->bigOffset;
    bufInfo[myInfoIdx + 1].userOffset = (uintptr_t)info->recvbuff - (uintptr_t)recvWin->userPtr;
    INFO(NCCL_COLL, "SymCheck: coll %s size %ld rank %d bigOffset %lx userOffset %lx info->recvbuff %p recvWin->userPtr %p", info->opName, size, comm->rank, bufInfo[myInfoIdx + 1].bigOffset, bufInfo[myInfoIdx + 1].userOffset, info->recvbuff, recvWin->userPtr);
  }

  // CE Gather derives the root destination from each sender's receive window.
  if (info->coll == ncclFuncGather && info->count > 0) {
    for (auto* task = ncclIntruQueueHead(&comm->planner.collCeTaskQueue); task; task = task->next) {
      if (task->func == info->coll && task->sendbuff == info->sendbuff && task->recvbuff == info->recvbuff &&
          task->count == info->count && task->datatype == info->datatype && task->root == info->root) {
        bufInfo[myInfoIdx + 1].isCeGather = true;
        break;
      }
    }
  }
  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, bufInfo, sizeof(struct symBufInfo) * 2), ret, fail);

  cmpBufInfo[0] = bufInfo[0];
  cmpBufInfo[1] = bufInfo[1];
  for (int r = 1; r < comm->nRanks; r++) {
    int infoIdx = r * 2;
    if (cmpBufInfo[0].isSymRegistered != bufInfo[infoIdx].isSymRegistered || cmpBufInfo[1].isSymRegistered != bufInfo[infoIdx + 1].isSymRegistered) {
      if (comm->rank == 0) WARN("Coll %s size %ld symmetric registration check failed on rank %d: sendReg %d recvReg %d mismatch with rank 0 sendReg %d recvReg %d", info->opName, size, r, bufInfo[infoIdx].isSymRegistered, bufInfo[infoIdx + 1].isSymRegistered, cmpBufInfo[0].isSymRegistered, cmpBufInfo[1].isSymRegistered);
      ret = ncclInvalidArgument;
      goto fail;
    }

    if (cmpBufInfo[1].isCeGather != bufInfo[infoIdx + 1].isCeGather) {
      if (comm->rank == 0) WARN("Coll %s size %ld CE path mismatch on rank %d: useCE %d mismatch with rank 0 useCE %d", info->opName, size, r, bufInfo[infoIdx + 1].isCeGather, cmpBufInfo[1].isCeGather);
      ret = ncclInvalidArgument;
      goto fail;
    }
    if (cmpBufInfo[0].bigOffset != bufInfo[infoIdx].bigOffset) { sendWinMismatch = true; sendWinMismatchRank = r; }
    if (cmpBufInfo[1].bigOffset != bufInfo[infoIdx + 1].bigOffset) { recvWinMismatch = true; recvWinMismatchRank = r; }
    if (cmpBufInfo[0].userOffset != bufInfo[infoIdx].userOffset) { sendUserMismatch = true; sendUserMismatchRank = r; }
    if (cmpBufInfo[1].userOffset != bufInfo[infoIdx + 1].userOffset) { recvUserMismatch = true; recvUserMismatchRank = r; }
  }

  if (info->coll == ncclFuncAllReduce || info->coll == ncclFuncReduceScatter || info->coll == ncclFuncAlltoAll || info->coll == ncclFuncGather) {
    if (cmpBufInfo[0].isSymRegistered) {
      if (sendWinMismatch) {
        if (comm->rank == 0) WARN("Coll %s size %ld symmetric registration check failed on rank %d: send buffer window (0x%lx) mismatch with rank 0 (0x%lx)", info->opName, size, sendWinMismatchRank, bufInfo[sendWinMismatchRank * 2].bigOffset, cmpBufInfo[0].bigOffset);
        ret = ncclInvalidArgument;
        goto fail;
      }
      if (sendUserMismatch) {
        if (comm->rank == 0) WARN("Coll %s size %ld symmetric registration check failed on rank %d: send buffer user offset (0x%lx) mismatch with rank 0 (0x%lx)", info->opName, size, sendUserMismatchRank, bufInfo[sendUserMismatchRank * 2].userOffset, cmpBufInfo[0].userOffset);
        ret = ncclInvalidArgument;
        goto fail;
      }
    }
  }

  if (info->coll == ncclFuncAllGather || info->coll == ncclFuncAllReduce || info->coll == ncclFuncAlltoAll ||
      info->coll == ncclFuncScatter || info->coll == ncclFuncBroadcast || cmpBufInfo[1].isCeGather) {
    if (cmpBufInfo[1].isSymRegistered) {
      if (recvWinMismatch) {
        if (comm->rank == 0) WARN("Coll %s size %ld symmetric registration check failed on rank %d: recv buffer window (0x%lx) mismatch with rank 0 (0x%lx)", info->opName, size, recvWinMismatchRank, bufInfo[recvWinMismatchRank * 2 + 1].bigOffset, cmpBufInfo[1].bigOffset);
        ret = ncclInvalidArgument;
        goto fail;
      }
      if (recvUserMismatch) {
        if (comm->rank == 0) WARN("Coll %s size %ld symmetric registration check failed on rank %d: recv buffer user offset (0x%lx) mismatch with rank 0 (0x%lx)", info->opName, size, recvUserMismatchRank, bufInfo[recvUserMismatchRank * 2 + 1].userOffset, cmpBufInfo[1].userOffset);
        ret = ncclInvalidArgument;
        goto fail;
      }
    }
  }

exit:
  free(bufInfo);
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclArgsGlobalCheck(struct ncclArgsInfo* argsInfo) {
  return registrationCheck(&argsInfo->info);
}

ncclResult_t ArgsCheck(struct ncclInfo* info) {
  // First, the easy ones
  if (info->root < 0 || info->root >= info->comm->nRanks) {
    ERROR("%s : invalid root %d (root should be in the 0..%d range)", info->opName, info->root, info->comm->nRanks);
    return ncclInvalidArgument;
  }
  if (info->datatype < 0 || info->datatype >= ncclNumTypes) {
    ERROR("%s : invalid type %d", info->opName, info->datatype);
    return ncclInvalidArgument;
  }
  // Type is OK, compute nbytes. Convert Allgather/Broadcast/P2P calls to chars.
  info->nBytes = info->count * ncclTypeSize(info->datatype);
  if (info->coll == ncclFuncAllGather || info->coll == ncclFuncBroadcast) {
    info->count = info->nBytes;
    info->datatype = ncclInt8;
  }
  if (info->coll == ncclFuncAllGather || info->coll == ncclFuncReduceScatter) info->nBytes *= info->comm->nRanks; // count is per rank

  // ncclMaxRedOp < info->op will always be false due to the sizes of
  // the datatypes involved, and that's by design.  We keep the check though
  // just as a reminder.
  // coverity[result_independent_of_operands]
  if (info->op < 0 || ncclMaxRedOp < info->op) {
    ERROR("%s : invalid reduction operation %d", info->opName, info->op);
    return ncclInvalidArgument;
  }
  int opIx = int(ncclUserRedOpMangle(info->comm, info->op)) - int(ncclNumOps);
  if (ncclNumOps <= info->op &&
      (info->comm->userRedOpCapacity <= opIx || info->comm->userRedOps[opIx].freeNext != -1)) {
    ERROR("%s : reduction operation %d unknown to this communicator", info->opName, info->op);
    return ncclInvalidArgument;
  }

  if (info->comm->checkMode != ncclCheckModeDefault) {
    if (info->coll == ncclFuncSend || info->coll == ncclFuncRecv) {
      if (info->count > 0) NCCLCHECK(HggcPtrCheck(info->recvbuff, info->comm, "buff", info->opName));
    } else if (info->coll == ncclFuncPutSignal || info->coll == ncclFuncSignal || info->coll == ncclFuncWaitSignal) {
      // One-sided RMA ops name the remote destination through peerWin.
      INFO(NCCL_COLL, "%s : skipping sendbuff/recvbuff pointer check (one-sided RMA uses peerWin)", info->opName);
    } else {
      // Check hggc device pointers
      if (info->coll != ncclFuncBroadcast || info->comm->rank == info->root) {
        NCCLCHECK(HggcPtrCheck(info->sendbuff, info->comm, "sendbuff", info->opName));
      }
      if (info->coll != ncclFuncReduce || info->comm->rank == info->root) {
        NCCLCHECK(HggcPtrCheck(info->recvbuff, info->comm, "recvbuff", info->opName));
      }
      if (info->comm->checkMode == ncclCheckModeDebugGlobal && info->comm->nRanks > 1) {
        // taskAppend can fail before joining the group. Give cleanup ownership now.
        ncclGroupCommJoin(info->comm, ncclGroupTaskTypeCollective);
        struct ncclArgsInfo* argsInfo;
        NCCLCHECK(ncclCalloc(&argsInfo, 1));
        argsInfo->info = *info;
        argsInfo->next = NULL;
        ncclIntruQueueEnqueue(&info->comm->argsInfoQueue, argsInfo);
      }
    }
  }
  return ncclSuccess;
}
