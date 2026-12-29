/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/


#ifndef NCCL_CE_COLL_H_
#define NCCL_CE_COLL_H_

#include "pccl_internal.h"
// #include "nccl_common.h"
#include "bitops.h"
#include "symmetric.h"
#include "devcomm.h"
#include "sym_kernels.h"
#include "check_items.h"

enum pcclCeBroadcastAlgo {
  PCCL_CE_BCAST_ALGO_DIRECT = 0,
  PCCL_CE_BCAST_ALGO_SCATTER_ALLGATHER = 1,
  PCCL_CE_BCAST_ALGO_PIPELINED_SCATTER_AG = 2,
};

struct pcclCeBroadcastConfig {
  PPU_TYPE ppuType;
  int nRanks;
  size_t scatterAgMinBytes;
};

enum pcclCeShmPhase { ceShmReady, ceShmForward, ceShmComplete, ceShmPhaseCount };
enum pcclCeShmMode { ceShmKernel = 0, ceShmWrite64 = 1, ceShmMemcpy = 2 };
static constexpr uint32_t ceShmGraphValue = 1;

// CE-private symmetric storage, devr-backed.
//   ceSyncBase   = ceSyncWin->userPtr (cumem view; backs ncclSymDevBase_get*)
//   symDevComm   = passed to gpuBarrier kernel; .base is the lsa-flat
//                  self-rank slot so ncclSymPrims::peerPtr lands on peer slots.
struct ncclCeColl {
  bool initialized;
  pcclCeShmMode shmMode;
  uint32_t shmSeq[ceShmPhaseCount];
  struct ncclDevrWindow* ceSyncWin;
  uint8_t* ceSyncBase;
  size_t ceSyncSize;  // Size through the OKI fences, excluding any appended SHM signals.
  struct ncclSymDevComm symDevComm;

  // P2P and collectives share the same OKI epoch in both reduction layouts.
  size_t remoteFenceOffset(int nRanks) const {
    return ceSyncSize - ncclSymDevBase::remoteFenceSize(nRanks);
  }

  ncclCeGridSyncMem* gridSync(int nRanks) const {
    return (ncclCeGridSyncMem*)(ceSyncBase + remoteFenceOffset(nRanks) - pcclCeReduceGridSyncBufSize());
  }
};

struct alignas(16) ncclCeCollArgs {
  struct ncclSymDevComm comm;
  ncclFunc_t func;
  int rootRank;
  size_t nElts;
  size_t eltSize;
  pcclDataType_t datatype;
  // Reduction op, only meaningful for the reduce family (AllReduce, ReduceScatter).
  pcclRedOp_t redOp;
  uint8_t* sendBuff;
  uint8_t* recvBuff;
  // Devr windows hosting sendBuff/recvBuff; resolved in enqueue.cc.
  struct ncclDevrWindow* sendWin;
  struct ncclDevrWindow* recvWin;
  int nBlocks;
  void* collApiEventHandle;  // Parent API event handle for profiler hierarchy
  void* ceCollProfHandle;     // CE collective profiler event handle
};

struct ncclCeBatchOpsParams {
  void** dsts;
  void** srcs;
  size_t* sizes;
  int32_t* targets;
  size_t numOps;
#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
  hggcMemcpyAttributes* attrs;
  size_t* attrIdxs;
  size_t numAttrs;
#endif
};

static inline int ceArDtypeToIndex(pcclDataType_t dtype) {
  if (dtype == pcclHalf) return 0;
  else if (dtype == pcclBfloat16) return 1;
  else if (dtype == pcclFloat32) return 2;
  else return -1;
}

static inline int ceArRanksToIndex(const int nRanks) {
  switch(nRanks) {
    case 2:  return 0;
    case 4:  return 1;
    case 8:  return 2;
    default: return -1;
  }
}

// Ops the CE reduce kernels are instantiated for. avg is implemented by pre-scaling
// each source value by 1/nRanks inside the local reduce.
static inline int ceArRedOpToIndex(int/*ncclRedOp_t*/ red) {
  switch (red) {
    case ncclSum: return 0;
    case ncclAvg: return 1;
    default:      return -1;
  }
}

static int localReduceFuncIndex(pcclDataType_t dtype, int nRanks, int/*ncclRedOp_t*/ red) {
  constexpr int dtypeNum = 3;
  constexpr int nRanksNum = 3;
  int nRanksIdx = ceArRanksToIndex(nRanks);
  int dtypeIndex = ceArDtypeToIndex(dtype);
  int redIdx = ceArRedOpToIndex(red);
  if (nRanksIdx < 0 || dtypeIndex < 0 || redIdx < 0) return -1;
  int idx = redIdx * (nRanksNum * dtypeNum) + nRanksIdx * dtypeNum + dtypeIndex;
  return idx;
}

bool pcclCeAutoAllGatherSupported(ncclComm_t comm);
bool pcclCeShouldUseCollective(ncclComm_t comm, ncclFunc_t coll, size_t count,
                             bool ceAvailable, bool hasSysmemSegment, bool inPlace);
uint8_t pcclCeOkiRequestedFeatures();
bool ncclCeReduceEnabled(ncclFunc_t coll);
bool ncclCeAvailable(ncclComm_t comm, ncclFunc_t coll, int/*ncclRedOp_t*/ red, ncclDataType_t ty, size_t count, ncclSymRegType_t winRegType, const void* recvbuff);

ncclResult_t pcclCeInitConfigs(ncclComm_t comm);
ncclResult_t pcclCeFreeConfigs(ncclComm_t comm);
ncclResult_t ncclCeInit(ncclComm_t comm);
ncclResult_t ncclCeFinalize(ncclComm_t comm);

ncclResult_t ncclMemOpSync(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);

bool pcclCeUsesOkiRings(ncclComm_t comm);
ncclResult_t pcclCeHintMemcpyStream(hggcStream_t stream, int ringId);

ncclResult_t ncclCeInitBatchOpsParams(struct ncclCeBatchOpsParams* params, size_t nRanks);
ncclResult_t ncclCeFreeBatchOpsParams(struct ncclCeBatchOpsParams* params);

#define CE_COLL_DMA_MIN_SIZE (128 * 1024)

// Graph replay needs larger messages and an even split across CE partitions.
static constexpr int64_t ceAllGatherGraphThreshold = 16 * 1024 * 1024;

extern int ppuDiesNum;

ncclResult_t pcclCeLaunchBatchOpsMultiStream(ncclComm_t comm, struct ncclCeCollArgs* args,
                                             const struct ncclCeBatchOpsParams* params, hggcStream_t stream);
ncclResult_t ncclCeLaunchBatchOps(ncclComm_t comm, struct ncclCeCollArgs* args,
                                  const struct ncclCeBatchOpsParams* params, hggcStream_t stream, int dividenNum);
ncclResult_t pcclCeLaunchBatchOpsImpl(ncclComm_t comm, struct ncclCeCollArgs* args,
                                      const struct ncclCeBatchOpsParams* params, hggcStream_t stream);
int64_t pcclParamCeBroadcastAlgo();
int64_t pcclParamCeBroadcastScatterAgMinSize();

ncclResult_t ncclLaunchCeColl(ncclComm_t comm, struct ncclKernelPlan* plan);
ncclResult_t ncclCeBroadcast(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t ncclCeAllGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t ncclCeAlltoAll(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t ncclCeScatter(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t ncclCeGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);

// Direct topology backend (src/ce_coll/ce_coll_direct.cc)
ncclResult_t pcclCeDirectInitConfigs(ncclComm_t comm);
ncclResult_t pcclCeDirectFreeConfigs(ncclComm_t comm);
ncclResult_t pcclCeDirectBroadcast(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t pcclCeDirectAllGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t pcclCeDirectAlltoAll(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t pcclCeDirectScatter(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t pcclCeDirectGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);

// SHM topology backend (src/ce_coll/ce_coll_shm.cc)
pcclCeShmMode pcclCeShmRequestedMode(ncclComm_t comm);
ncclResult_t pcclCeShmInitConfigs(ncclComm_t comm);
ncclResult_t pcclCeShmFreeConfigs(ncclComm_t comm);
ncclResult_t pcclCeShmBroadcast(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t pcclCeShmAllGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t pcclCeShmAlltoAll(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t pcclCeShmScatter(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
ncclResult_t pcclCeShmGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream);
#endif /* NCCL_CE_COLL_H_ */
