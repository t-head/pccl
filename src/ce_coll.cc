/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "pccl_internal.h"
#include "param.h"
#include "comm.h"
#include "transport.h"
#include "register.h"
#include "cudawrap.h"
#include "ce_coll.h"
#include "p2p_dma.h"
#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
#include "ce_coll_oki.h"
#endif
#include "alloc.h"
#include "symmetric.h"
#include "bitops.h"
#include "utils.h"
#include "dev_runtime.h"
#include "hgtx.h"

// ArgsCheck normalizes AllGather to int8, so its internal count is input bytes per rank.
// A negative threshold disables automatic CE selection; ZERO remains explicit.
PCCL_PARAM(SymCeThreshold, "SYM_CE_THRESHOLD", 8 * 1024 * 1024);
// One user override, with separate cached defaults for the measured rank counts.
// Reuse the parameter loader so both prefixes and PCCL_NO_CACHE keep working.
static PCCL_PARAM(SymCeThreshold2RanksInPlace, "SYM_CE_THRESHOLD", 12 * 1024 * 1024);
static PCCL_PARAM(SymCeThreshold4Ranks, "SYM_CE_THRESHOLD", 4 * 1024 * 1024);
static PCCL_PARAM(SymCeThreshold8Ranks, "SYM_CE_THRESHOLD", 1024 * 1024);
static PCCL_PARAM(SymCeThreshold16Ranks, "SYM_CE_THRESHOLD", 512 * 1024);
static PCCL_PARAM(SymCeThresholdGraph, "SYM_CE_THRESHOLD", ceAllGatherGraphThreshold);
static PCCL_PARAM(SymCeThresholdKernelDefault, "SYM_CE_THRESHOLD", -1);
PCCL_PARAM(CeEnableAr, "CE_ENABLE_AR", 0);
PCCL_PARAM(CeEnableRs, "CE_ENABLE_RS", 0);
PCCL_PARAM(CeBroadcastAlgo, "CE_BROADCAST_ALGO", -1);
PCCL_PARAM(CeBroadcastScatterAgMinSize, "CE_BROADCAST_SCATTER_AG_MIN_SIZE", -1);
PCCL_PARAM(CeOkiEnableAg, "CE_OKI_ENABLE_AG", 0);
PCCL_PARAM(CeDieByRank, "CE_DIE_BY_RANK", 1);
// The same override applies to both defaults, including PCCL_NO_CACHE and NCCL_.
static PCCL_PARAM(CeDieByRankGraphAllGather, "CE_DIE_BY_RANK", 0);

static constexpr bool ceOkiAllGatherSupported = false;

static int64_t pcclCeAllGatherThreshold(ncclComm_t comm, bool inPlace) {
  // Two-rank in-place CE wins above 24 MiB output in both eager and graph mode.
  // Out-of-place keeps the kernel default. Explicit overrides apply to both.
  if (comm->nRanks == 2) {
    return inPlace ? pcclParamSymCeThreshold2RanksInPlace() : pcclParamSymCeThresholdKernelDefault();
  }
  // With even CE partitions, graph replay wins above 64/128/256 MiB output
  // for four/eight/sixteen ranks. Keep the strict input-byte comparison below.
  if ((comm->nRanks == 4 || comm->nRanks == 8 || comm->nRanks == 16) &&
      ncclCudaGraphValid(comm->planner.capturingGraph)) {
    return pcclParamSymCeThresholdGraph();
  }
  if (comm->nRanks == 4) return pcclParamSymCeThreshold4Ranks();
  if (comm->nRanks == 8) return pcclParamSymCeThreshold8Ranks();
  if (comm->nRanks == 16) return pcclParamSymCeThreshold16Ranks();
  // Keep all unmeasured rank counts on kernels by default; explicit overrides still apply.
  return pcclParamSymCeThresholdKernelDefault();
}

bool pcclCeAutoAllGatherSupported(ncclComm_t comm) {
  // Provision resources independently of the mutable selection threshold.
  return comm->symmetricSupport && comm->nNodes == 1 && comm->ceAutoAllGatherEligible;
}

bool pcclCeShouldUseCollective(ncclComm_t comm, ncclFunc_t coll, size_t count,
                             bool ceAvailable, bool hasSysmemSegment, bool inPlace) {
  if (!ceAvailable || hasSysmemSegment) return false;
  if (comm->config.CTAPolicy & PCCL_CTA_POLICY_ZERO) return true;
  // This API has no per-call algorithm selection. The communicator eligibility
  // excludes explicit algorithm/symmetric kernel choices before considering automatic CE.
  if (coll != ncclFuncAllGather || !pcclCeAutoAllGatherSupported(comm)) return false;
  int64_t threshold = pcclCeAllGatherThreshold(comm, inPlace);
  return threshold >= 0 && count > static_cast<uint64_t>(threshold);
}

static constexpr uint8_t ceOkiAllReduce = 1 << 0;
static constexpr uint8_t ceOkiReduceScatter = 1 << 1;

uint8_t pcclCeOkiRequestedFeatures() {
  return (pcclParamCeEnableAr() == 1 ? ceOkiAllReduce : 0) |
         (pcclParamCeEnableRs() == 1 ? ceOkiReduceScatter : 0) |
         ((ceOkiAllGatherSupported && pcclParamCeOkiEnableAg() == 1) << 2) |
         ((pcclParamP2pDmaEnable() != 0) << 3);
}

// OKI setup checks that all ranks requested the same features. Use that
// snapshot for the window lifetime, even if PCCL_NO_CACHE allows later changes.
static bool ceNeedsReduceStorage(ncclComm_t comm) {
#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
  return comm->okiSupport && ceArRanksToIndex(comm->nRanks) >= 0 &&
         (comm->peerInfo[comm->rank].okiEnable & (ceOkiAllReduce | ceOkiReduceScatter));
#else
  return false;
#endif
}

// Datatype/op gating for the CE reduce family.
static inline bool ceReduceTypeSupported(int/*ncclRedOp_t*/ red, ncclDataType_t ty) {
  if (ty != pcclHalf && ty != pcclBfloat16 && ty != pcclFloat) return false;
  // Keyed on the dispatch table so gating can never admit an op with no kernel.
  if (ceArRedOpToIndex(red) < 0) return false;
  return true;
}

bool ncclCeReduceEnabled(ncclFunc_t coll) {
#if PCCL_HGGC_VERSION < PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
  // The CE reduce family is OKI-only, and OKI is not compiled for this driver.
  return false;
#else
  if (coll == ncclFuncAllReduce) {
    if (pcclParamCeEnableAr() != 1) return false;
  } else if (coll == ncclFuncReduceScatter) {
    if (pcclParamCeEnableRs() != 1) return false;
  } else {
    return false;
  }
  return true;
#endif
}

bool ncclCeImplemented(ncclFunc_t coll, int/*ncclRedOp_t*/ red, ncclDataType_t ty, bool okiSupport) {
  switch (coll) {
  case ncclFuncBroadcast:
  case ncclFuncAllGather:
  case ncclFuncAlltoAll:
  case ncclFuncScatter:
  case ncclFuncGather:
    return true;
  case ncclFuncAllReduce:
  case ncclFuncReduceScatter:
    return okiSupport && ncclCeReduceEnabled(coll) && ceReduceTypeSupported(red, ty);
  default:
    return false;
  }
}

bool ncclCeAvailable(ncclComm_t comm, ncclFunc_t coll, int/*ncclRedOp_t*/ red, ncclDataType_t ty, size_t count, ncclSymRegType_t winRegType, const void* recvbuff) {
  if (comm->icnRmtType != PCCL_ICNLINK_PPU && comm->icnRmtType != PCCL_ICNLINK_SWITCH) {
    TRACE(NCCL_TUNING, "Skipping CE collective: rank %d has invalid icnRmtType (%s)",
          comm->rank, comm->icnRmtType == PCCL_ICNLINK_UNKNOWN ? "UNKNOWN" : "INVALID");
    return false;
  }
  bool okiSupport = false;
#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
  okiSupport = comm->okiSupport;
#endif
  if (!ncclCeImplemented(coll, red, ty, okiSupport)) {
    TRACE(NCCL_TUNING, "Skipping CE collective: not implemented");
    return false;
  }
  bool isReduceFamily = (coll == ncclFuncAllReduce || coll == ncclFuncReduceScatter);
  if (isReduceFamily) {
    if (!comm->ceColl.initialized || !ceNeedsReduceStorage(comm)) {
      TRACE(NCCL_TUNING, "Skipping CE reduce: no reduction storage for this communicator");
      return false;
    }
    // TODO: the initial version of ce reduce always stores with bulk first,
    // without the pre/aft handling of the symmetric kernel, so recvbuff must be 4B aligned.
    if ((uint64_t)recvbuff % 4 != 0) {
      TRACE(NCCL_TUNING, "Skipping CE reduce: recvbuff %p is not 4-byte aligned", recvbuff);
      return false;
    }
    // ReduceScatter's slice is the exact recvcount, so the cmd block's DMA reads each peer's chunk
    // at sendBuff + targetRank * recvcount * eltSize -- an offset AllReduce never produces, because
    // it rounds its slice up to 512B. Measured: the OKI DMA needs that source 4-byte aligned, and
    // an unaligned descriptor stalls its queue rather than faulting, so the trailing fence never
    // retires and the collective deadlocks. Rounding the per-die split does not help; the slice
    // base itself carries the misalignment. This admits every fp32 recvcount and every even
    // half/bf16 one; supporting an odd half/bf16 recvcount needs the reduce blocks to tolerate a
    // 2-byte-phased source (the same pre/aft handling the recvbuff check above is waiting on).
    if (coll == ncclFuncReduceScatter && (count * ncclTypeSize(ty)) % 4 != 0) {
      TRACE(NCCL_TUNING, "Skipping CE ReduceScatter: recvcount %zu is not a multiple of 4 bytes", count);
      return false;
    }
  }
  if (ncclTeamLsa(comm).nRanks < comm->nRanks) {
    TRACE(NCCL_TUNING, "Skipping CE collective: not all ranks have NVLink connectivity");
    return false;
  }
  if (!comm->symmetricSupport) {
    TRACE(NCCL_TUNING, "Skipping CE collective: symmetric support is not enabled");
    return false;
  }
  if (winRegType != ncclSymSendRegRecvReg && winRegType != ncclSymSendNonregRecvReg) {
    TRACE(NCCL_TUNING, "Skipping CE collective: window registration type %d is not supported", winRegType);
    return false;
  }
  return true;
}

ncclResult_t pcclCeInitConfigs(ncclComm_t comm) {
  switch (comm->icnRmtType) {
    case PCCL_ICNLINK_SWITCH:
      return pcclCeShmInitConfigs(comm);
    case PCCL_ICNLINK_PPU:
      return pcclCeDirectInitConfigs(comm);
    default:
      return ncclSuccess;
  }
}

ncclResult_t pcclCeFreeConfigs(ncclComm_t comm) {
  switch (comm->icnRmtType) {
    case PCCL_ICNLINK_SWITCH:
      return pcclCeShmFreeConfigs(comm);
    case PCCL_ICNLINK_PPU:
      return pcclCeDirectFreeConfigs(comm);
    default:
      return ncclSuccess;
  }
}

// Allocate CE-private symmetric storage as a devr-backed window. Layout is
// the existing ncclSymDevBase so ncclSymDevBase_get* accessors index from
// comm->ceColl.ceSyncBase. Called lazily from ncclSymkInitOnce.
ncclResult_t ncclCeInit(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclCeColl* cec = &comm->ceColl;
  if (cec->initialized) return ncclSuccess;

  uint8_t* ceDevBase = nullptr;
  // CE accessors index with comm->nRanks; allocate with the same so peer
  // access never overflows the buffer. CE is single-node, so this matches
  // ncclTeamLsa(comm).nRanks in practice.
  const bool withReduce = ceNeedsReduceStorage(comm);
  const size_t ceSyncSize = ncclSymDevBase::size(comm->nRanks, withReduce);
  size_t ceDevBaseSize = ceSyncSize;
  // Keep the existing kernel and OKI offsets intact. Only opted-in SHM
  // communicators need the trailing per-phase signal arrays.
  const size_t nSignals = ceShmPhaseCount * comm->nRanks;
  if (cec->shmMode == ceShmWrite64) ceDevBaseSize += nSignals * sizeof(uint64_t);
  // The two extra source words hold the eager sequence and graph constant.
  if (cec->shmMode == ceShmMemcpy) ceDevBaseSize += (nSignals + 2) * sizeof(uint32_t);
  ncclWindow_vidmem* ceWinDev = nullptr;
  ncclWindow_vidmem* ceWinDevHost = nullptr;
  uint64_t* ceArStepInitMem = nullptr;

  NCCLCHECKGOTO(ncclDevrInitOnce(comm), ret, fail);
  NCCLCHECKGOTO(pcclMemAlloc((void**)&ceDevBase, ceDevBaseSize), ret, fail);
  // Finish zeroing before window registration's existing barrier. Otherwise
  // a late local clear could erase the first remote signal.
  if (cec->shmMode != ceShmKernel) {
    NCCLCHECKGOTO(ncclHggcMemset(ceDevBase, 0, ceDevBaseSize), ret, fail);
    if (cec->shmMode == ceShmMemcpy) {
      uint32_t graphValue = ceShmGraphValue;
      auto* graphSrc = (uint32_t*)(ceDevBase + ceDevBaseSize) - 1;
      NCCLCHECKGOTO(ncclHggcMemcpy(graphSrc, &graphValue, 1), ret, fail);
      for (auto& seq : cec->shmSeq) seq = ceShmGraphValue;
    }
  }
  NCCLCHECKGOTO(ncclDevrWindowRegisterInGroup(comm, ceDevBase, ceDevBaseSize, NCCL_WIN_COLL_SYMMETRIC, &ceWinDev), ret, fail);
  NCCLCHECKGOTO(ncclShadowPoolToHost(&comm->devrState.shadows, ceWinDev, &ceWinDevHost), ret, fail);
  cec->ceSyncWin = (struct ncclDevrWindow*)ceWinDevHost->winHost;
  cec->ceSyncBase = (uint8_t*)cec->ceSyncWin->userPtr;
  cec->ceSyncSize = ceSyncSize;
  // gpuBarrier kernel reads peers via add4G(base, (peer-rank)*stride4G); base
  // must be the lsa-flat self slot (NOT userPtr, which is the local cumem
  // VA -- mapped to the same physical memory but a separate VA range).
  cec->symDevComm.base = (struct ncclSymDevBase*)((uint8_t*)ceWinDevHost->lsaFlatBase
                          + (size_t)ceWinDevHost->lsaRank * comm->devrState.bigSize);
  cec->symDevComm.stride4G = comm->devrState.bigSize >> 32;
  cec->symDevComm.nRanks = comm->localRanks;
  cec->symDevComm.nRanks_rcp32 = idivRcp32(comm->localRanks);
  cec->symDevComm.rank = comm->localRank;

  if (cec->shmMode == ceShmKernel) {
    HGGCCHECKGOTO(hggcMemset(cec->ceSyncBase, 0, ceDevBaseSize), ret, fail);
  } else {
    INFO(NCCL_INIT, "CE SHM barrier: %s", cec->shmMode == ceShmMemcpy ? "peer memcpy" : "remote Write64");
  }
#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
  // The CE reduce family's waitValue semantics are waitValue = 1 + iter - pcclCeReduceMaxSect,
  // with the first iter == pcclCeReduceMaxSect. The tail/head arrays must be pre-seeded
  // along with reduceStep so the first GEQ wait passes; otherwise the collective deadlocks.
  if (withReduce) {
    int count = comm->nRanks * PCCL_CE_MAX_DIE_NUM;
    NCCLCHECKGOTO(ncclCalloc(&ceArStepInitMem, count), ret, fail);
    for (int i = 0; i < count; i++) ceArStepInitMem[i] = pcclCeReduceMaxSect;
    uint64_t* tailBase = (uint64_t*)ncclSymDevBase_getCeTailBase((struct ncclSymDevBase*)cec->ceSyncBase, comm->nRanks);
    uint64_t* headBase = (uint64_t*)ncclSymDevBase_getCeHeadBase((struct ncclSymDevBase*)cec->ceSyncBase, comm->nRanks);
    HGGCCHECKGOTO(hggcMemcpy(tailBase, ceArStepInitMem, count * sizeof(uint64_t), hggcMemcpyHostToDevice), ret, fail);
    HGGCCHECKGOTO(hggcMemcpy(headBase, ceArStepInitMem, count * sizeof(uint64_t), hggcMemcpyHostToDevice), ret, fail);
    auto* sync = cec->gridSync(comm->nRanks);
    HGGCCHECKGOTO(hggcMemcpy(&sync->reduceStep, ceArStepInitMem, sizeof(uint64_t), hggcMemcpyHostToDevice), ret, fail);
  }
#endif
  cec->initialized = true;

exit:
  if (ceArStepInitMem) ncclFree(ceArStepInitMem);
  return ret;
fail:
  if (ceWinDev) (void)ncclCommWindowDeregister(comm, ceWinDev);
  if (ceDevBase) (void)pcclMemFree(ceDevBase);
  cec->ceSyncWin = nullptr;
  cec->ceSyncBase = nullptr;
  goto exit;
}

ncclResult_t ncclCeFinalize(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclCeColl* cec = &comm->ceColl;
  if (!cec->initialized) return ncclSuccess;
  if (cec->ceSyncWin) {
    void* userPtr = cec->ceSyncWin->userPtr;
    NCCLCHECKIGNORE(ncclCommWindowDeregister(comm, cec->ceSyncWin->vidmem), ret);
    NCCLCHECKIGNORE(pcclMemFree(userPtr), ret);
    cec->ceSyncWin = nullptr;
    cec->ceSyncBase = nullptr;
  }
  cec->initialized = false;
  return ret;
}

//INFO: implement with PPU compact sync
ncclResult_t ncclMemOpSync(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  void* ceSyncHandle = NULL;
  // Start CE sync profiling
  NCCLCHECK(ncclProfilerStartCeSyncEvent(comm, args, stream, &ceSyncHandle));
  void* pargs[1];
  pargs[0] = &args->comm;
  int nThreads = ROUNDUP(args->comm.nRanks, WARP_SIZE);
  HGGCCHECK(hggcLaunchKernel((const void*)gpuBarrier, 1, nThreads, pargs, 0, stream));
  // Stop CE sync profiling - always attempt if started, even on error
  ncclProfilerStopCeSyncEvent(comm, ceSyncHandle, stream);
  return ncclSuccess;
}

bool pcclCeUsesOkiRings(ncclComm_t comm) {
#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
  return comm->okiSupport;
#else
  return false;
#endif
}

ncclResult_t pcclCeHintMemcpyStream(hggcStream_t stream, int ringId) {
  // The driver invalidates capture if a channel hint is changed, even in relaxed
  // mode. Captured work retains the hints set by an eager enqueue before capture.
  hggcStreamCaptureStatus captureStatus;
  HGGCCHECK(hggcStreamIsCapturing(stream, &captureStatus));
  if (captureStatus != hggcStreamCaptureStatusNone) return ncclSuccess;
  HGGCCHECK(hggcEitInterface::getInstance().wrapHggcStreamHintChannel(stream, HG_STREAM_CHANNEL_PEER, ringId));
  HGGCCHECK(hggcEitInterface::getInstance().wrapHggcStreamHintChannel(stream, HG_STREAM_CHANNEL_COPY, ringId));
  return ncclSuccess;
}

ncclResult_t ncclCeInitBatchOpsParams(struct ncclCeBatchOpsParams* params, size_t nRanks) {
  ncclResult_t ret = ncclSuccess;

  params->srcs = nullptr;
  params->dsts = nullptr;
  params->sizes = nullptr;
  params->targets = nullptr;
  params->numOps = 0;

#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
  params->attrs = nullptr;
  params->attrIdxs = nullptr;
  params->numAttrs = 0;
#endif

  NCCLCHECKGOTO(ncclCalloc(&params->srcs, nRanks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&params->dsts, nRanks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&params->sizes, nRanks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&params->targets, nRanks), ret, fail);

#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
  NCCLCHECKGOTO(ncclCalloc(&params->attrs, nRanks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&params->attrIdxs, nRanks), ret, fail);
#endif

exit:
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclCeFreeBatchOpsParams(struct ncclCeBatchOpsParams* params) {
  NCCLCHECK(ncclFree(params->srcs));
  NCCLCHECK(ncclFree(params->dsts));
  NCCLCHECK(ncclFree(params->sizes));
  NCCLCHECK(ncclFree(params->targets));
#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
  NCCLCHECK(ncclFree(params->attrs));
  NCCLCHECK(ncclFree(params->attrIdxs));
#endif
  return ncclSuccess;
}

static void pcclCeSplitSize(ssize_t totalSize, int round, int numRounds, ssize_t* size) {
  ssize_t perRoundSize = DIVUP(totalSize, numRounds);
  if (perRoundSize < CE_COLL_DMA_MIN_SIZE) perRoundSize = CE_COLL_DMA_MIN_SIZE;

  *size = totalSize - perRoundSize * round;
  if (*size > perRoundSize) *size = perRoundSize;
}

// Collectives that build one op per target rank with a symmetric target set, so
// the distance-keyed partition assignment below stays balanced on both the sending and
// the receiving side. Scatter and Gather have a single sender resp. receiver, so
// only that side has anything to balance, and that side is the bottleneck.
static inline bool ceRankPartitionApplies(ncclFunc_t coll) {
  switch (coll) {
  case ncclFuncBroadcast:
  case ncclFuncAllGather:
  case ncclFuncAlltoAll:
  case ncclFuncScatter:
  case ncclFuncGather:
    return true;
  default:
    return false;
  }
}

// Partition and queue assignment for a batch op targeting `targetRank`.
//
// Default: the transfer is split evenly across all partitions, queue picked by target rank.
//
// byRank: the transfer stays whole on a single partition, which reduces the number of
// DMA ops. The partition is keyed on the rank distance (targetRank - myRank) mod nRanks,
// not on targetRank: a receiver sees exactly the same set of distances that a
// sender does, so egress and ingress balance across partitions at the same time. Keying
// on the target instead makes every sender reach a given peer on the same partition,
// which starves that peer's other partition.
//
// nRanks-1 need not divide by the partition count. The leftover distances, and the local
// copy, keep the even split, which is what makes each rank's ingress land on all
// partitions in exactly equal parts.
static inline void pcclCeAssignPartition(bool byRank, int myRank, int targetRank, int nRanks, int dividenNum,
                           int* partBegin, int* partEnd, int* queue) {
  if (byRank) {
    int splitDist = (nRanks - 1) % dividenNum;
    int dist = (targetRank - myRank + nRanks) % nRanks;
    if (dist > splitDist) {
      int idx = dist - splitDist - 1;
      *partBegin = idx % dividenNum;
      *partEnd = *partBegin + 1;
      *queue = idx / dividenNum;
      return;
    }
    // Queues of the split ops start above the ones the whole ops occupy.
    int wholePerPartition = (nRanks - 1 - splitDist) / dividenNum;
    *partBegin = 0;
    *partEnd = dividenNum;
    *queue = wholePerPartition + dist;
    return;
  }

  *partBegin = 0;
  *partEnd = dividenNum;
  *queue = targetRank;
}

static inline bool pcclCeUseRankPartition(ncclComm_t comm, const struct ncclCeCollArgs* args, int dividenNum) {
  // Large graph AllGather and Broadcast copies run faster when each transfer uses every
  // partition. Eager and smaller calls keep rank partitioning to reduce DMA ops.
  bool splitGraphColl = (args->func == ncclFuncAllGather || args->func == ncclFuncBroadcast) &&
      (comm->nRanks == 4 || comm->nRanks == 8 || comm->nRanks == 16) &&
      ncclCudaGraphValid(comm->planner.capturingGraph) &&
      args->nElts * args->eltSize > static_cast<size_t>(ceAllGatherGraphThreshold);
  int64_t byRankParam = splitGraphColl ? pcclParamCeDieByRankGraphAllGather() : pcclParamCeDieByRank();
  bool byRank = dividenNum > 1 && comm->icnRmtType == PCCL_ICNLINK_SWITCH &&
                ceRankPartitionApplies(args->func) && byRankParam != 0;
  // Keep the same partition in the multi-stream and divided batch paths.
  if (comm->nRanks == 64 && (args->func == ncclFuncAllGather || args->func == ncclFuncAlltoAll)) {
    ssize_t size = args->nElts * args->eltSize;
    if (size < 512 * 1024 && size > 128 * 1024) byRank = false;
  }
  return byRank;
}

ncclResult_t pcclCeLaunchBatchOpsMultiStream(ncclComm_t comm, struct ncclCeCollArgs* args,
                                             const struct ncclCeBatchOpsParams* params, hggcStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  void* ceBatchHandle = NULL;
  bool dieByRank;
  int dieBegin, dieEnd, queue;

  // Check if there are any operations to perform
  if (params->numOps == 0) {
    return ncclSuccess;
  }

  // Start CE batch profiling
  NCCLCHECK(ncclProfilerStartCeBatchEvent(comm, args, params, stream, &ceBatchHandle));

  dieByRank = pcclCeUseRankPartition(comm, args, ppuDiesNum);

  // Check if we are in a HGGC graph capture
  HGGCCHECKGOTO(hggcEventRecord(comm->ceSyncEvent, stream), ret, fail);
  {
    for (int i = 0; i < params->numOps; i++) {
      ssize_t offset = 0;
      int32_t targetRank = params->targets[i];
      pcclCeAssignPartition(dieByRank, comm->rank, targetRank, comm->nRanks, ppuDiesNum, &dieBegin, &dieEnd, &queue);
      // A single die in the range means this op is carried whole; otherwise it
      // still takes one contiguous slab per die.
      bool whole = (dieEnd - dieBegin) == 1;
      for (int dieId = dieBegin; dieId < dieEnd; dieId++) {
        ssize_t size = 0;
        int streamId = (queue % HG_DMA_RING_PER_DIE) * ppuDiesNum + dieId;
        if (whole) {
          size = params->sizes[i];
        } else {
          pcclCeSplitSize(params->sizes[i], dieId, ppuDiesNum, &size);
        }
        HGGCCHECKGOTO(hggcStreamWaitEvent(comm->ceStreams[streamId], comm->ceSyncEvent), ret, fail);
        if (size >= 0) {
          HGGCCHECKGOTO(hggcMemcpyAsync(
            (void*)((uintptr_t)params->dsts[i] + offset),
            (void*)((uintptr_t)params->srcs[i] + offset),
            size,
            hggcMemcpyDeviceToDevice,
            comm->ceStreams[streamId]), ret, fail);
        }
        HGGCCHECKGOTO(hggcEventRecord(comm->ceEvents[streamId], comm->ceStreams[streamId]), ret, fail);
        offset += size;
      }
    }
    for (int i = 0; i < params->numOps; i++) {
      int32_t targetRank = params->targets[i];
      pcclCeAssignPartition(dieByRank, comm->rank, targetRank, comm->nRanks, ppuDiesNum, &dieBegin, &dieEnd, &queue);
      for (int dieId = dieBegin; dieId < dieEnd; dieId++) {
        int streamId = (queue % HG_DMA_RING_PER_DIE) * ppuDiesNum + dieId;
        HGGCCHECKGOTO(hggcStreamWaitEvent(stream, comm->ceEvents[streamId]), ret, fail);
      }
    }
  }

exit:
  // Stop CE batch profiling - always attempt if started, even on error
  ncclProfilerStopCeBatchEvent(comm, ceBatchHandle, stream);
  return ret;
fail:
  goto exit;
}

static ncclResult_t pcclCeSubmitCopyBatch(void** dsts, void** srcs, size_t* sizes, size_t numOps,
                                          bool useBatchApi, hggcStream_t stream) {
#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
  if (useBatchApi) {
    hggcMemcpyAttributes attr = {};
    attr.srcAccessOrder = hggcMemcpySrcAccessOrderStream;
    attr.flags = hggcMemcpyFlagPreferOverlapWithCompute;
    size_t attrIndex = 0;
    // The API consumes host descriptors during submission; source/destination
    // device buffers remain owned by the collective until stream completion.
#if HGGCRT_VERSION >= 13000
    HGGCCHECK(hggcMemcpyBatchAsync(dsts, srcs, sizes, numOps, &attr, &attrIndex, 1, stream));
#else
    HGGCCHECK(hggcMemcpyBatchAsync(dsts, srcs, sizes, numOps, &attr, &attrIndex, 1, nullptr, stream));
#endif
    return ncclSuccess;
  }
#else
  (void)useBatchApi;
#endif
  // Batch memcpy is unavailable during graph capture and on older drivers.
  for (size_t i = 0; i < numOps; i++) {
    HGGCCHECK(hggcMemcpyAsync(dsts[i], srcs[i], sizes[i], hggcMemcpyDeviceToDevice, stream));
  }
  return ncclSuccess;
}

ncclResult_t ncclCeLaunchBatchOps(ncclComm_t comm, struct ncclCeCollArgs* args,
                                  const struct ncclCeBatchOpsParams* params, hggcStream_t stream,
                                  int dividenNum) {
  ncclResult_t ret = ncclSuccess;
  void* ceBatchHandle = NULL;
  bool useBatchApi = false;
  bool byRank = pcclCeUseRankPartition(comm, args, dividenNum);

  if (params->numOps == 0) return ncclSuccess;
  // Stream groups use [remote partitions][local partitions].
  if (dividenNum < 1 || dividenNum > comm->ceStreamsNum / (comm->nRanks > 1 ? 2 : 1)) {
    return ncclInvalidArgument;
  }

  NCCLCHECK(ncclProfilerStartCeBatchEvent(comm, args, params, stream, &ceBatchHandle));

#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
  if (!ncclCudaGraphValid(comm->planner.capturingGraph)) {
    uint32_t driverVersion;
    NCCLCHECKGOTO(ncclHggcDriverVersion(&driverVersion), ret, fail);
    useBatchApi = driverVersion >= PCCL_HGGC_DRIVER_VERSION(6, 0, 0);
  }
#endif

  // Fork once, then submit copies on the selected stream groups.
  // dividenNum controls both the data partition count and streams per group;
  // the caller configures how these stream slots map to hardware channels.
  HGGCCHECKGOTO(hggcEventRecord(comm->ceSyncEvent, stream), ret, fail);
  // Start local copies first without waiting for their completion.
  for (int local = 1; local >= 0; local--) {
    for (int part = 0; part < dividenNum; part++) {
      // A one-rank communicator has no remote group.
      int streamId = (local && comm->nRanks > 1 ? dividenNum : 0) + part;
      // Bounded host scratch avoids allocations on the submission path. Flush
      // full batches on the same stream if a caller supplies more descriptors.
      void* srcs[NCCL_MAX_LOCAL_RANKS];
      void* dsts[NCCL_MAX_LOCAL_RANKS];
      size_t sizes[NCCL_MAX_LOCAL_RANKS];
      size_t numOps = 0;
      bool active = false;
      for (size_t i = 0; i < params->numOps; i++) {
        if ((params->targets[i] == comm->rank) != (local != 0)) continue;
        int partBegin, partEnd, queue;
        pcclCeAssignPartition(byRank, comm->rank, params->targets[i], comm->nRanks, dividenNum,
                          &partBegin, &partEnd, &queue);
        if (part < partBegin || part >= partEnd) continue;

        ssize_t size = params->sizes[i];
        size_t offset = 0;
        if (partEnd - partBegin > 1) {
          ssize_t stride;
          pcclCeSplitSize(params->sizes[i], 0, dividenNum, &stride);
          pcclCeSplitSize(params->sizes[i], part, dividenNum, &size);
          if (size <= 0) continue;
          offset = (size_t)part * stride;
        }
        if (size <= 0) continue;
        if (!active) {
          HGGCCHECKGOTO(hggcStreamWaitEvent(comm->ceStreams[streamId], comm->ceSyncEvent), ret, fail);
          active = true;
        }
        srcs[numOps] = (void*)((uintptr_t)params->srcs[i] + offset);
        dsts[numOps] = (void*)((uintptr_t)params->dsts[i] + offset);
        sizes[numOps++] = size;
        if (numOps == NCCL_MAX_LOCAL_RANKS) {
          NCCLCHECKGOTO(pcclCeSubmitCopyBatch(dsts, srcs, sizes, numOps, useBatchApi,
                                            comm->ceStreams[streamId]), ret, fail);
          numOps = 0;
        }
      }
      if (numOps != 0) {
        NCCLCHECKGOTO(pcclCeSubmitCopyBatch(dsts, srcs, sizes, numOps, useBatchApi,
                                          comm->ceStreams[streamId]), ret, fail);
      }
      if (active) {
        HGGCCHECKGOTO(hggcEventRecord(comm->ceEvents[streamId], comm->ceStreams[streamId]), ret, fail);
        HGGCCHECKGOTO(hggcStreamWaitEvent(stream, comm->ceEvents[streamId]), ret, fail);
      }
    }
  }

exit:
  // Stop CE batch profiling - always attempt if started, even on error
  ncclProfilerStopCeBatchEvent(comm, ceBatchHandle, stream);
  return ret;
fail:
  goto exit;
}

// On 890P SHM, group copies to reduce per-peer event traffic even with the default ring mapping.
static constexpr bool pcclCeUseGroupedCopies(PPU_TYPE ppuType, pcclICNRemoteDeviceType_t link, bool useOkiRings) {
  return useOkiRings || (ppuType == _ZW_M890P && link == PCCL_ICNLINK_SWITCH);
}

static_assert(pcclCeUseGroupedCopies(_ZW_M890P, PCCL_ICNLINK_SWITCH, false), "890P SHM groups without OKI");
static_assert(!pcclCeUseGroupedCopies(_ZW_M890P, PCCL_ICNLINK_PPU, false) &&
              !pcclCeUseGroupedCopies(_ZW_M890P, PCCL_ICNLINK_UNKNOWN, false),
              "890P needs a switch for non-OKI grouping");
static_assert(!pcclCeUseGroupedCopies(_ZW_M890L, PCCL_ICNLINK_SWITCH, false) &&
              !pcclCeUseGroupedCopies(_PPU_UNKNOWN, PCCL_ICNLINK_SWITCH, false),
              "A switch alone does not enable grouping");
static_assert(pcclCeUseGroupedCopies(_ZW_M890L, PCCL_ICNLINK_SWITCH, true), "OKI retains grouped submission");

ncclResult_t pcclCeLaunchBatchOpsImpl(ncclComm_t comm, struct ncclCeCollArgs* args,
                                      const struct ncclCeBatchOpsParams* params, hggcStream_t stream) {
  if (pcclCeUseGroupedCopies(comm->ppuType, comm->icnRmtType, pcclCeUsesOkiRings(comm))) {
    return ncclCeLaunchBatchOps(comm, args, params, stream, ppuDiesNum);
  }
  return pcclCeLaunchBatchOpsMultiStream(comm, args, params, stream);
}

ncclResult_t ncclCeBroadcast(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  switch (comm->icnRmtType) {
    case PCCL_ICNLINK_SWITCH:
      return pcclCeShmBroadcast(comm, args, stream);
    case PCCL_ICNLINK_PPU:
      return pcclCeDirectBroadcast(comm, args, stream);
    default:
      ERROR("Rank %d has invalid icnRmtType (%s), refusing to launch CE Broadcast",
           comm->rank, comm->icnRmtType == PCCL_ICNLINK_UNKNOWN ? "UNKNOWN" : "INVALID");
      return ncclInvalidUsage;
  }
}

ncclResult_t ncclCeAllGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  switch (comm->icnRmtType) {
    case PCCL_ICNLINK_SWITCH:
      return pcclCeShmAllGather(comm, args, stream);
    case PCCL_ICNLINK_PPU:
      return pcclCeDirectAllGather(comm, args, stream);
    default:
      ERROR("Rank %d has invalid icnRmtType (%s), refusing to launch CE AllGather",
           comm->rank, comm->icnRmtType == PCCL_ICNLINK_UNKNOWN ? "UNKNOWN" : "INVALID");
      return ncclInvalidUsage;
  }
}

ncclResult_t ncclCeAlltoAll(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  switch (comm->icnRmtType) {
    case PCCL_ICNLINK_SWITCH:
      return pcclCeShmAlltoAll(comm, args, stream);
    case PCCL_ICNLINK_PPU:
      return pcclCeDirectAlltoAll(comm, args, stream);
    default:
      ERROR("Rank %d has invalid icnRmtType (%s), refusing to launch CE AlltoAll",
           comm->rank, comm->icnRmtType == PCCL_ICNLINK_UNKNOWN ? "UNKNOWN" : "INVALID");
      return ncclInvalidUsage;
  }
}

ncclResult_t ncclCeScatter(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  switch (comm->icnRmtType) {
    case PCCL_ICNLINK_SWITCH:
      return pcclCeShmScatter(comm, args, stream);
    case PCCL_ICNLINK_PPU:
      return pcclCeDirectScatter(comm, args, stream);
    default:
      ERROR("Rank %d has invalid icnRmtType (%s), refusing to launch CE Scatter",
           comm->rank, comm->icnRmtType == PCCL_ICNLINK_UNKNOWN ? "UNKNOWN" : "INVALID");
      return ncclInvalidUsage;
  }
}

ncclResult_t ncclCeGather(ncclComm_t comm, struct ncclCeCollArgs* args, hggcStream_t stream) {
  switch (comm->icnRmtType) {
    case PCCL_ICNLINK_SWITCH:
      return pcclCeShmGather(comm, args, stream);
    case PCCL_ICNLINK_PPU:
      return pcclCeDirectGather(comm, args, stream);
    default:
      ERROR("Rank %d has invalid icnRmtType (%s), refusing to launch CE Gather",
           comm->rank, comm->icnRmtType == PCCL_ICNLINK_UNKNOWN ? "UNKNOWN" : "INVALID");
      return ncclInvalidUsage;
  }
}

ncclResult_t ncclLaunchCeColl(ncclComm_t comm, struct ncclKernelPlan* plan) {
  ncclResult_t ret = ncclSuccess;
  hggcStream_t stream = comm->planner.streams->stream;
  struct ncclCeCollArgs* args = &plan->ceCollArgs;
  // Same aggregation granularity as ncclLaunchKernel: one hgtx range per group.
  struct pcclHgtxInfo hgtxCeCollInfo = pcclHgtxInfo(comm->hgtxMessage);

  // Start CE collective profiling
  NCCLCHECKGOTO(ncclProfilerStartCeCollEvent(comm, args, stream), ret, fail);

  switch (args->func) {
    case ncclFuncBroadcast:
      NCCLCHECKGOTO(ncclCeBroadcast(comm, args, stream), ret, fail);
      break;
    case ncclFuncAllGather:
#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
      if (ceOkiAllGatherSupported && pcclParamCeOkiEnableAg() == 1 && comm->okiSupport && !plan->persistent) {
        NCCLCHECKGOTO(pcclCeOkiAllGather(comm, args, stream), ret, fail);
      } else
#endif
      {
        NCCLCHECKGOTO(ncclCeAllGather(comm, args, stream), ret, fail);
      }
      break;
    case ncclFuncAlltoAll:
      NCCLCHECKGOTO(ncclCeAlltoAll(comm, args, stream), ret, fail);
      break;
    case ncclFuncScatter:
      NCCLCHECKGOTO(ncclCeScatter(comm, args, stream), ret, fail);
      break;
    case ncclFuncGather:
      NCCLCHECKGOTO(ncclCeGather(comm, args, stream), ret, fail);
      break;
    case ncclFuncAllReduce:
#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
      if (comm->okiSupport) {
        NCCLCHECKGOTO(pcclCeOkiAllReduce(comm, args, stream), ret, fail);
        break;
      }
#endif
      // ncclCeAvailable admits AllReduce only on the OKI path.
      ret = ncclInvalidUsage;
      break;
    case ncclFuncReduceScatter:
#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 2, 0)
      if (comm->okiSupport) {
        NCCLCHECKGOTO(pcclCeOkiReduceScatter(comm, args, stream), ret, fail);
        break;
      }
#endif
      // ncclCeAvailable admits ReduceScatter only on the OKI path.
      ret = ncclInvalidUsage;
      break;
    default:
      ret = ncclInvalidUsage;
  }

exit:
  // Stop CE collective profiling - always attempt if started, even on error
  ncclProfilerStopCeCollEvent(comm, args, stream);
  return ret;
fail:
  goto exit;
}
