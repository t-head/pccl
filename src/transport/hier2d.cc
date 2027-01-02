/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

// Hier2D: opt-in 2D rail-aligned hierarchical Ring for multi-node AG/RS/AR
// (PCCL_HIER_AG_RS=1). Decomposes N x L ranks into L parallel same-rail
// inter-node rings pipelined with intra-node ICN rings, cutting inter-node
// traffic to L*(N-1)/(N*L-1) of a flat 1D ring without altering native paths.

#include "comm.h"
#include "transport.h"
#include "bootstrap.h"
#include "graph.h"
#include "graph/topo.h"
#include "p2p.h"
#include "proxy.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <strings.h>
#include <vector>

PCCL_PARAM(Hier2dLlEnable, "HIER2D_LL_ENABLE", 1);

// Target 1024 B payload per rank per channel (one 128-thread LL trip) before scaling
// channels (powers of two up to HIER2D_LL_MAX_CHANNELS = 8, bounding pinned HOSTMEM to
// <= 8 MiB/rank), capping single-grid LL payload at 8192 B (bounded by LL FIFO slot).
#define HIER2D_LL_TARGET_CHUNK_BYTES 1024
#define HIER2D_LL_MAX_CHUNK_BYTES    8192
#define HIER2D_LL_MAX_CHANNELS       8

static int hier2dNetSimpleBuffSize(ncclComm_t comm) {
  return pcclNetLocalCompactBuffSize(comm);
}

static size_t hier2dLlMaxChunkBytes(ncclComm_t comm) {
  const int stepBytes = comm->buffSizes[NCCL_PROTO_LL] / NCCL_STEPS;
  const int stepLines = stepBytes / (int)sizeof(union ncclLLFifoLine);
  const size_t slotPayload = (size_t)std::max(0, stepLines) * sizeof(uint64_t);
  const size_t capBytes = std::min<size_t>(slotPayload, HIER2D_LL_MAX_CHUNK_BYTES);
  return std::max<size_t>(sizeof(uint64_t), (capBytes / sizeof(uint64_t)) * sizeof(uint64_t));
}

static int hier2dLlChannels(ncclComm_t comm, size_t nBytes) {
  const int maxCh = comm->hier2d.llChannels > 0 ? comm->hier2d.llChannels : 1;
  const size_t lanesNeed = DIVUP(nBytes, (size_t)HIER2D_LL_TARGET_CHUNK_BYTES);
  const int chNeed = (int)DIVUP(lanesNeed, (size_t)std::max(1, comm->nRanks));
  int ch = 1;
  while (ch < maxCh && ch < chNeed) ch <<= 1;
  return std::min(maxCh, ch);
}

size_t pcclHier2dLlSingleGridBytes(ncclComm_t comm, int nChannels) {
  const int ch = std::max(1, nChannels);
  return (size_t)ch * (size_t)std::max(1, comm->nRanks) * hier2dLlMaxChunkBytes(comm);
}

static int hier2dTaskChannels(ncclComm_t comm, const struct ncclTaskColl* task, size_t nBytes) {
  if (task->protocol == NCCL_PROTO_LL) {
    return hier2dLlChannels(comm, nBytes);
  }
  const int fullCh = comm->hier2d.nChannels > 0 ? comm->hier2d.nChannels : comm->nChannels;
  if (comm->hier2d.baseRings > 0 && fullCh >= 2 * comm->hier2d.baseRings &&
      task->func == ncclFuncAllGather) {
    const int netBuff = comm->hier2d.netBuffSize > 0 ? comm->hier2d.netBuffSize : hier2dNetSimpleBuffSize(comm);
    const size_t stepSize = (size_t)(netBuff / NCCL_STEPS);
    const size_t fullGridBytes = (size_t)fullCh * (size_t)comm->nRanks * stepSize;
    // For medium AllGather payloads where fullCh splits each lane too finely, run one
    // balanced pass over the first hier2d.baseRings base cycles with zero extra setup.
    if (nBytes >= fullGridBytes / 8 && nBytes <= fullGridBytes + fullGridBytes / 4) {
      return comm->hier2d.baseRings;
    }
  } else if (comm->hier2d.baseRings == 0 && fullCh >= 16 && (fullCh % 2) == 0) {
    // On high-channel switch fabrics (e.g. 16/32ch), halve channels when per-lane slice
    // falls below 128 KiB so each active rail keeps larger RDMA chunks across the first half
    // of duplicated channels.
    constexpr size_t kMinFullChLaneBytes = 128 * 1024;
    if (nBytes < (size_t)fullCh * (size_t)comm->nRanks * kMinFullChLaneBytes) {
      return fullCh / 2;
    }
  }
  return fullCh;
}

bool pcclHier2dIsValidConfig(ncclComm_t comm, const struct ncclTaskColl* info, int nChannels) {
  if (!comm->hier2d.enabled || !(comm->runtimeConn || comm->hier2d.connected)) return false;
  if (info->func < 0 || info->func >= NCCL_NUM_FUNCTIONS ||
      !(comm->hier2d.allowedFuncMask & (1u << info->func))) return false;
  if (info->nThreads <= 0 || (info->nThreads % WARP_SIZE) != 0) return false;
  if (info->protocol < 0 || info->protocol >= NCCL_NUM_PROTOCOLS) return false;
  if (comm->bandwidths[info->func][NCCL_ALGO_HIER2D][info->protocol] <= 0.0f) return false;

  if (info->protocol == NCCL_PROTO_LL) {
    return comm->hier2d.llEnabled &&
        (info->func == ncclFuncAllGather || info->func == ncclFuncReduceScatter) &&
        nChannels >= 1 && nChannels <= comm->hier2d.llChannels &&
        info->nThreads >= 2 * WARP_SIZE && info->nThreads <= NCCL_LL_MAX_NTHREADS;
  }
  const int fullCh = comm->hier2d.nChannels > 0 ? comm->hier2d.nChannels : comm->nChannels;
  const bool chOk = (nChannels == fullCh) ||
      (comm->hier2d.baseRings > 0 && nChannels == comm->hier2d.baseRings) ||
      (comm->hier2d.baseRings == 0 && fullCh >= 16 && (fullCh % 2) == 0 && nChannels == fullCh / 2);
  const bool protoOk = (info->protocol == NCCL_PROTO_SIMPLE_BULK) ||
      (info->protocol == NCCL_PROTO_SIMPLE_BULK_AR && comm->minCompCap >= 89);
  return protoOk && chOk && info->nThreads >= 3 * WARP_SIZE && info->nThreads <= NCCL_MAX_NTHREADS;
}

ncclResult_t pcclHier2dGetAlgoInfo(ncclComm_t comm, struct ncclTaskColl* info) {
  info->nChannels = (info->nChannels > 0) ? info->nChannels : hier2dTaskChannels(comm, info, info->nBytes);
  if (info->protocol == NCCL_PROTO_LL) {
    const size_t lanes = (size_t)info->nChannels * (size_t)std::max(1, comm->nRanks);
    const size_t chunkBytes = DIVUP(info->nBytes, lanes);
    int nt = 128;
    if (chunkBytes > 2 * HIER2D_LL_TARGET_CHUNK_BYTES) {
      nt = NCCL_LL_MAX_NTHREADS;
    } else if (chunkBytes > HIER2D_LL_TARGET_CHUNK_BYTES) {
      nt = 256;
    }
    info->nThreads = std::min(nt, comm->maxThreads[NCCL_ALGO_HIER2D][NCCL_PROTO_LL]);
    return ncclSuccess;
  }
  info->nThreads = comm->maxThreads[NCCL_ALGO_HIER2D][info->protocol] + WARP_SIZE;
  return ncclSuccess;
}

ncclResult_t pcclHier2dCalcCollChunking(
    ncclComm_t comm, const struct ncclTaskColl* task, int nChannels, size_t nBytes,
    size_t* outLastChunkSize, struct ncclProxyOp* proxyOp) {
  const bool isAR = (task->func == ncclFuncAllReduce);
  const int nstepsPerLoop = (isAR ? 2 : 1) * (comm->nNodes - 1);
  const int nchunksPerLoop = comm->nRanks;
  const int netBuff = comm->hier2d.netBuffSize > 0 ? comm->hier2d.netBuffSize : hier2dNetSimpleBuffSize(comm);
  const int stepSize = (task->protocol == NCCL_PROTO_LL)
      ? (comm->buffSizes[NCCL_PROTO_LL] / NCCL_STEPS)
      : (netBuff / NCCL_STEPS);
  const size_t elemBytes = ncclTypeSize(task->datatype);
  const size_t lanes = (size_t)nChannels * nchunksPerLoop;
  if (lanes == 0 || elemBytes == 0) return ncclInvalidArgument;

  int proxyChunkSize = 0;
  size_t lastChunkSize = 0;
  size_t loops = 0;
  int maxSteps = 0;

  if (task->protocol == NCCL_PROTO_LL) {
    if (isAR) return ncclInternalError;
    const size_t maxChunkBytes = hier2dLlMaxChunkBytes(comm);
    const size_t chunkBytes = std::min(
        maxChunkBytes, ROUNDUP(std::max<size_t>(DIVUP(nBytes, lanes), sizeof(uint64_t)), sizeof(uint64_t)));
    proxyChunkSize = (int)(chunkBytes * 2);
    lastChunkSize = chunkBytes / elemBytes;
    loops = (nBytes == 0) ? 0 : DIVUP(nBytes, lanes * chunkBytes);
    maxSteps = std::max(nstepsPerLoop, comm->localRanks - 1);
  } else {
    // Size per-channel RDMA chunk to match the rail NIC BDP (~175 us, floor 4 MiB):
    //   24 GB/s @ 16ch -> 256 KiB (4 MiB),  24 GB/s @ 32ch -> 128 KiB (4 MiB),
    //   48 GB/s @ 32ch -> 256 KiB (8 MiB),  12 GB/s @ 14ch -> 256 KiB (3.5 MiB).
    // Leave 16B headroom in the FIFO slot only when the per-rank stride is not 4B-aligned
    // so device kernels can shift the slot offset to match user alignment for 512B bulk ops.
    constexpr size_t kMinChunkBytes = 128 * 1024;
    constexpr size_t kMinInflightPerRailBytes = 4 * 1024 * 1024;
    const bool unalignedStride = !isAR && (((task->count * elemBytes) & 3) != 0);
    const size_t align = (!unalignedStride && stepSize >= 4096) ? 4096 : 16;
    const size_t maxChunk = unalignedStride ? (size_t)(stepSize - 16) : (size_t)stepSize;
    size_t bdpInflight = kMinInflightPerRailBytes;
    if (comm->hier2d.perGpuNetBw > 0.0f) {
      const size_t netBdp = (size_t)(comm->hier2d.perGpuNetBw * 175000.0f);
      if (netBdp > bdpInflight) bdpInflight = netBdp;
    }
    const size_t rawBdpChunk = (nChannels > 0) ? (bdpInflight / (size_t)nChannels) : maxChunk;
    const size_t bdpChunk = (rawBdpChunk >= kMinChunkBytes) ? (rawBdpChunk & ~(align - 1)) : kMinChunkBytes;
    const size_t chunkBytes = std::min<size_t>(maxChunk, std::max<size_t>(kMinChunkBytes, bdpChunk));
    proxyChunkSize = (int)chunkBytes;
    lastChunkSize = chunkBytes / elemBytes;
    const size_t loopBytes = lanes * chunkBytes;
    if (loopBytes == 0) return ncclInvalidArgument;
    loops = DIVUP(nBytes, loopBytes);
    maxSteps = std::max(nstepsPerLoop, (isAR ? 2 : 1) * (comm->localRanks - 1));
  }

  if (loops > (size_t)INT_MAX / std::max(1, maxSteps)) return ncclInvalidArgument;

  if (comm->rank == 0) {
    VERBOSE(NCCL_COLL, "Coll %d, size %ld -> nChannels: %d nThreads: %d, chunkSize %d (algo %d proto %d)\n",
        task->func, nBytes, nChannels, task->nThreads, proxyChunkSize, task->algorithm, task->protocol);
  }

  proxyOp->nsteps = nstepsPerLoop * (int)loops;
  proxyOp->sliceSteps = 1;
  proxyOp->chunkSteps = 1;
  proxyOp->chunkSize = proxyChunkSize;
  proxyOp->protocol = task->protocol;
  proxyOp->algorithm = task->algorithm;
  proxyOp->collAPI = task->func;
  proxyOp->nChannels = nChannels;
  proxyOp->nPeers = 1;
  proxyOp->dtype = task->datatype;
  proxyOp->redOp = ncclNumOps;
  proxyOp->pattern = ncclPatternHier2DRing;
  proxyOp->root = task->root;
  proxyOp->peer = task->root;
  proxyOp->nbytes = stepSize;

  TRACE(NCCL_COLL,"opCount %lx slicesteps %d spl %d cpl %d nbytes %zi -> protocol %d nchannels %d nthreads %d, nloops %d nsteps %d chunksize %d comm %p",
      proxyOp->opCount, proxyOp->sliceSteps, nstepsPerLoop, nchunksPerLoop, nBytes, task->protocol, nChannels, task->nThreads,
      (int)loops, proxyOp->nsteps, proxyChunkSize, comm);
  *outLastChunkSize = lastChunkSize;
  return ncclSuccess;
}

static void resetHier2DState(ncclComm_t comm) {
  comm->hier2d.enabled = false;
  comm->hier2d.connected = false;
  comm->hier2d.llEnabled = false;
  comm->hier2d.allowedFuncMask = 0u;
  comm->hier2d.nChannels = 0;
  comm->hier2d.llChannels = 0;
  comm->hier2d.baseRings = 0;
  comm->hier2d.netBuffSize = 0;
  comm->hier2d.perGpuNetBw = 0.0f;
  comm->hier2d.perGpuIcnBw = 0.0f;
  comm->hier2d.bwGainRatio = 0.0f;
}

static bool isDirectIcnPair(ncclComm_t comm, int rA, int rB) {
  const uint64_t myHostHash = comm->peerInfo[comm->rank].hostHash;
  if (comm->peerInfo[rA].hostHash == myHostHash && comm->peerInfo[rB].hostHash == myHostHash) {
    int gA = -1, gB = -1;
    if (ncclTopoRankToIndex(comm->topo, rA, &gA) != ncclSuccess ||
        ncclTopoRankToIndex(comm->topo, rB, &gB) != ncclSuccess) {
      return false;
    }
    return comm->topo->nodes[GPU].nodes[gA].paths[GPU][gB].type <= PATH_NVL;
  }
  return comm->MNNVL && comm->rankToNode[rA] == comm->node && comm->rankToNode[rB] == comm->node;
}

// Key each rank within a logical node (single host or multi-host MNNVL clique) by
// (hostSlotWithinNode, hgmlDev) so inter-node rails pair 1-to-1 across single-host
// 8/16-device nodes as well as multi-host ICN domains.
static bool buildHier2DRailMap(
    ncclComm_t comm, int nNodes, int L,
    std::vector<uint64_t>& railKeys, std::vector<int>& nodeRailToRank,
    std::vector<int>& rankToRailIdx, int* myRailIdx) {
  auto computeNodeKeys = [&](int n, std::vector<uint64_t>& keys) -> bool {
    std::vector<uint64_t> hostHashes;
    keys.resize(L);
    for (int l = 0; l < L; l++) {
      const int r = comm->nodeRanks[n].localRankToRank[l];
      const uint64_t hh = comm->peerInfo[r].hostHash;
      int hIdx = -1;
      for (int h = 0; h < (int)hostHashes.size(); h++) {
        if (hostHashes[h] == hh) { hIdx = h; break; }
      }
      if (hIdx < 0) {
        hIdx = (int)hostHashes.size();
        hostHashes.push_back(hh);
      }
      const uint64_t key = ((uint64_t)(uint32_t)hIdx << 32) | (uint32_t)comm->peerInfo[r].hgmlDev;
      for (int k = 0; k < l; k++) {
        if (keys[k] == key) return false;
      }
      keys[l] = key;
    }
    return true;
  };

  if (!computeNodeKeys(0, railKeys)) return false;
  nodeRailToRank.assign((size_t)nNodes * L, -1);
  rankToRailIdx.assign((size_t)comm->nRanks, -1);
  *myRailIdx = -1;

  for (int n = 0; n < nNodes; n++) {
    std::vector<uint64_t> keys;
    if (!computeNodeKeys(n, keys)) return false;
    for (int l = 0; l < L; l++) {
      const int r = comm->nodeRanks[n].localRankToRank[l];
      int idx = -1;
      for (int k = 0; k < L; k++) {
        if (railKeys[k] == keys[l]) { idx = k; break; }
      }
      if (idx < 0 || nodeRailToRank[n * L + idx] != -1) return false;
      nodeRailToRank[n * L + idx] = r;
      rankToRailIdx[r] = idx;
      if (r == comm->rank) *myRailIdx = idx;
    }
  }
  if (*myRailIdx < 0) return false;
  for (int n = 0; n < nNodes; n++) {
    const int nNext = (n + 1) % nNodes;
    for (int idx = 0; idx < L; idx++) {
      const int rA = nodeRailToRank[n * L + idx];
      const int rB = nodeRailToRank[nNext * L + idx];
      if (rA < 0 || rB < 0 || rA == rB ||
          comm->peerInfo[rA].hostHash == comm->peerInfo[rB].hostHash) {
        return false;
      }
    }
  }
  return true;
}

static bool extractHier2DIntraRing(ncclComm_t comm, int channelId, int L, int* intraOrder) {
  const int nRanks = comm->nRanks;
  const int* order = comm->channels[channelId].ring.userRanks;
  if (!order || order[0] != comm->rank) return false;

  int back = 0;
  while (back < L - 1 && comm->rankToNode[order[(nRanks - 1 - back) % nRanks]] == comm->node) {
    back++;
  }
  const int headIdx = (nRanks - back) % nRanks;
  int intraSeg[MAX_GPUS_PER_NODE];
  int myPos = -1;
  for (int i = 0; i < L; i++) {
    const int r = order[(headIdx + i) % nRanks];
    if (comm->rankToNode[r] != comm->node) return false;
    for (int k = 0; k < i; k++) {
      if (intraSeg[k] == r) return false;
    }
    intraSeg[i] = r;
    if (r == comm->rank) myPos = i;
  }
  if (myPos < 0) return false;
  for (int j = 0; j < L; j++) {
    intraOrder[j] = intraSeg[(myPos + j) % L];
  }
  return true;
}

// Minimum estimated steady-state Hier2D/Ring speedup required for automatic enablement.
// Below 1.08x (e.g. ICN-bound multi-host MNNVL domains where per-domain NET >= per-GPU ICN),
// Hier2D cannot materially beat flat Ring after accounting for 2D phase overhead and extra buffers.
static constexpr float kHier2DMinBwGain = 1.08f;
static constexpr uint32_t kHier2DSupportedFuncMask =
    (1u << ncclFuncAllGather) | (1u << ncclFuncReduceScatter) | (1u << ncclFuncAllReduce);

// Parse PCCL_ALGO for explicit positive Hier2D selections per collective (e.g.
// "Hier2D" or "AllGather:Hier2D"), ignoring exclusions such as "^Ring,Tree".
// Mirrors ncclParseList's last-matching-entry-wins precedence.
static uint32_t parseHier2DExplicitForceMask() {
  const char* str = pcclGetEnvWithDualPrefix("PCCL_ALGO");
  if (!str) return 0u;
  uint32_t forcedMask = 0u;
  char* fullStr = strdup(str);
  if (!fullStr) return 0u;
  char* tmpFull = nullptr;
  for (char* tok = strtok_r(fullStr, ";", &tmpFull); tok != nullptr; tok = strtok_r(nullptr, ";", &tmpFull)) {
    char* colon = strchr(tok, ':');
    const char* prefix = nullptr;
    char* elemList = tok;
    if (colon != nullptr) {
      *colon = '\0';
      prefix = tok;
      elemList = colon + 1;
    }
    uint32_t prefixMask = 0u;
    for (int f = 0; f < NCCL_NUM_FUNCTIONS; f++) {
      if (!(kHier2DSupportedFuncMask & (1u << f))) continue;
      if (prefix == nullptr || strcasecmp(prefix, ncclFuncStr[f]) == 0) {
        prefixMask |= (1u << f);
      }
    }
    if (prefixMask == 0u) continue;
    if (elemList[0] == '^') {
      // Exclusion restores defaults minus excluded algorithms; not a positive Hier2D force.
      forcedMask &= ~prefixMask;
      continue;
    }
    bool hasHier2D = false;
    char* tmpElem = nullptr;
    for (char* elem = strtok_r(elemList, ",", &tmpElem); elem != nullptr; elem = strtok_r(nullptr, ",", &tmpElem)) {
      if (strcasecmp(elem, ncclAlgoStr[NCCL_ALGO_HIER2D]) == 0) {
        hasHier2D = true;
        break;
      }
    }
    if (hasHier2D) forcedMask |= prefixMask;
    else forcedMask &= ~prefixMask;
  }
  free(fullStr);
  return forcedMask;
}

static void checkHier2DAlgoPolicy(
    ncclComm_t comm, uint32_t* enabledFuncMaskOut, uint32_t* forcedFuncMaskOut) {
  uint32_t enabledMask = 0u;
  for (int f = 0; f < NCCL_NUM_FUNCTIONS; f++) {
    if (!(kHier2DSupportedFuncMask & (1u << f))) continue;
    if (comm->algoEnable[f * NCCL_NUM_ALGORITHMS + NCCL_ALGO_HIER2D] != ncclTuningDisable) {
      enabledMask |= (1u << f);
    }
  }
  *enabledFuncMaskOut = enabledMask;
  *forcedFuncMaskOut = enabledMask & parseHier2DExplicitForceMask();
}

// On direct point-to-point multi-link ICN topologies (no ICNSwitch), search this node's
// own pure direct-ICN (PATH_NVL) intra-node rings locally into comm->graphs[NCCL_ALGO_HIER2D]
// so each node balances all physical ICN links without cross-node topology broadcast.
static uint8_t searchLocalHier2DIntraGraph(ncclComm_t comm) {
  struct ncclTopoGraph* intraGraph = &comm->graphs[NCCL_ALGO_HIER2D];
  memset(intraGraph, 0, sizeof(*intraGraph));
  if (!comm->topo || comm->MNNVL || comm->icnRmtType == PCCL_ICNLINK_SWITCH) return 0;
  if (comm->graphs[NCCL_ALGO_RING].typeIntra > PATH_NVB) return 0;

  const int L = comm->topo->nodes[GPU].count;
  const int maxBase = MAXCHANNELS / 2;
  if (L < 2 || L > MAX_GPUS_PER_NODE || L >= comm->nRanks || comm->nChannels <= 0) return 0;

  intraGraph->id = 0;
  intraGraph->pattern = NCCL_TOPO_PATTERN_RING;
  intraGraph->minChannels = 1;
  intraGraph->maxChannels = std::min(maxBase, comm->nChannels);

  const int savedIcnFC = comm->topo->icnFullyConnected;
  const float savedMaxW = comm->topo->maxWidth;
  const float savedTotW = comm->topo->totalWidth;
  const float savedNetW = comm->topo->totalNetWidth;
  comm->topo->icnFullyConnected = 1;
  ncclResult_t sRet = ncclTopoSearchInit(comm->topo);
  if (sRet == ncclSuccess) sRet = ncclTopoCompute(comm->topo, intraGraph);
  comm->topo->icnFullyConnected = savedIcnFC;
  comm->topo->maxWidth = savedMaxW;
  comm->topo->totalWidth = savedTotW;
  comm->topo->totalNetWidth = savedNetW;

  std::vector<std::vector<int>> uniqRings;
  if (sRet == ncclSuccess && intraGraph->nGraphChannels > 0) {
    const int nBase = std::min(intraGraph->nGraphChannels, maxBase);
    for (int u = 0; u < nBase; u++) {
      const int* raw = intraGraph->intra + u * L;
      std::vector<int> gpuIdx(L, -1);
      std::vector<bool> seen(L, false);
      bool valid = true;
      int minPos = 0;
      for (int j = 0; j < L; j++) {
        int g = -1;
        if (ncclTopoRankToIndex(comm->topo, raw[j], &g) != ncclSuccess || g < 0 || g >= L || seen[g]) {
          valid = false;
          break;
        }
        seen[g] = true;
        gpuIdx[j] = g;
        if (raw[j] < raw[minPos]) minPos = j;
      }
      if (!valid) continue;
      for (int j = 0; j < L; j++) {
        if (comm->topo->nodes[GPU].nodes[gpuIdx[j]].paths[GPU][gpuIdx[(j + 1) % L]].type > PATH_NVL) {
          valid = false;
          break;
        }
      }
      if (!valid) continue;
      std::vector<int> canon(L);
      for (int j = 0; j < L; j++) canon[j] = raw[(minPos + j) % L];
      if (std::find(uniqRings.begin(), uniqRings.end(), canon) == uniqRings.end()) {
        uniqRings.push_back(std::move(canon));
      }
    }
  }
  const int nUniq = (int)uniqRings.size();
  for (int u = 0; u < nUniq; u++) {
    memcpy(intraGraph->intra + u * L, uniqRings[u].data(), (size_t)L * sizeof(int));
  }
  intraGraph->nGraphChannels = nUniq;
  intraGraph->nChannels = nUniq;
  if (comm->rank == 0) {
    INFO(NCCL_INIT, "Hier2DRing local intra-search: ret %d validUniq %d speedIntra %.1f typeIntra %d",
         (int)sRet, nUniq, intraGraph->speedIntra, intraGraph->typeIntra);
  }
  return (uint8_t)nUniq;
}

// Gather host-local Hier2D readiness (direct bidirectional local GDRDMA, non-memcpy
// P2P), local direct-ICN base ring count, and per-GPU NET/ICN bandwidth estimates during
// AllGather3 so pcclPrepareHier2D needs zero extra collective round-trips.
void pcclHier2dGatherLocalInfo(
    ncclComm_t comm, int64_t myNetId,
    uint8_t* eligibleOut, uint8_t* baseRingsOut,
    float* perGpuNetBwOut, float* perGpuIcnBwOut) {
  *eligibleOut = 0;
  *baseRingsOut = 0;
  *perGpuNetBwOut = 0.0f;
  *perGpuIcnBwOut = 0.0f;
  if (!comm || !comm->topo || usingMemcpy()) return;

  int myNetDev = -1;
  int gdrSend = 0, gdrRecv = 0;
  if (myNetId < 0 ||
      ncclTopoIdToNetDev(comm->topo, myNetId, &myNetDev) != ncclSuccess || myNetDev < 0 ||
      ncclTopoCheckGdr(comm->topo, comm->rank, myNetId, 1, &gdrSend, false) != ncclSuccess || !gdrSend ||
      ncclTopoCheckGdr(comm->topo, comm->rank, myNetId, 0, &gdrRecv, false) != ncclSuccess || !gdrRecv) {
    return;
  }
  *eligibleOut = (pcclParamHier2dLlEnable() != 0) ? 0x3u : 0x1u;
  *baseRingsOut = searchLocalHier2DIntraGraph(comm);

  int myGpuIdx = -1;
  if (ncclTopoRankToIndex(comm->topo, comm->rank, &myGpuIdx) != ncclSuccess || myGpuIdx < 0) return;
  const struct ncclTopoNode* myGpu = comm->topo->nodes[GPU].nodes + myGpuIdx;
  float perGpuIcnBw = 0.0f;
  for (int l = 0; l < myGpu->nlinks; l++) {
    if (myGpu->links[l].type == LINK_NVL) perGpuIcnBw += myGpu->links[l].width;
  }
  if (perGpuIcnBw <= 0.0f) return;

  // Aggregate local-host GDR NET bandwidth per parent NIC, capped by each NIC's PCIe link.
  const int mySystemId = comm->topo->systemId;
  const struct ncclTopoNodeSet& nics = comm->topo->nodes[NIC];
  float localHostNetBw = 0.0f;
  float myLocalNetBw = 0.0f;
  for (int i = 0; i < nics.count; i++) {
    const struct ncclTopoNode* nic = nics.nodes + i;
    if (NCCL_TOPO_ID_SYSTEM_ID(nic->id) != mySystemId) continue;
    float pciMax = 0.0f;
    float nicNetSum = 0.0f;
    float myPortBw = 0.0f;
    for (int l = 0; l < nic->nlinks; l++) {
      const struct ncclTopoLink& lk = nic->links[l];
      if (lk.type == LINK_PCI) {
        pciMax = std::max(pciMax, lk.width);
      } else if (lk.type == LINK_NET && lk.remNode && lk.remNode->type == NET &&
                 lk.remNode->net.gdrSupport && lk.remNode->net.width > 0.0f) {
        nicNetSum += lk.remNode->net.width;
        if (lk.remNode->net.dev == myNetDev) myPortBw = std::max(myPortBw, lk.remNode->net.width);
      }
    }
    const float nicEffBw = (pciMax > 0.0f) ? std::min(nicNetSum, pciMax) : nicNetSum;
    localHostNetBw += nicEffBw;
    if (myPortBw > 0.0f) {
      myLocalNetBw = std::max(myLocalNetBw, (pciMax > 0.0f) ? std::min(myPortBw, pciMax) : myPortBw);
    }
  }
  if (localHostNetBw <= 0.0f) return;

  int sameHostRanks = 0;
  const uint64_t myHostHash = comm->peerInfo[comm->rank].hostHash;
  for (int r = 0; r < comm->nRanks; r++) {
    if (comm->peerInfo[r].hostHash == myHostHash) sameHostRanks++;
  }
  const int hostGpus = std::max(comm->hgmlDeviceCount, std::max(1, sameHostRanks));
  float perGpuNetBw = localHostNetBw / (float)hostGpus;
  if (myLocalNetBw > 0.0f) perGpuNetBw = std::min(perGpuNetBw, myLocalNetBw);
  if (perGpuNetBw <= 0.0f) return;

  *perGpuNetBwOut = perGpuNetBw;
  *perGpuIcnBwOut = perGpuIcnBw;
}

// Estimate steady-state Hier2D/Ring speedup under the dual min(NET, ICN) bottleneck:
//   Ring_bw   = min(B_domain_net, B_gpu_icn)
//   Hier2D_bw = min(B_domain_net * (NL-1)/(L*(N-1)), B_gpu_icn * (NL-1)/((L-1)*N))
// NET-bound multi-node domains gain up to ~(NL-1)/(L*(N-1)); ICN-bound supernodes
// (where B_domain_net >= B_gpu_icn) gain at most (NL-1)/((L-1)*N) and are gated off
// automatically unless explicitly forced per collective via PCCL_ALGO.
static bool estimateHier2DBwGain(
    int nNodes, int L, float perGpuNetBw, float perGpuIcnBw,
    float* domainNetBwOut, float* bwGainOut) {
  *domainNetBwOut = 0.0f;
  *bwGainOut = 0.0f;
  if (nNodes < 2 || L < 2 || perGpuNetBw <= 0.0f || perGpuIcnBw <= 0.0f) return false;
  const float domainNetBw = perGpuNetBw * (float)L;
  const float nRanksF = (float)nNodes * (float)L;
  const float railGain = (nRanksF - 1.0f) / ((float)L * (float)(nNodes - 1));
  const float icnGain = (nRanksF - 1.0f) / ((float)(L - 1) * (float)nNodes);
  const float ringBw = std::min(domainNetBw, perGpuIcnBw);
  const float hierBw = std::min(domainNetBw * railGain, perGpuIcnBw * icnGain);
  *domainNetBwOut = domainNetBw;
  *bwGainOut = hierBw / ringBw;
  return true;
}

// Hard applicability prerequisites (globally aligned via AllGather3 + uniform PCCL config):
// - Uniform multi-node geometry: 2 <= N <= NCCL_STEPS nodes, L >= 2 local ranks per node
// - Intra-node ICN connectivity, at least one supported collective enabled via PCCL_ALGO,
//   and 16B-aligned SIMPLE/SIMPLE_BULK FIFO buffer geometry.
static bool checkHier2DPrerequisites(
    ncclComm_t comm, uint32_t* enabledFuncMaskOut, uint32_t* forcedFuncMaskOut) {
  const int nNodes = comm->nNodes;
  const int L = comm->localRanks;
  const int nRanks = comm->nRanks;
  const int nChannels = comm->nChannels;
  const int buffSimple = comm->buffSizes[NCCL_PROTO_SIMPLE];

  checkHier2DAlgoPolicy(comm, enabledFuncMaskOut, forcedFuncMaskOut);

  bool ok = (*enabledFuncMaskOut != 0u) &&
            nNodes >= 2 && nNodes <= NCCL_STEPS &&
            comm->node >= 0 && comm->node < nNodes &&
            L >= 2 && L <= MAX_GPUS_PER_NODE &&
            comm->maxLocalRanks == L &&
            nRanks == nNodes * L &&
            nChannels > 0 && nChannels <= MAXCHANNELS &&
            comm->graphs[NCCL_ALGO_RING].typeIntra <= PATH_NVB &&
            comm->topo != nullptr &&
            comm->sharedRes != nullptr &&
            comm->proxyState != nullptr &&
            comm->topParentRanks != nullptr &&
            buffSimple >= NCCL_STEPS * 32 && (buffSimple % (NCCL_STEPS * 16)) == 0 &&
            buffSimple == comm->buffSizes[NCCL_PROTO_SIMPLE_BULK];

  for (int n = 0; ok && n < nNodes; n++) {
    if (comm->nodeRanks[n].localRanks != L) ok = false;
  }
  return ok;
}

// Read this node's locally searched direct-ICN base rings from comm->graphs[NCCL_ALGO_HIER2D],
// rotated to start at comm->rank with canonical rail signatures for table deduplication.
static void extractSearchedHier2DIntraRings(
    ncclComm_t comm, const std::vector<int>& rankToRailIdx,
    std::vector<std::vector<int>>& searchedOrders,
    std::vector<std::vector<int>>& searchedRailSigs) {
  const int L = comm->localRanks;
  const struct ncclTopoGraph& intraGraph = comm->graphs[NCCL_ALGO_HIER2D];
  const int nBase = intraGraph.nGraphChannels;
  if (nBase <= 0 || !comm->topo || comm->topo->nodes[GPU].count != L) return;

  searchedOrders.reserve(nBase);
  searchedRailSigs.reserve(nBase);
  for (int u = 0; u < nBase; u++) {
    const int* raw = intraGraph.intra + u * L;
    int myPos = -1;
    int rail0Pos = -1;
    bool valid = true;
    for (int j = 0; j < L; j++) {
      const int r = raw[j];
      if (r < 0 || r >= comm->nRanks || comm->rankToNode[r] != comm->node || rankToRailIdx[r] < 0) {
        valid = false;
        break;
      }
      if (r == comm->rank) myPos = j;
      if (rankToRailIdx[r] == 0) rail0Pos = j;
    }
    if (!valid || myPos < 0 || rail0Pos < 0) {
      searchedOrders.clear();
      searchedRailSigs.clear();
      return;
    }
    std::vector<int> order(L);
    std::vector<int> sig(L);
    for (int j = 0; j < L; j++) {
      order[j] = raw[(myPos + j) % L];
      sig[j] = rankToRailIdx[raw[(rail0Pos + j) % L]];
    }
    searchedOrders.push_back(std::move(order));
    searchedRailSigs.push_back(std::move(sig));
  }
}

struct Hier2DPlan {
  int railPrev = -1;
  int railNext = -1;
  int nChannels = 0;
  int baseRings = 0;
  int nUniqueTables = 0;
  bool usedTopoIntraSearch = false;
  float bwGainRatio = 0.0f;
  uint32_t allowedFuncMask = 0u;
  std::vector<int> intraPrev;
  std::vector<int> intraNext;
  std::vector<int> tableIdx;
  std::vector<int> rankTable;
};

static bool selectHier2DIntraRings(
    ncclComm_t comm, bool useTopoIntraSearch,
    const std::vector<int>& rankToRailIdx,
    std::vector<std::vector<int>>& searchedOrders,
    std::vector<std::vector<int>>& searchedRailSigs,
    std::vector<std::vector<int>>& candOrders,
    std::vector<std::vector<int>>& candRailSigs,
    std::vector<int>& chSrc,
    Hier2DPlan& plan) {
  const int L = comm->localRanks;
  const int nChannels = comm->nChannels;
  const int globalBase = comm->hier2d.baseRings;
  if (globalBase > 0 && nChannels >= globalBase) {
    // Keep Hier2D channels within native comm->nChannels, rounded down to an exact
    // multiple of globalBase (e.g. 14 = 2x7 on 16ch 7-link direct ICN) for 100% link balance.
    plan.nChannels = (nChannels / globalBase) * globalBase;
    plan.baseRings = globalBase;
  } else {
    plan.nChannels = nChannels;
    plan.baseRings = 0;
  }

  if (useTopoIntraSearch && !searchedOrders.empty()) {
    const int localBase = (int)searchedOrders.size();
    plan.usedTopoIntraSearch = true;
    candOrders = std::move(searchedOrders);
    candRailSigs = std::move(searchedRailSigs);
    chSrc.resize(plan.nChannels);
    for (int c = 0; c < plan.nChannels; c++) chSrc[c] = c % localBase;
    return true;
  }

  candOrders.resize(nChannels);
  candRailSigs.resize(nChannels);
  std::vector<bool> candValid(nChannels, false);
  for (int c = 0; c < nChannels; c++) {
    int order[MAX_GPUS_PER_NODE];
    if (!extractHier2DIntraRing(comm, c, L, order)) continue;
    bool allIcn = true;
    for (int j = 0; j < L; j++) {
      if (!isDirectIcnPair(comm, order[j], order[(j + 1) % L])) { allIcn = false; break; }
    }
    if (!allIcn) continue;
    int rail0Pos = -1;
    for (int j = 0; j < L; j++) {
      if (rankToRailIdx[order[j]] == 0) { rail0Pos = j; break; }
    }
    if (rail0Pos < 0) continue;
    candOrders[c].assign(order, order + L);
    candRailSigs[c].resize(L);
    for (int j = 0; j < L; j++) {
      candRailSigs[c][j] = rankToRailIdx[order[(rail0Pos + j) % L]];
    }
    candValid[c] = true;
  }

  chSrc.assign(plan.nChannels, -1);
  if (useTopoIntraSearch) {
    std::vector<int> uniqueValidChs;
    for (int c = 0; c < nChannels; c++) {
      if (!candValid[c]) continue;
      bool seen = false;
      for (int u : uniqueValidChs) {
        if (candRailSigs[u] == candRailSigs[c]) { seen = true; break; }
      }
      if (!seen) uniqueValidChs.push_back(c);
    }
    std::sort(uniqueValidChs.begin(), uniqueValidChs.end(), [&](int a, int b) {
      return candRailSigs[a] < candRailSigs[b];
    });
    if (uniqueValidChs.empty()) return false;
    for (int c = 0; c < plan.nChannels; c++) {
      chSrc[c] = candValid[c] ? c : uniqueValidChs[c % uniqueValidChs.size()];
    }
    return true;
  }

  // On ICNSwitch topologies (full-duplex crossbar), follow each channel's own valid
  // native Ring intra-node cycle so forward/reverse Ring channels maximize connIndex=0
  // P2P reuse; fall back to the majority cycle only for channels without a valid ring.
  int bestCh = -1;
  int bestCount = 0;
  for (int c = 0; c < nChannels; c++) {
    if (!candValid[c]) continue;
    int cnt = 0;
    for (int k = 0; k < nChannels; k++) {
      if (candValid[k] && candRailSigs[k] == candRailSigs[c]) cnt++;
    }
    if (bestCh < 0 || cnt > bestCount || (cnt == bestCount && candRailSigs[c] < candRailSigs[bestCh])) {
      bestCh = c;
      bestCount = cnt;
    }
  }
  if (bestCh < 0) return false;
  for (int c = 0; c < plan.nChannels; c++) chSrc[c] = candValid[c] ? c : bestCh;
  return true;
}

static bool buildHier2DPlanTables(
    ncclComm_t comm,
    const std::vector<int>& nodeRailToRank, const std::vector<int>& rankToRailIdx,
    const std::vector<std::vector<int>>& candOrders,
    const std::vector<std::vector<int>>& candRailSigs,
    const std::vector<int>& chSrc,
    Hier2DPlan& plan) {
  const int nNodes = comm->nNodes;
  const int L = comm->localRanks;
  const int nRanks = comm->nRanks;

  plan.intraPrev.assign(plan.nChannels, -1);
  plan.intraNext.assign(plan.nChannels, -1);
  plan.tableIdx.assign(plan.nChannels, 0);

  std::vector<int> uniqueTableSrcs;
  for (int c = 0; c < plan.nChannels; c++) {
    const int src = chSrc[c];
    const std::vector<int>& intraOrder = candOrders[src];
    plan.intraNext[c] = intraOrder[1];
    plan.intraPrev[c] = intraOrder[L - 1];

    int tIdx = -1;
    for (int u = 0; u < (int)uniqueTableSrcs.size(); u++) {
      if (candRailSigs[uniqueTableSrcs[u]] == candRailSigs[src]) { tIdx = u; break; }
    }
    if (tIdx < 0) {
      tIdx = (int)uniqueTableSrcs.size();
      uniqueTableSrcs.push_back(src);
    }
    plan.tableIdx[c] = tIdx;
  }

  plan.nUniqueTables = (int)uniqueTableSrcs.size();
  plan.rankTable.resize((size_t)plan.nUniqueTables * nRanks);
  for (int u = 0; u < plan.nUniqueTables; u++) {
    const std::vector<int>& intraOrder = candOrders[uniqueTableSrcs[u]];
    for (int j = 0; j < L; j++) {
      const int ridx = rankToRailIdx[intraOrder[j]];
      if (ridx < 0) return false;
      for (int m = 0; m < nNodes; m++) {
        plan.rankTable[(size_t)u * nRanks + m * L + j] = nodeRailToRank[m * L + ridx];
      }
    }
  }
  return true;
}

ncclResult_t pcclPrepareHier2D(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  if (!comm || !comm->hier2d.enabled) return ncclSuccess;

  const int nNodes = comm->nNodes;
  const int L = comm->localRanks;
  const int nRanks = comm->nRanks;
  const int nChannels = comm->nChannels;
  const bool useTopoIntraSearch = (comm->icnRmtType != PCCL_ICNLINK_SWITCH);
  const int netBuffSize = hier2dNetSimpleBuffSize(comm);
  const float perGpuIcnBw = comm->hier2d.perGpuIcnBw;

  uint32_t enabledFuncMask = 0u;
  uint32_t forcedFuncMask = 0u;
  bool ok = checkHier2DPrerequisites(comm, &enabledFuncMask, &forcedFuncMask);

  float domainNetBw = 0.0f;
  float bwGain = 0.0f;
  bool disabledByBwGate = false;
  uint32_t allowedFuncMask = 0u;
  if (ok) {
    const bool bwValid = estimateHier2DBwGain(
        nNodes, L, comm->hier2d.perGpuNetBw, perGpuIcnBw, &domainNetBw, &bwGain);
    const bool autoBwOk = bwValid && (bwGain >= kHier2DMinBwGain);
    allowedFuncMask = autoBwOk ? enabledFuncMask : (enabledFuncMask & forcedFuncMask);
    if (allowedFuncMask == 0u) {
      ok = false;
      disabledByBwGate = true;
    }
  }

  std::vector<uint64_t> railKeys;
  std::vector<int> nodeRailToRank;
  std::vector<int> rankToRailIdx;
  int myRailIdx = -1;
  if (ok) {
    ok = buildHier2DRailMap(comm, nNodes, L, railKeys, nodeRailToRank, rankToRailIdx, &myRailIdx);
  }

  Hier2DPlan plan;
  plan.bwGainRatio = bwGain;
  plan.allowedFuncMask = ok ? allowedFuncMask : 0u;
  if (ok) {
    plan.railNext = nodeRailToRank[((comm->node + 1) % nNodes) * L + myRailIdx];
    plan.railPrev = nodeRailToRank[((comm->node + nNodes - 1) % nNodes) * L + myRailIdx];
    std::vector<std::vector<int>> searchedOrders;
    std::vector<std::vector<int>> searchedRailSigs;
    if (useTopoIntraSearch) {
      extractSearchedHier2DIntraRings(comm, rankToRailIdx, searchedOrders, searchedRailSigs);
    }
    std::vector<std::vector<int>> candOrders;
    std::vector<std::vector<int>> candRailSigs;
    std::vector<int> chSrc;
    ok = selectHier2DIntraRings(comm, useTopoIntraSearch, rankToRailIdx,
        searchedOrders, searchedRailSigs, candOrders, candRailSigs, chSrc, plan);
    if (ok) {
      ok = buildHier2DPlanTables(comm, nodeRailToRank, rankToRailIdx,
          candOrders, candRailSigs, chSrc, plan);
    }
  }

  if (!ok) {
    resetHier2DState(comm);
    if (comm->rank == 0) {
      if (disabledByBwGate) {
        if (plan.bwGainRatio > 0.0f) {
          INFO(NCCL_INIT, "Hier2DRing disabled: estimated speedup %.3fx < %.2fx (domainNetBw %.1f GB/s, icnBw %.1f GB/s; set PCCL_ALGO=Hier2D to force)",
               plan.bwGainRatio, kHier2DMinBwGain, domainNetBw, perGpuIcnBw);
        } else {
          INFO(NCCL_INIT, "Hier2DRing disabled: bandwidth gain estimate unavailable (set PCCL_ALGO=Hier2D to force)");
        }
      } else {
        INFO(NCCL_INIT, "Hier2DRing disabled: topology, algo policy, or buffer prerequisite mismatch (nNodes %d localRanks %d channels %d)",
             nNodes, L, nChannels);
      }
    }
    return ncclSuccess;
  }

  // Allocate one shared device rank table and per-channel rail ncclConnInfo slots
  // before devCommSetup copies ncclDevChannel to the device.
  comm->hier2d.nChannels = plan.nChannels;
  NCCLCHECKGOTO(ncclHggcCalloc(&comm->hier2d.devRankTable, plan.rankTable.size(),
      &(comm->devMemUsed), comm->memManager, ncclMemOffload), ret, fail);
  NCCLCHECKGOTO(ncclHggcMemcpy(comm->hier2d.devRankTable, plan.rankTable.data(), plan.rankTable.size()), ret, fail);
  NCCLCHECKGOTO(ncclHggcCalloc(&comm->hier2d.devRailConns, (size_t)2 * plan.nChannels,
      &(comm->devMemUsed), comm->memManager, ncclMemOffload), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&comm->hier2d.railSend, plan.nChannels), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&comm->hier2d.railRecv, plan.nChannels), ret, fail);

  comm->hier2d.allowedFuncMask = plan.allowedFuncMask;
  comm->hier2d.baseRings = plan.baseRings;
  comm->hier2d.netBuffSize = netBuffSize;
  comm->hier2d.bwGainRatio = plan.bwGainRatio;
  {
    const int buffLL = comm->buffSizes[NCCL_PROTO_LL];
    const bool llFuncAllowed =
        (plan.allowedFuncMask & ((1u << ncclFuncAllGather) | (1u << ncclFuncReduceScatter))) != 0u;
    const bool llBuffOk =
        buffLL >= NCCL_STEPS * (int)sizeof(union ncclLLFifoLine) &&
        (buffLL % (NCCL_STEPS * (int)sizeof(union ncclLLFifoLine))) == 0 &&
        comm->proxyState != nullptr && buffLL == comm->proxyState->buffSizes[NCCL_PROTO_LL];
    const bool llReady = comm->hier2d.llEnabled && llFuncAllowed && llBuffOk;
    comm->hier2d.llEnabled = llReady;
    comm->hier2d.llChannels = llReady ? std::min(plan.nChannels, HIER2D_LL_MAX_CHANNELS) : 0;
  }
  for (int c = 0; c < plan.nChannels; c++) {
    struct ncclHier2D& h = comm->channels[c].hier2d;
    h.intraPrev = plan.intraPrev[c];
    h.intraNext = plan.intraNext[c];
    h.railPrev = plan.railPrev;
    h.railNext = plan.railNext;
    h.netStepBytes = netBuffSize / NCCL_STEPS;
    h.nNodes = (uint16_t)nNodes;
    h.node = (uint16_t)comm->node;
    h.localRanks = (uint16_t)L;
    h.devRankTable = comm->hier2d.devRankTable + (size_t)plan.tableIdx[c] * nRanks;
    h.devRailConns = comm->hier2d.devRailConns + (size_t)2 * c;
  }
  if (comm->rank == 0) {
    INFO(NCCL_INIT, "Hier2DRing prepared: nNodes %d localRanks %d channels %d/%d funcs 0x%x llCh %d intraMode %s uniqueIntraRings %d bwGain %.2fx (net %.1f icn %.1f GB/s) sharedRes %d",
         nNodes, L, plan.nChannels, nChannels, comm->hier2d.allowedFuncMask,
         comm->hier2d.llChannels,
         plan.usedTopoIntraSearch ? "intra-search" : (plan.nUniqueTables > 1 ? "per-channel" : "unified"),
         plan.nUniqueTables, comm->hier2d.bwGainRatio, domainNetBw, perGpuIcnBw,
         (comm->sharedRes->owner != comm) ? 1 : 0);
  }
exit:
  return ret;
fail:
  (void)pcclHier2dFree(comm);
  goto exit;
}

ncclResult_t pcclHier2dFree(ncclComm_t comm) {
  if (!comm) return ncclSuccess;
  ncclResult_t ret = ncclSuccess;
  const int nChannels = comm->hier2d.nChannels;
  // Preserve send-before-recv teardown order matching freeChannel().
  for (int c = 0; c < nChannels; c++) {
    if (comm->hier2d.railSend && comm->hier2d.railSend[c].transportComm) {
      ncclResult_t r = comm->hier2d.railSend[c].transportComm->free(comm->hier2d.railSend + c);
      if (ret == ncclSuccess && r != ncclSuccess) ret = r;
    }
    if (comm->hier2d.railRecv && comm->hier2d.railRecv[c].transportComm) {
      ncclResult_t r = comm->hier2d.railRecv[c].transportComm->free(comm->hier2d.railRecv + c);
      if (ret == ncclSuccess && r != ncclSuccess) ret = r;
    }
  }
  for (int c = 0; c < MAXCHANNELS; c++) {
    comm->channels[c].hier2d.devRankTable = nullptr;
    comm->channels[c].hier2d.devRailConns = nullptr;
  }
  if (comm->hier2d.railSend) {
    (void)ncclFree(comm->hier2d.railSend);
    comm->hier2d.railSend = nullptr;
  }
  if (comm->hier2d.railRecv) {
    (void)ncclFree(comm->hier2d.railRecv);
    comm->hier2d.railRecv = nullptr;
  }
  if (comm->hier2d.devRailConns) {
    ncclResult_t r = ncclHggcFree(comm->hier2d.devRailConns, MEM_NORMAL, comm->memManager);
    if (ret == ncclSuccess && r != ncclSuccess) ret = r;
    comm->hier2d.devRailConns = nullptr;
  }
  if (comm->hier2d.devRankTable) {
    ncclResult_t r = ncclHggcFree(comm->hier2d.devRankTable, MEM_NORMAL, comm->memManager);
    if (ret == ncclSuccess && r != ncclSuccess) ret = r;
    comm->hier2d.devRankTable = nullptr;
  }
  resetHier2DState(comm);
  return ret;
}

static ncclResult_t connectHier2DRailNet(
    ncclComm_t comm, int nChannels, int railPrev, int railNext) {
  ncclResult_t ret = ncclSuccess;
  std::vector<struct ncclConnect> myRecvData(nChannels);
  std::vector<struct ncclConnect> mySendData(nChannels);
  std::vector<struct ncclConnect> peerRecvData(nChannels);
  std::vector<struct ncclConnect> peerSendData(nChannels);
  struct ncclPeerInfo* myInfo = comm->peerInfo + comm->rank;

  for (int c = 0; c < nChannels; c++) {
    struct ncclConnector* rConn = comm->hier2d.railRecv + c;
    struct ncclConnector* sConn = comm->hier2d.railSend + c;
    const uint8_t connFlags = (comm->hier2d.llEnabled && c < comm->hier2d.llChannels)
        ? (NCCL_CONN_FLAG_LOCAL_COMPACT | NCCL_CONN_FLAG_LOCAL_COMPACT_LL)
        : NCCL_CONN_FLAG_LOCAL_COMPACT;
    rConn->flags = connFlags;
    rConn->transportComm = &netTransport.recv;
    NCCLCHECKGOTO(netTransport.recv.setup(comm, NULL, myInfo, comm->peerInfo + railPrev,
        &myRecvData[c], rConn, c, 0), ret, fail);
    sConn->flags = connFlags;
    sConn->transportComm = &netTransport.send;
    NCCLCHECKGOTO(netTransport.send.setup(comm, NULL, myInfo, comm->peerInfo + railNext,
        &mySendData[c], sConn, c, 0), ret, fail);
  }

  {
    const int tagData = (1 << 16) | 0x4801;
    const int bytes = nChannels * (int)sizeof(struct ncclConnect);
    if (railPrev == railNext) {
      std::vector<struct ncclConnect> tx(2 * nChannels), rx(2 * nChannels);
      memcpy(tx.data(), myRecvData.data(), bytes);
      memcpy(tx.data() + nChannels, mySendData.data(), bytes);
      NCCLCHECKGOTO(bootstrapSend(comm->bootstrap, railPrev, tagData, tx.data(), 2 * bytes), ret, fail);
      NCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, railPrev, tagData, rx.data(), 2 * bytes), ret, fail);
      memcpy(peerRecvData.data(), rx.data(), bytes);
      memcpy(peerSendData.data(), rx.data() + nChannels, bytes);
    } else {
      NCCLCHECKGOTO(bootstrapSend(comm->bootstrap, railPrev, tagData, myRecvData.data(), bytes), ret, fail);
      NCCLCHECKGOTO(bootstrapSend(comm->bootstrap, railNext, tagData, mySendData.data(), bytes), ret, fail);
      NCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, railNext, tagData, peerRecvData.data(), bytes), ret, fail);
      NCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, railPrev, tagData, peerSendData.data(), bytes), ret, fail);
    }
  }

  {
    bool allConnected = false;
    while (!allConnected) {
      allConnected = true;
      for (int c = 0; c < nChannels; c++) {
        struct ncclConnector* sConn = comm->hier2d.railSend + c;
        if (!sConn->connected) {
          ncclResult_t cRet = sConn->transportComm->connect(comm, &peerRecvData[c], 1, comm->rank, sConn);
          if (cRet == ncclSuccess) {
            sConn->connected = 1;
          } else if (cRet == ncclInProgress) {
            allConnected = false;
          } else {
            ret = cRet;
            goto fail;
          }
        }
        struct ncclConnector* rConn = comm->hier2d.railRecv + c;
        if (!rConn->connected) {
          ncclResult_t cRet = rConn->transportComm->connect(comm, &peerSendData[c], 1, comm->rank, rConn);
          if (cRet == ncclSuccess) {
            rConn->connected = 1;
          } else if (cRet == ncclInProgress) {
            allConnected = false;
          } else {
            ret = cRet;
            goto fail;
          }
        }
      }
    }
  }

  {
    std::vector<struct ncclConnInfo> hostRailConns(2 * nChannels);
    for (int c = 0; c < nChannels; c++) {
      hostRailConns[2 * c + 0] = comm->hier2d.railRecv[c].conn;
      hostRailConns[2 * c + 1] = comm->hier2d.railSend[c].conn;
    }
    NCCLCHECKGOTO(ncclHggcMemcpy(comm->hier2d.devRailConns, hostRailConns.data(), hostRailConns.size()), ret, fail);

    // Peer ack mirrors ncclTransportP2pSetup() so neither rail peer tears down while the other connects.
    const int tagAck = (1 << 16) | 0x4802;
    if (railPrev == railNext) {
      NCCLCHECKGOTO(bootstrapSend(comm->bootstrap, railPrev, tagAck, NULL, 0), ret, fail);
      NCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, railPrev, tagAck, NULL, 0), ret, fail);
    } else {
      NCCLCHECKGOTO(bootstrapSend(comm->bootstrap, railNext, tagAck, NULL, 0), ret, fail);
      NCCLCHECKGOTO(bootstrapSend(comm->bootstrap, railPrev, tagAck, NULL, 0), ret, fail);
      NCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, railNext, tagAck, NULL, 0), ret, fail);
      NCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, railPrev, tagAck, NULL, 0), ret, fail);
    }
  }
exit:
  return ret;
fail:
  goto exit;
}

ncclResult_t pcclTransportHier2DConnect(ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;
  if (!comm || !comm->hier2d.enabled || comm->hier2d.connected) return ncclSuccess;
  if (!comm->hier2d.railSend || !comm->hier2d.railRecv || !comm->hier2d.devRailConns) return ncclInternalError;

  const int nNodes = comm->nNodes;
  const int L = comm->localRanks;
  const int nChannels = comm->hier2d.nChannels > 0 ? comm->hier2d.nChannels : comm->nChannels;
  const int buffSimple = comm->hier2d.netBuffSize > 0 ? comm->hier2d.netBuffSize : comm->buffSizes[NCCL_PROTO_SIMPLE];
  const int railPrev = comm->channels[0].hier2d.railPrev;
  const int railNext = comm->channels[0].hier2d.railNext;
  int myNetDev = -1;
  int64_t myNetId = -1;
  (void)ncclTopoGetLocalNet(comm->topo, comm->rank, &myNetId, &myNetDev);

  // Intra-node edges use native connIndex 0 (reusing Ring/Tree/FC P2P connections);
  // inter-node rail NET edges use Hier2D's self-owned local-compact connectors.
  uint64_t devMemStart = comm->devMemUsed;
  uint64_t pinnedMemStart = comm->pinnedMemUsed;
  int reusedIntra = 0;
  for (int c = 0; c < nChannels; c++) {
    struct ncclChannel* ch = comm->channels + c;
    struct ncclHier2D& h = ch->hier2d;
    if (ch->peers[h.intraPrev]->recv[0].connected) reusedIntra++;
    if (ch->peers[h.intraNext]->send[0].connected) reusedIntra++;
    NCCLCHECKGOTO(ncclTransportP2pConnect(comm, ch, 1, &h.intraPrev, 1, &h.intraNext, 0), ret, fail);
  }
  NCCLCHECKGOTO(ncclTransportP2pSetup(comm, NULL, 0), ret, fail);
  NCCLCHECKGOTO(connectHier2DRailNet(comm, nChannels, railPrev, railNext), ret, fail);

  comm->hier2d.connected = true;
  INFO(NCCL_INIT|NCCL_ALLOC, "Hier2DRing connect rank %d netDev %d rail %d->%d->%d intraReused %d/%d extraDevMem %ldB extraPinned %ldB",
       comm->rank, myNetDev, railPrev, comm->rank, railNext,
       reusedIntra, 2 * nChannels,
       (long)(comm->devMemUsed - devMemStart), (long)(comm->pinnedMemUsed - pinnedMemStart));
  if (comm->rank == 0) {
    const int buffLL = comm->buffSizes[NCCL_PROTO_LL];
    INFO(NCCL_INIT, "Hier2DRing enabled: nNodes %d localRanks %d channels %d buffSize %d slot %d llEnabled %d llCh %d llBuff %d llSlot %d runtimeConn %d",
         nNodes, L, nChannels, buffSimple, buffSimple / NCCL_STEPS,
         comm->hier2d.llEnabled ? 1 : 0, comm->hier2d.llChannels,
         buffLL, buffLL / NCCL_STEPS,
         comm->runtimeConn ? 1 : 0);
  }
exit:
  return ret;
fail:
  (void)pcclHier2dFree(comm);
  goto exit;
}
