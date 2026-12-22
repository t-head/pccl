/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "alloc.h"
#include "bitops.h"
#include "gin.h"
#include "param.h"
#include "graph.h"
#include "transport.h"
#include "register_inline.h"
#include "gin/gin_host.h"
#include "gin/gin_host_proxy.h"
#include "compiler.h"
#include "net.h"
#include <cmath>
#include <algorithm>

#include <atomic>
#include <climits>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>

NCCL_PARAM(GinEnable, "GIN_ENABLE", 1);
NCCL_PARAM(GinNconnections, "GIN_NCONNECTIONS", -2);
NCCL_PARAM(GinProxyNthreads, "GIN_PROXY_NTHREADS", 1);

// Construct synchronization objects separately from the zero-allocated communicator.
struct pcclGinProgressState {
  std::thread threads[NCCL_GIN_MAX_CONNECTIONS];
  std::shared_timed_mutex mutex;
  std::atomic<bool> stop{false};
  std::atomic<bool> writePending{false};
  int nthreads = 0;
};

ncclResult_t getGlobalGinType(struct pcclComm* comm, ncclGinType_t* ginType) {
  if (!comm || !ginType) return ncclInternalError;
  *ginType = comm->globalGinSupport == NCCL_GIN_CONNECTION_FULL ? comm->ginState.backends[0].ginType : NCCL_GIN_TYPE_NONE;
  return ncclSuccess;
}

ncclResult_t getGlobalRailedGinType(struct pcclComm* comm, ncclGinType_t* ginType) {
  if (!comm || !ginType) return ncclInternalError;
  *ginType = comm->globalGinSupport != NCCL_GIN_CONNECTION_NONE ? comm->ginState.backends[0].ginType : NCCL_GIN_TYPE_NONE;
  return ncclSuccess;
}

ncclResult_t setLocalGinType(struct pcclGinBackendState* backend) {
  ncclNetProperties_v12_t props = {};
  NCCLCHECK(backend->ncclGin->getProperties(0, &props));
  backend->ginType = static_cast<ncclGinType_t>(props.netDeviceType);
  ncclGinProperties_t caps = {};
  NCCLCHECK(ncclGinGetProperties(backend->pluginIndex, &caps));
  backend->supportsStrongSignals = caps.supportsStrongSignals;
  backend->supportsVASignals = caps.supportsVASignals;
  backend->barrierOptions = caps.barrierOptions;
  if (backend->ginType == NCCL_GIN_TYPE_PROXY && backend->ginVersion == 13) {
    NCCLCHECK(ncclGinProxyInit(&backend->ncclGin, &backend->ginInstance));
  }
  return ncclSuccess;
}

static void ncclGinProgress(pcclGinState* state, int threadIdx) {
  auto& progress = *state->progress;
  while (!progress.stop.load()) {
    if (progress.writePending.load()) {
      std::this_thread::yield();
      continue;
    }
    std::shared_lock<std::shared_timed_mutex> lock(progress.mutex);
    for (auto* dc = state->devComms; dc; dc = dc->next) {
      auto& backend = state->backends[dc->backendIndex];
      for (int n = threadIdx; n < backend.ginCommCount; n += state->proxyNthreads) {
        if (!dc->devHandles[n]->needsProxyProgress) continue;
        ncclResult_t ret = backend.ncclGin->ginProgress(dc->ginCtx[n]);
        if (ret != ncclSuccess) {
          COMPILER_ATOMIC_STORE(&state->asyncResult, ret, std::memory_order_release);
          progress.stop.store(true);
          return;
        }
      }
    }
  }
}

// Match NET affinity to the backend's own device numbering. A plugin may expose
// a subset of the ports or enumerate them in a different order.
static ncclResult_t ginLocalDevices(pcclComm* comm, pcclGinBackendState& backend,
                                   const int* netDevs, int nNetDevs, std::vector<int>& devices) {
  int ndev = 0;
  NCCLCHECK(backend.ncclGin->devices(&ndev));
  if (ndev <= 0) return ncclInvalidUsage;
  std::vector<ncclNetProperties_v12_t> props(ndev);
  for (int d = 0; d < ndev; d++) NCCLCHECK(backend.ncclGin->getProperties(d, &props[d]));
  for (int n = 0; n < nNetDevs; n++) {
    ncclNetProperties_t net = {};
    NCCLCHECK(comm->ncclNet->getProperties(netDevs[n], &net));
    for (int d = 0; d < ndev; d++) {
      if (net.guid != props[d].guid || net.port != props[d].port) continue;
      if (net.pciPath && props[d].pciPath && strcmp(net.pciPath, props[d].pciPath) != 0) continue;
      if (std::find(devices.begin(), devices.end(), d) == devices.end()) devices.push_back(d);
      break;
    }
  }
  // A GIN provider may be independent of the selected NET provider.
  if (devices.empty()) devices.push_back(comm->localRank % ndev);
  return ncclSuccess;
}

// All ranks must finish a setup step before any rank enters the next plugin collective.
static ncclResult_t ginAgreeResult(pcclComm* comm, ncclResult_t local) {
  std::vector<ncclResult_t> results(comm->nRanks);
  results[comm->rank] = local;
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, results.data(), sizeof(local)));
  for (auto result : results) if (result != ncclSuccess) return result;
  return ncclSuccess;
}

static ncclResult_t ginConnectBackend(pcclComm* comm, pcclGinBackendState& backend,
                                      const int* netDevs, int nNetDevs) {
  auto& state = comm->ginState;
  std::vector<int> devices;
  ncclResult_t local = ginLocalDevices(comm, backend, netDevs, nNetDevs, devices);
  const int64_t requested = ncclParamGinNconnections();
  int count = (int)devices.size();
  if (requested != -2) count = (int)std::min<int64_t>(requested, NCCL_GIN_MAX_CONNECTIONS);
  count = std::max(state.proxyNthreads, std::min(count, NCCL_GIN_MAX_CONNECTIONS));
  // A provider's private handles cannot be exchanged with another provider
  // solely because they expose the same device type.
  struct ConnectionInfo { ncclResult_t result; int count; int version; uint64_t nameHash; };
  std::vector<ConnectionInfo> counts(comm->nRanks);
  const char* name = backend.ncclGin->name;
  const uint64_t nameHash = name ? getHash(name, strlen(name)) : 0;
  counts[comm->rank] = {local, count, backend.ginVersion, nameHash};
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, counts.data(), sizeof(ConnectionInfo)));
  for (const auto& peer : counts) {
    if (peer.result != ncclSuccess) return peer.result;
    if (peer.nameHash != nameHash || peer.version != backend.ginVersion) {
      WARN("Inconsistent GIN providers across ranks");
      return ncclInvalidUsage;
    }
    count = std::min(count, peer.count);
  }
  backend.ginCommCount = count;

  ncclTeam_t team = state.ginConnectionType == NCCL_GIN_CONNECTION_FULL ? ncclTeamWorld(comm) : ncclTeamRail(comm);
  struct ListenInfo {
    alignas(8) char handle[NCCL_GIN_HANDLE_MAXSIZE];
    ncclResult_t result;
    int ptrSupport;
  };
  std::vector<ListenInfo> allHandles(comm->nRanks);
  std::vector<void*> handles(team.nRanks);
  for (int r = 0; r < team.nRanks; r++) {
    handles[r] = allHandles[ncclTeamRankToWorld(comm, team, r)].handle;
  }

  for (int n = 0; n < backend.ginCommCount; n++) {
    int dev = devices[n % devices.size()];
    void* listener = nullptr;
    auto& info = allHandles[comm->rank];
    info.result = backend.ncclGin->getProperties(dev, &backend.ginProps[n]);
    info.ptrSupport = backend.ginProps[n].ptrSupport;
    if (info.result == ncclSuccess) {
      INFO(NCCL_INIT, "GIN %s connection %d/%d on device %d (%s)", backend.ncclGin->name, n,
           backend.ginCommCount, dev, backend.ginProps[n].name);
      info.result = backend.ncclGin->listen(backend.ginInstance, dev, info.handle, &listener);
    }
    ncclResult_t ret = bootstrapAllGather(comm->bootstrap, allHandles.data(), sizeof(ListenInfo));
    if (ret == ncclSuccess) {
      for (const auto& peer : allHandles) {
        backend.ginProps[n].ptrSupport &= peer.ptrSupport;
        if (peer.result != ncclSuccess) {
          ret = peer.result;
          break;
        }
      }
    }
    if (ret == ncclSuccess) {
      ret = ncclGinConnectWithAbort(backend.pluginIndex, backend.ncclGin, backend.ginInstance, handles.data(),
                                    team.nRanks, team.rank, listener, &backend.ginComms[n], comm->abortFlag);
    }
    if (listener) NCCLCHECKIGNORE(backend.ncclGin->closeListen(listener), ret);
    NCCLCHECK(ginAgreeResult(comm, ret));
  }
  return ncclSuccess;
}

ncclResult_t ncclGinConnectOnce(struct pcclComm* comm) {
  auto& state = comm->ginState;
  if (state.connected) return ncclSuccess;
  if (!ncclParamGinEnable() || !state.numActiveBackends || !comm->symmetricSupport) return ncclInvalidUsage;
  state.ginConnectionType = comm->globalGinSupport;
  state.proxyNthreads = (int)std::max<int64_t>(1, std::min<int64_t>(NCCL_GIN_MAX_CONNECTIONS, ncclParamGinProxyNthreads()));
  int netDevs[NCCL_TOPO_MAX_NODES], nNetDevs = 0;
  int netCount = 0;
  NCCLCHECK(ncclTopoGetNetCount(comm->topo, &netCount));
  if (netCount) NCCLCHECK(ncclTopoGetLocalGinDevs(comm, netDevs, &nNetDevs));
  state.progress = new (std::nothrow) pcclGinProgressState;
  if (!state.progress) return ncclSystemError;
  for (int b = 0; b < state.numActiveBackends; b++) {
    ncclResult_t ret = ginConnectBackend(comm, state.backends[b], netDevs, nNetDevs);
    if (ret != ncclSuccess) {
      NCCLCHECKIGNORE(ncclGinHostFinalize(comm), ret);
      return ret;
    }
  }
  state.connected = true;
  return ncclSuccess;
}

static ncclResult_t ginContextPeers(pcclComm* comm, const ncclDevCommRequirements* reqs, std::vector<int>& peers) {
  int railStride = ncclTeamRail(comm).stride;
  int connectedStride = comm->globalGinSupport == NCCL_GIN_CONNECTION_RAIL ? railStride : 1;
  if (reqs->ginConnectionType == NCCL_GIN_CONNECTION_CUSTOM_ARRAY) {
    for (int i = 0; i < reqs->ginCustomArrayCount; i++) {
      int r = reqs->ginCustomArray[i];
      if (r < 0 || r >= comm->nRanks || r % connectedStride != comm->rank % connectedStride) return ncclInvalidUsage;
      peers.push_back(r / connectedStride);
    }
    std::sort(peers.begin(), peers.end());
    if (std::adjacent_find(peers.begin(), peers.end()) != peers.end()) return ncclInvalidUsage;
  } else {
    int stride = 1;
    if (reqs->ginConnectionType == NCCL_GIN_CONNECTION_RAIL) stride = railStride;
    if (reqs->ginConnectionType == NCCL_GIN_CONNECTION_CUSTOM_STRIDE) stride = reqs->ginCustomStride;
    if (stride <= 0 || stride > railStride || stride % connectedStride || comm->nRanks % stride) return ncclInvalidUsage;
    for (int r = comm->rank % stride; r < comm->nRanks; r += stride) peers.push_back(r / connectedStride);
  }
  return ncclSuccess;
}

// Sparse providers create both endpoints collectively. Check reciprocity before
// the first transport call. Bound the scratch space for large communicators.
static ncclResult_t ginValidatePeerPairs(pcclComm* comm, const std::vector<int>& peers) {
  const int stride = comm->globalGinSupport == NCCL_GIN_CONNECTION_RAIL ? ncclTeamRail(comm).stride : 1;
  const int rank = comm->rank, nRanks = comm->nRanks;
  std::vector<uint8_t> selected(nRanks);
  for (int peer : peers) selected[peer * stride + rank % stride] = 1;
  constexpr int chunkRanks = 1024;
  std::vector<uint8_t> rows((size_t)nRanks * ((std::min(nRanks, chunkRanks) + 7) / 8));
  ncclResult_t result = ncclSuccess;
  for (int base = 0; base < nRanks; ) {
    const int width = std::min(nRanks - base, chunkRanks);
    const int bytes = (width + 7) / 8;
    auto* row = rows.data() + (size_t)rank * bytes;
    memset(row, 0, bytes);
    for (int i = 0; i < width; i++) row[i / 8] |= selected[base + i] << (i % 8);
    NCCLCHECK(bootstrapAllGather(comm->bootstrap, rows.data(), bytes));
    if (rank >= base && rank < base + width) {
      int bit = rank - base;
      for (int peer = 0; peer < nRanks; peer++) {
        if (selected[peer] != ((rows[(size_t)peer * bytes + bit / 8] >> (bit % 8)) & 1)) {
          WARN("GIN peers %d and %d must request each other", rank, peer);
          result = ncclInvalidUsage;
          break;
        }
      }
    }
    base += width;
  }
  return ginAgreeResult(comm, result);
}

static ncclResult_t ginDestroyContexts(pcclGinState& state, pcclGinStateDevComm* dc) {
  auto& backend = state.backends[dc->backendIndex];
  ncclResult_t ret = ncclSuccess;
  for (int n = 0; n < backend.ginCommCount; n++) {
    if (dc->ginCtx[n]) NCCLCHECKIGNORE(backend.ncclGin->destroyContext(dc->ginCtx[n]), ret);
  }
  if (dc->devicePeers) NCCLCHECKIGNORE(ncclHggcFree(dc->devicePeers), ret);
  free(dc);
  return ret;
}

static ncclResult_t ginTryContext(pcclComm* comm, const ncclDevCommRequirements* reqs,
                                  ncclDevComm* devComm, int index, std::vector<int>& peers, int total) {
  auto& state = comm->ginState;
  auto& backend = state.backends[index];
  const int count = backend.ginCommCount;
  devComm->backendIndex = index;
  devComm->ginExtendedContext = ncclGinIsBuiltinGdaki(backend.pluginIndex) ||
                                (backend.ginType == NCCL_GIN_TYPE_PROXY && backend.ginVersion == 13);
  devComm->ginStrongLegacySignals = reqs->ginStrongSignalsRequired;
  devComm->ginSignalCount = reqs->ginSignalCount;
  devComm->ginCounterCount = reqs->ginCounterCount;
  devComm->ginContextCount = total;
  devComm->ginConnectionCount = count;
  // PCCL preserves the signal and context layouts of the 2.30.4 device API.
  ncclGinConfig_v15_t config = {
    reqs->ginSignalCount, reqs->ginCounterCount, total / count, reqs->ginQueueDepth,
    reqs->ginTrafficClass != NCCL_CONFIG_UNDEF_INT ? reqs->ginTrafficClass : comm->config.trafficClass,
    1, peers.data(), (int)peers.size()
  };
  INFO(NCCL_INIT, "GIN %s: %d contexts on %d connections, %d peers", backend.ncclGin->name, total, count, config.peerArrayCount);

  pcclGinStateDevComm* dc = nullptr;
  ncclResult_t allocResult = ginAgreeResult(comm, ncclCalloc(&dc, 1));
  if (allocResult != ncclSuccess) {
    free(dc);
    return allocResult;
  }
  dc->backendIndex = index;
  bool needsProgress = false;
  ncclResult_t ret = ncclSuccess;
  auto& progress = *state.progress;
  // Explicit subsets retain the original connection-domain rank numbers.
  // Flush must never poll a queue the selected provider did not connect.
  bool custom = reqs->ginConnectionType == NCCL_GIN_CONNECTION_CUSTOM_ARRAY;
  if (custom && !peers.empty()) {
    ret = ncclHggcCalloc(&dc->devicePeers, peers.size(), nullptr);
    if (ret == ncclSuccess) ret = ncclHggcMemcpy(dc->devicePeers, peers.data(), peers.size());
  }
  NCCLCHECKGOTO(ginAgreeResult(comm, ret), ret, fail);
  for (int n = 0; n < count; n++) {
    ret = ncclGinCreateContext(backend.pluginIndex, backend.ncclGin, backend.ginComms[n], &config,
                               &dc->ginCtx[n], &dc->devHandles[n]);
    auto* handle = dc->devHandles[n];
    if (ret != ncclSuccess) {
      dc->ginCtx[n] = nullptr; // The plugin owns cleanup on a failed create.
    } else if (!dc->ginCtx[n] || !handle || !handle->handle ||
               (int)handle->netDeviceType != (int)backend.ginType ||
               (handle->needsProxyProgress && !backend.ncclGin->ginProgress)) {
      WARN("Invalid GIN context from %s, connection %d", backend.ncclGin->name, n);
      ret = ncclInternalError;
    }
    NCCLCHECKGOTO(ginAgreeResult(comm, ret), ret, fail);
    devComm->ginNetDeviceTypes[n] = handle->netDeviceType;
    devComm->ginHandles[n] = handle->handle;
    needsProgress |= handle->needsProxyProgress;
  }

  devComm->resourceWindow_inlined.ginPeerArray = dc->devicePeers;
  devComm->resourceWindow_inlined.ginPeerArrayCount = custom ? (peers.empty() ? -1 : (int)peers.size()) : 0;
  devComm->resourceWindow_inlined.ginNoStrongSignals = !backend.supportsStrongSignals;
  {
    progress.writePending.store(true);
    std::unique_lock<std::shared_timed_mutex> lock(progress.mutex);
    progress.writePending.store(false);
    dc->next = state.devComms;
    state.devComms = dc;
    if (needsProgress && !progress.nthreads) {
      for (int i = 0; i < state.proxyNthreads; i++) {
        progress.threads[i] = std::thread(ncclGinProgress, &state, i);
        progress.nthreads++;
        ncclSetThreadName(progress.threads[i], "PCCL GIN %d/%d", comm->hggcDev, i);
      }
    }
  }
  return ncclSuccess;

fail:
  NCCLCHECKIGNORE(ginDestroyContexts(state, dc), ret);
  return ret;
}

ncclResult_t ncclGinDevCommSetup(pcclComm* comm, const ncclDevCommRequirements* reqs, ncclDevComm* devComm) {
  auto& state = comm->ginState;
  std::vector<int> peers;
  // Old kernels always read the first backend's window handles.
  const bool legacy = reqs->size <= offsetof(ncclDevCommRequirements, ginCustomStride);
  struct Request {
    ncclResult_t result;
    unsigned candidates;
    int contexts, signals, counters, stride;
  };
  std::vector<Request> requests(comm->nRanks);
  auto& local = requests[comm->rank];
  local.result = ginContextPeers(comm, reqs, peers);
  local.stride = devComm->ginContextStride;
  local.contexts = reqs->ginContextCount;
  local.signals = reqs->ginSignalCount;
  local.counters = reqs->ginCounterCount;
  if (local.contexts <= 0 || local.contexts > INT_MAX - NCCL_GIN_MAX_CONNECTIONS) local.result = ncclInvalidArgument;
  for (int i = 0; i < state.numActiveBackends; i++) {
    auto& backend = state.backends[i];
    if (legacy && i != 0) break;
    if (reqs->ginType != NCCL_GIN_TYPE_NONE && reqs->ginType != backend.ginType) continue;
    if (reqs->ginStrongSignalsRequired && !backend.supportsStrongSignals) continue;
    if (reqs->ginVaSignalsRequired && !backend.supportsVASignals) continue;
    local.candidates |= 1u << i;
  }
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, requests.data(), sizeof(Request)));
  bool checkPeers = local.stride == 0;
  for (auto& peer : requests) {
    if (peer.result != ncclSuccess) return peer.result;
    if (peer.contexts != local.contexts || peer.signals != local.signals || peer.counters != local.counters) {
      WARN("Inconsistent GIN context, signal or counter counts across ranks");
      return ncclInvalidUsage;
    }
    checkPeers |= peer.stride != local.stride;
    local.candidates &= peer.candidates;
  }
  if (checkPeers) NCCLCHECK(ginValidatePeerPairs(comm, peers));
  if (local.candidates == 0) WARN("No common GIN backend meets the requested type and signal capabilities");
  ncclResult_t ret = ncclInvalidUsage;
  for (int i = 0; i < state.numActiveBackends; i++) {
    if (!(local.candidates & (1u << i))) continue;
    int count = state.backends[i].ginCommCount;
    int total = ROUNDUP(local.contexts, count);
    ret = ginTryContext(comm, reqs, devComm, i, peers, total);
    if (ret == ncclSuccess) return ret;
    memset(devComm->ginHandles, 0, sizeof(devComm->ginHandles));
    memset(devComm->ginNetDeviceTypes, 0, sizeof(devComm->ginNetDeviceTypes));
    if (*comm->abortFlag) return ret;
  }
  return ret;
}

ncclResult_t ncclGinDevCommFree(pcclComm* comm, const ncclDevComm* devComm) {
  auto& state = comm->ginState;
  auto& progress = *state.progress;
  progress.writePending.store(true);
  std::unique_lock<std::shared_timed_mutex> lock(progress.mutex);
  progress.writePending.store(false);
  auto** link = &state.devComms;
  while (*link && (*link)->devHandles[0]->handle != devComm->ginHandles[0]) link = &(*link)->next;
  if (!*link) return ncclInvalidUsage;
  auto* dc = *link;
  *link = dc->next;
  lock.unlock();
  return ginDestroyContexts(state, dc);
}

ncclResult_t ncclGinHostFinalize(pcclComm* comm) {
  auto& state = comm->ginState;
  ncclResult_t ret = ncclSuccess;
  if (state.progress) {
    state.progress->stop.store(true);
    for (int i = 0; i < state.progress->nthreads; i++) state.progress->threads[i].join();
    delete state.progress;
    state.progress = nullptr;
  }
  while (state.devComms) {
    auto* dc = state.devComms;
    state.devComms = dc->next;
    NCCLCHECKIGNORE(ginDestroyContexts(state, dc), ret);
  }
  for (int b = 0; b < state.numActiveBackends; b++) {
    auto& backend = state.backends[b];
    for (int n = 0; n < backend.ginCommCount; n++) {
      if (backend.ginComms[n]) NCCLCHECKIGNORE(backend.ncclGin->closeColl(backend.ginComms[n]), ret);
      backend.ginComms[n] = nullptr;
    }
    backend.ginCommCount = 0;
  }
  state.connected = false;
  return ret;
}

ncclResult_t ncclGinRegister(pcclComm* comm, void* address, size_t size,
                             void** ginHostWins, ncclGinWindow_t* ginDevWins,
                             int winFlags, bool multiSegment, int memType) {
  auto& state = comm->ginState;
  int mrFlags = (winFlags & NCCL_WIN_STRICT_ORDERING) ? NCCL_NET_MR_FLAG_FORCE_SO : 0;
  ncclResult_t ret = ncclSuccess;
  for (int b = 0; b < state.numActiveBackends; b++) {
    auto& backend = state.backends[b];
    for (int n = 0; n < backend.ginCommCount; n++) {
      if (multiSegment && !(backend.ginProps[n].ptrSupport & NCCL_PTR_DMABUF)) {
        WARN("GIN %s requires DMA-BUF for multi-segment windows", backend.ncclGin->name);
        ret = ncclInvalidArgument;
        goto fail;
      }
      int i = b * NCCL_GIN_MAX_CONNECTIONS + n;
      ret = backend.ncclGin->regMrSym(backend.ginComms[n], address, size, memType, mrFlags,
                                      &ginHostWins[i], &ginDevWins[i]);
      if (ret != ncclSuccess) ginHostWins[i] = nullptr;
      else if (!ginHostWins[i]) ret = ncclSystemError;
      NCCLCHECKGOTO(ginAgreeResult(comm, ret), ret, fail);
    }
  }
  return ncclSuccess;
fail:
  NCCLCHECKIGNORE(ncclGinDeregister(comm, ginHostWins), ret);
  return ret;
}

ncclResult_t ncclGinDeregister(pcclComm* comm, void** ginHostWins) {
  auto& state = comm->ginState;
  ncclResult_t ret = ncclSuccess;
  for (int b = 0; b < state.numActiveBackends; b++) {
    auto& backend = state.backends[b];
    for (int n = 0; n < backend.ginCommCount; n++) {
      auto& handle = ginHostWins[b * NCCL_GIN_MAX_CONNECTIONS + n];
      if (handle) NCCLCHECKIGNORE(backend.ncclGin->deregMrSym(backend.ginComms[n], handle), ret);
      handle = nullptr;
    }
  }
  return ret;
}

ncclResult_t ncclGinQueryLastError(pcclGinState* state, bool* hasError) {
  *hasError = false;
  std::shared_lock<std::shared_timed_mutex> lock;
  if (state->progress) lock = std::shared_lock<std::shared_timed_mutex>(state->progress->mutex);
  for (auto* dc = state->devComms; dc; dc = dc->next) {
    auto& backend = state->backends[dc->backendIndex];
    if (!backend.ncclGin->queryLastError) continue;
    for (int n = 0; n < backend.ginCommCount; n++) {
      NCCLCHECK(backend.ncclGin->queryLastError(dc->ginCtx[n], hasError));
      if (*hasError) return ncclSuccess;
    }
  }
  return ncclSuccess;
}
