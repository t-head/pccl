/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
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

NCCL_PARAM(GinEnable, "GIN_ENABLE", 1);

ncclResult_t getGlobalGinType(struct pcclComm* comm, ncclGinType_t* ginType) {
  if (comm == nullptr || ginType == nullptr) {
    return ncclInternalError;
  }

  if (comm->globalGinSupport != NCCL_GIN_CONNECTION_FULL) {
    *ginType = NCCL_GIN_TYPE_NONE;
    return ncclSuccess;
  }

  *ginType = comm->sharedRes->ginState.ginType;
  return ncclSuccess;
}

ncclResult_t getGlobalRailedGinType(struct pcclComm* comm, ncclGinType_t* ginType) {
  if (comm == nullptr || ginType == nullptr) {
    return ncclInternalError;
  }

  if (comm->globalGinSupport == NCCL_GIN_CONNECTION_NONE) {
    *ginType = NCCL_GIN_TYPE_NONE;
    return ncclSuccess;
  }
  *ginType = comm->sharedRes->ginState.ginType;
  return ncclSuccess;
}

ncclResult_t setLocalGinType(struct pcclComm* comm) {
  if (comm == nullptr || comm->sharedRes->ginState.ncclGin == nullptr) {
    return ncclInternalError;
  }
  pcclGinState& ginState = comm->sharedRes->ginState;
  ginState.ginType = NCCL_GIN_TYPE_NONE;

  if (!ncclParamGinEnable()) {
    return ncclSuccess;
  }

  ncclNetProperties_v12_t props;
  NCCLCHECK(ginState.ncclGin->getProperties(0, &props));
  if (props.netDeviceType == NCCL_NET_DEVICE_GIN_PROXY ||
      props.netDeviceType == NCCL_NET_DEVICE_GIN_GDAKI ||
      props.netDeviceType == PCCLX_NET_DEVICE_GIN_TROCE ||
      props.netDeviceType == PCCLX_NET_DEVICE_GIN_EIC) {
    // NOTE: The following cast is valid because ncclGinType_t variant values
    // should match NCCL_NET_DEVICE_GIN_* values from `enum ncclNetDeviceType`.
    ginState.ginType = static_cast<ncclGinType_t>(props.netDeviceType);

    if (ginState.ginType == NCCL_GIN_TYPE_PROXY) {
      NCCLCHECK(ncclGinProxyInit(&ginState.ncclGin));
    }
    return ncclSuccess;
  }
  WARN("Cannot get gin type: pcclGin is not null but net device type (%d) is not a gin type",
       props.netDeviceType);
  return ncclInternalError;
}

void* ncclGinProgress(struct pcclGinState* ginState_) {
  struct pcclGinState* ginState = (struct pcclGinState*)ginState_;
  while (1) {
    std::unique_lock<std::mutex> lock(ginState->mutex);
    if (ginState->ginProgress == 1) {
      struct pcclGinStateDevComm* dc = ginState->devComms;
      while (dc) {
        for (int n = 0; n < ginState->ginCommCount; n++) {
          ncclResult_t ret = ginState->ncclGin->ginProgress(dc->ginCtx[n]);
          if (ret != ncclSuccess) {
            COMPILER_ATOMIC_STORE(&ginState->asyncResult, ret, std::memory_order_release);
            INFO(NCCL_ALL, "%s:%d -> %d [GIN Progress Thread]", __FILE__, __LINE__, ret);
            ginState->ginProgress = -2;
            return NULL;
          }
        }
        dc = dc->next;
      }
      lock.unlock();
      std::this_thread::yield();
    } else if (ginState->ginProgress == -1) {
      return NULL;
    } else if (ginState->ginProgress == 0) {
      ginState->cond.wait(lock);
    } else {
      INFO(NCCL_ALL, "%s:%d -> [GIN Progress Thread] state unknown %d", __FILE__, __LINE__, ginState->ginProgress);
      ginState->ginProgress = -2;
      return NULL;
    }
  }
}

NCCL_PARAM(GinNconnections, "GIN_NCONNECTIONS", -2);

bool pcclGinDeviceMatchesNet(const ncclNetProperties_t& netProps, const ncclNetProperties_v12_t& ginProps) {
  return netProps.guid == ginProps.guid && netProps.port == ginProps.port &&
         netProps.pciPath && ginProps.pciPath && strcmp(netProps.pciPath, ginProps.pciPath) == 0;
}

static ncclResult_t pcclGinGetDeviceFromNetDevice(struct pcclComm* comm, int netDev, int* ginDev) {
  struct pcclGinState* ginState = &comm->sharedRes->ginState;
  *ginDev = netDev;
  if (ginState->ginType != NCCL_GIN_TYPE_GDAKI && ginState->ginType != PCCLX_GIN_TYPE_TROCE &&
      ginState->ginType != PCCLX_GIN_TYPE_EIC)
    return ncclSuccess;

  ncclNetProperties_t netProps = {};
  NCCLCHECK(comm->ncclNet->getProperties(netDev, &netProps));
  int ndev;
  NCCLCHECK(ginState->ncclGin->devices(&ndev));
  for (int dev = 0; dev < ndev; dev++) {
    ncclNetProperties_v12_t ginProps = {};
    NCCLCHECK(ginState->ncclGin->getProperties(dev, &ginProps));
    if (pcclGinDeviceMatchesNet(netProps, ginProps)) {
      *ginDev = dev;
      return ncclSuccess;
    }
  }
  WARN("GIN: NET device %d (%s) has no matching device in the selected GIN backend",
       netDev, netProps.name ? netProps.name : "unknown");
  return ncclInvalidUsage;
}

ncclResult_t ncclGinConnectOnce(struct pcclComm* comm) {
  struct pcclGinState* ginState = &comm->sharedRes->ginState;
  if (ginState->connected) return ncclSuccess;

  ncclResult_t ret = ncclSuccess;
  if (ncclParamGinEnable() == 0) {
    WARN("GIN is disabled.");
    return ncclInternalError;
  }

  if (ginState->ncclGin == NULL) {
    WARN("GIN not supported.");
    return ncclInvalidUsage;
  }

  ginState->ginConnectionType = comm->globalGinSupport;
  ginState->ginInstance = comm->ginContext;

  int ndev = 0;
  NCCLCHECK(ginState->ncclGin->devices(&ndev));
  if (ndev <= 0) {
    WARN("No GIN-capable devices found.");
    return ncclInternalError;
  }

  if (!comm->symmetricSupport) {
    WARN("Communicator does not support symmetric memory!");
    return ncclInternalError;
  }

  int nLocalGinDevs;
  int localGinDevs[NCCL_TOPO_MAX_NODES];
  NCCLCHECK(ncclTopoGetLocalGinDevs(comm, localGinDevs, &nLocalGinDevs));
  for (int n = 0; n < nLocalGinDevs; n++)
    NCCLCHECK(pcclGinGetDeviceFromNetDevice(comm, localGinDevs[n], localGinDevs + n));

  void** handles = NULL;
  char* allHandles = NULL;
  void* listenComm = NULL;

  int* ginCommCountHandles = NULL;
  NCCLCHECKGOTO(ncclCalloc(&ginCommCountHandles, comm->nRanks), ret, fail);

  ginState->ginCommCount = nLocalGinDevs;
  if (ginState->ginVersion < 13) {
    ginState->ginCommCount = NCCL_GIN_MAX_CONNECTIONS;
  }

  if (ncclParamGinNconnections() != -2) ginState->ginCommCount = ncclParamGinNconnections();
  ginState->ginCommCount = std::min<int>(NCCL_GIN_MAX_CONNECTIONS, ginState->ginCommCount);

  ginCommCountHandles[comm->rank] = ginState->ginCommCount;
  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, ginCommCountHandles, sizeof(int)), ret, fail);
  for (int r = 0; r < comm->nRanks; r++) {
    ginState->ginCommCount = std::min(ginState->ginCommCount, ginCommCountHandles[r]);
  }

  NCCLCHECKGOTO(ncclCalloc(&allHandles, (size_t)comm->nRanks * NCCL_NET_HANDLE_MAXSIZE), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&handles, comm->nRanks), ret, fail);

  int nGinRanks;
  int myGinRank;
  if (ginState->ginConnectionType == NCCL_GIN_CONNECTION_FULL) {
    nGinRanks = comm->nRanks;
    myGinRank = comm->rank;
    for (int r = 0; r < nGinRanks; r++) {
      handles[r] = allHandles + r * NCCL_NET_HANDLE_MAXSIZE;
    }
  } else {
    ncclTeam_t railTeam = ncclTeamRail(comm);
    nGinRanks = railTeam.nRanks;
    myGinRank = railTeam.rank;
    for (int r = 0; r < nGinRanks; r++) {
      int worldRank = ncclTeamRankToWorld(comm, railTeam, r);
      handles[r] = allHandles + worldRank * NCCL_NET_HANDLE_MAXSIZE;
    }
  }

  {
    char buf[256]; int off = 0;
    for (int i = 0; i < nLocalGinDevs && off < 250; i++)
      off += snprintf(buf+off, 256-off, "%s%d", i?",":"", localGinDevs[i]);
    INFO(NCCL_INIT, "GIN bind: rank %d busId %lx nConns %d ginDevs=[%s] (nLocalGinDevs=%d)",
         comm->rank, comm->busId, ginState->ginCommCount, buf, nLocalGinDevs);
  }

  for (int n = 0; n < ginState->ginCommCount; n++) {
    NCCLCHECKGOTO(
      ginState->ncclGin->listen(ginState->ginInstance, localGinDevs[n%nLocalGinDevs],
                                allHandles + NCCL_NET_HANDLE_MAXSIZE * comm->rank, &listenComm),
      ret, fail);

    NCCLCHECKGOTO(ginState->ncclGin->getProperties(localGinDevs[n%nLocalGinDevs], ginState->ginProps+n),
      ret, fail);

    NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allHandles, NCCL_NET_HANDLE_MAXSIZE), ret, fail);

    NCCLCHECKGOTO(ginState->ncclGin->connect(comm->ginContext, handles, nGinRanks, myGinRank,
          listenComm, ginState->ginComms + n),
        ret, fail);

    // Do not retry a close callback that may already have consumed its listener.
    void* closingListenComm = listenComm;
    listenComm = NULL;
    NCCLCHECKGOTO(ginState->ncclGin->closeListen(closingListenComm), ret, fail);
  }
  free(handles);
  handles = NULL;
  free(allHandles);
  allHandles = NULL;
  free(ginCommCountHandles);
  ginCommCountHandles = NULL;

exit:
  if (ret == ncclSuccess) ginState->connected = true;
  return ret;
fail:
  if (listenComm) NCCLCHECKIGNORE(ginState->ncclGin->closeListen(listenComm), ret);
  if (allHandles)
    free(allHandles);
  if (handles)
    free(handles);
  if (ginCommCountHandles)
    free(ginCommCountHandles);
  goto exit;
}

ncclResult_t ncclGinDevCommSetup(struct pcclComm* comm, struct ncclDevCommRequirements const* reqs,
    struct ncclDevComm* devComm) {
  struct pcclGinState* ginState = &comm->sharedRes->ginState;

  devComm->ginSignalCount = reqs->ginSignalCount;
  devComm->ginCounterCount = reqs->ginCounterCount;

  int nContextsTotal = reqs->ginContextCount;
  if (ginState->ginVersion < 13) {
    nContextsTotal = ginState->ginCommCount;
  }
  devComm->ginContextCount = nContextsTotal;
  devComm->ginConnectionCount = ginState->ginCommCount;

  if (!reqs->ginExclusiveContexts) {
    // Shared-context reuse not yet implemented.
  }

  nContextsTotal = ROUNDUP(nContextsTotal, ginState->ginCommCount);
  int nContextsPerComm = nContextsTotal / ginState->ginCommCount;
  INFO(NCCL_INIT, "devCommCreate: creating %d contexts: %d GIN connections with %d contexts each (%d contexts total requested)",
      nContextsTotal, ginState->ginCommCount, nContextsPerComm, reqs->ginContextCount);

  struct pcclGinStateDevComm* ginStateDevComm = NULL;
  NCCLCHECK(ncclCalloc(&ginStateDevComm, 1));
  ginStateDevComm->contextCount = nContextsTotal;
  ncclResult_t ret = ncclSuccess;

  ncclGinConfig_t ginConfig = {
    reqs->ginSignalCount,
    reqs->ginCounterCount,
    nContextsPerComm,
    reqs->ginQueueDepth,
    reqs->ginTrafficClass != NCCL_CONFIG_UNDEF_INT ? reqs->ginTrafficClass :
      (comm->config.trafficClass != NCCL_CONFIG_UNDEF_INT ? comm->config.trafficClass : NCCL_NET_TRAFFIC_CLASS_UNDEF)
  };

  for (int n = 0; n < ginState->ginCommCount; n++) {
    NCCLCHECKGOTO(ginState->ncclGin->createContext(
                    ginState->ginComms[n], &ginConfig, &ginStateDevComm->ginCtx[n], &ginStateDevComm->devHandles[n]),
                  ret, end);
    devComm->ginNetDeviceTypes[n] = ginStateDevComm->devHandles[n]->netDeviceType;
    devComm->ginHandles[n] = ginStateDevComm->devHandles[n]->handle;
    if (ginStateDevComm->devHandles[n]->needsProxyProgress) ginState->needsProxyProgress = 1;
  }

  if (ginState->needsProxyProgress && ginState->ginProgress == 0) {
    ginState->ginProgress = 1;
    ginState->thread = std::thread(ncclGinProgress, ginState);
    ncclSetThreadName(ginState->thread, "PCCL GIN Progress%2d", comm->hggcDev);
  }

  {
    std::unique_lock<std::mutex> lock(ginState->mutex);
    struct pcclGinStateDevComm* last = ginState->devComms;
    if (last) {
      while (last->next) last = last->next;
      last->next = ginStateDevComm;
    } else {
      ginState->devComms = ginStateDevComm;
    }
  }

end:
  if (ret != ncclSuccess) {
    for (int n = 0; n < ginState->ginCommCount; n++) {
      if (ginStateDevComm->ginCtx[n])
        ginState->ncclGin->destroyContext(ginStateDevComm->ginCtx[n]);
    }
    free(ginStateDevComm);
  }
  return ret;
}

ncclResult_t ncclGinDevCommFree(struct pcclComm* comm, struct ncclDevComm const* devComm) {
  struct pcclGinState* ginState = &comm->sharedRes->ginState;
  std::unique_lock<std::mutex> lock(ginState->mutex);

  struct pcclGinStateDevComm* dc = ginState->devComms, *prevDc = NULL;
  while (1) {
    if (dc == NULL) {
      WARN("Dev comm not found\n");
      return ncclInternalError;
    }
    if (dc->devHandles[0]->handle == devComm->ginHandles[0]) break;
    prevDc = dc;
    dc = dc->next;
  }

  if (prevDc) prevDc->next = dc->next;
  else ginState->devComms = dc->next;
  lock.unlock();

  for (int n = 0; n < ginState->ginCommCount; n++) {
    NCCLCHECK(ginState->ncclGin->destroyContext(dc->ginCtx[n]));
  }
  free(dc);
  return ncclSuccess;
}

ncclResult_t ncclGinHostFinalize(struct pcclComm* comm) {
  struct pcclGinState* ginState = &comm->sharedRes->ginState;
  if (!ginState->connected) return ncclSuccess;

  if (ginState->needsProxyProgress) {
    {
      std::lock_guard<std::mutex> lock(ginState->mutex);
      comm->sharedRes->ginState.ginProgress = -1;
      ginState->cond.notify_one();
    }
    ginState->thread.join();
  }

  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginComms[n] != NULL) {
      NCCLCHECK(ginState->ncclGin->closeColl(ginState->ginComms[n]));
      ginState->ginComms[n] = NULL;
    }
  }
  memset((void*)ginState, 0, sizeof(*ginState));
  return ncclSuccess;
}

ncclResult_t ncclGinRegister(struct pcclComm* comm, void* address, size_t size,
                             void* ginHostWins[NCCL_GIN_MAX_CONNECTIONS],
                             ncclGinWindow_t ginDevWins[NCCL_GIN_MAX_CONNECTIONS],
                             int winFlags, bool multiSegment, int memType) {
  struct pcclGinState* ginState = &comm->sharedRes->ginState;
  if (multiSegment) {
    for (int n = 0; n < ginState->ginCommCount; n++) {
      if (!(ginState->ginProps[n].ptrSupport & NCCL_PTR_DMABUF)) {
        WARN("GIN %s requires each rank's window to lie within one allocation when DMA-BUF registration is unavailable.",
             ginState->ncclGin->name);
        return ncclInvalidArgument;
      }
    }
  }
  int mrFlags = (winFlags & NCCL_WIN_STRICT_ORDERING) ? NCCL_NET_MR_FLAG_FORCE_SO : 0;
  for (int n = 0; n < ginState->ginCommCount; n++) {
    void* handle = nullptr;
    ncclResult_t ret = ginState->ncclGin->regMrSym(ginState->ginComms[n], address, size, memType, mrFlags,
                                                    &handle, &ginDevWins[n]);
    if (ret != ncclSuccess || !handle) {
      WARN("rank %d - GIN symmetric registration failed: buff %p, size %zu", comm->rank, address, size);
      if (ret == ncclSuccess) ret = ncclSystemError;
      // Only preceding connections own handles for this registration.
      for (int i = 0; i < n; i++) {
        NCCLCHECKIGNORE(ginState->ncclGin->deregMrSym(ginState->ginComms[i], ginHostWins[i]), ret);
        ginHostWins[i] = nullptr;
        ginDevWins[i] = nullptr;
      }
      return ret;
    }
    ginHostWins[n] = handle;
  }
  return ncclSuccess;
}

ncclResult_t ncclGinDeregister(struct pcclComm* comm, void* ginHostWins[NCCL_GIN_MAX_CONNECTIONS]) {
  struct pcclGinState* ginState = &comm->sharedRes->ginState;
  ncclResult_t ret = ncclSuccess;
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginHostWins[n]) NCCLCHECKIGNORE(ginState->ncclGin->deregMrSym(ginState->ginComms[n], ginHostWins[n]), ret);
    ginHostWins[n] = nullptr;
  }
  return ret;
}

ncclResult_t ncclGinQueryLastError(struct pcclGinState* ginState, bool* hasError) {
  *hasError = false;
  struct pcclGinStateDevComm* dc = ginState->devComms;
  while (dc) {
    for (int n = 0; n < ginState->ginCommCount; n++) {
      NCCLCHECK(ginState->ncclGin->queryLastError(dc->ginCtx[n], hasError));
      if (*hasError) return ncclSuccess;
    }
    dc = dc->next;
  }
  return ncclSuccess;
}
