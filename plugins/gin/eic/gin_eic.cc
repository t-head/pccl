/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <mutex>
#include <new>

#include "alloc.h"
#include "gin_host_eic.h"
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"
#include "transport/net_ib/common.h"

extern int64_t ncclParamGinType();

static std::mutex eicDevicesMutex;
static int eicDeviceCount = 0;
static int eicReferences = 0;
static int eicDevices[MAX_IB_DEVS];

static int eicIbDevice(int index) {
  std::lock_guard<std::mutex> lock(eicDevicesMutex);
  return index >= 0 && index < eicDeviceCount ? eicDevices[index] : -1;
}

static ncclResult_t eicInit(void** ctx, uint64_t, ncclDebugLogger_t log) {
  *ctx = nullptr;
  const int64_t type = ncclParamGinType();
  if (type != -1 && type != PCCLX_GIN_TYPE_EIC) return ncclInvalidUsage;

  NCCLCHECK(ncclIbInitDevices(log, nullptr));
  ncclResult_t status = ncclSuccess;
  ncclNetCommConfig_t* config = nullptr;
  {
    std::lock_guard<std::mutex> lock(eicDevicesMutex);
    if (eicReferences == 0) {
      eicDeviceCount = 0;
      for (int dev = 0; dev < ncclNIbDevs; dev++) {
        if (ncclIbDevs[dev].ibProvider == IB_PROVIDER_EIC) eicDevices[eicDeviceCount++] = dev;
      }
    }

    status = eicDeviceCount > 0 ? ncclGinEicLoad() : ncclInvalidUsage;
    if (status == ncclSuccess) status = ncclCalloc(&config, 1);
    if (status == ncclSuccess) eicReferences++;
    else if (eicReferences == 0) ncclGinEicUnload();
  }

  if (status != ncclSuccess) {
    NCCLCHECKIGNORE(ncclIbFinalizeDevices(), status);
    return status;
  }
  config->trafficClass = NCCL_NET_TRAFFIC_CLASS_UNDEF;
  *ctx = config;
  return ncclSuccess;
}

static ncclResult_t eicFinalize(void* ctx) {
  NCCLCHECK(ncclGinIbFinalize(ctx));
  std::lock_guard<std::mutex> lock(eicDevicesMutex);
  if (--eicReferences == 0) {
    eicDeviceCount = 0;
    ncclGinEicUnload();
  }
  return ncclSuccess;
}

static ncclResult_t eicGetDevices(int* count) {
  std::lock_guard<std::mutex> lock(eicDevicesMutex);
  *count = eicDeviceCount;
  return ncclSuccess;
}

static ncclResult_t eicGetProperties(int dev, ncclNetProperties_v12_t* props) {
  const int ibDev = eicIbDevice(dev);
  if (ibDev < 0) return ncclInvalidArgument;
  ncclNetProperties_v6_t source{};
  NCCLCHECK(ncclIbGetPhysProperties(ibDev, &source));
  *props = {};
  ncclGinIbFillV12Properties(source, props);
  props->ptrSupport &= ~NCCL_PTR_DMABUF;
  props->netDeviceType = PCCLX_NET_DEVICE_GIN_EIC;
  props->netDeviceVersion = PCCLX_GIN_EIC_VERSION;
  props->vProps.devs[0] = dev;
  return ncclSuccess;
}

static ncclResult_t eicListen(void*, int dev, void* handle, void** output) {
  const int ibDev = eicIbDevice(dev);
  if (ibDev < 0) return ncclInvalidArgument;
  return ncclNetIb.listen(ibDev, handle, output);
}

static ncclResult_t eicConnect(void* ctx, void** handles, int ranks, int rank,
                              void* listener, void** output) {
  *output = nullptr;
  if (ranks <= 0) return ncclInvalidArgument;
  int gpu;
  HGGCCHECK(hggcGetDevice(&gpu));
  if (ncclIbPeerMemSupport() != ncclSuccess) {
    WARN("GIN/EIC: GPU %d requires alixpu_peermem for VA registration", gpu);
    return ncclInvalidUsage;
  }

  void* connected = nullptr;
  NCCLCHECK(ncclGinIbConnect(ctx, handles, ranks, rank, listener, &connected));
  auto* net = static_cast<ncclGinIbCollComm*>(connected);
  auto* comm = new (std::nothrow) EicCollComm{};
  int* providers = nullptr;
  int provider = ncclIbDevs[net->dev].ibProvider;
  ncclResult_t status = ncclSuccess;
  if (comm == nullptr) {
    status = ncclSystemError;
    goto fail;
  }
  comm->net = net;
  comm->peers = new (std::nothrow) EicCollComm::PeerStatus[ranks]{};
  if (comm->peers == nullptr) {
    status = ncclSystemError;
    goto fail;
  }

  // Exchange the same provider tag as the TROCE plugin before sending
  // any EIC-specific records.
  NCCLCHECKGOTO(ncclIbMalloc(reinterpret_cast<void**>(&providers), sizeof(*providers) * ranks), status, fail);
  NCCLCHECKGOTO(net->allGather(net, &provider, providers, sizeof(provider)), status, fail);
  for (int peer = 0; peer < ranks; peer++) {
    if (providers[peer] != IB_PROVIDER_EIC) {
      WARN("GIN/EIC: incompatible provider %d from rank %d", providers[peer], peer);
      status = ncclInvalidUsage;
      goto fail;
    }
  }
  NCCLCHECKGOTO(ncclFree(providers), status, fail);
  *output = comm;
  return ncclSuccess;

fail:
  if (providers != nullptr) (void)ncclFree(providers);
  (void)ncclGinIbCloseColl(net);
  if (comm != nullptr) delete[] comm->peers;
  delete comm;
  return status;
}

extern "C" {
ncclGin_v13_t pcclGinPlugin_v13 = {
  "GIN_IB_EIC",
  eicInit,
  eicGetDevices,
  eicGetProperties,
  eicListen,
  eicConnect,
  ncclGinEicCreateContext,
  ncclGinEicRegMrSym,
  nullptr,
  ncclGinEicDeregMrSym,
  ncclGinEicDestroyContext,
  ncclGinEicCloseColl,
  ncclGinIbCloseListen,
  nullptr,
  nullptr,
  nullptr,
  nullptr,
  nullptr,
  ncclGinEicProgress,
  ncclGinEicQueryLastError,
  eicFinalize
};
}
