/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <dlfcn.h>
#include <endian.h>
#include <limits.h>
#include <string.h>
#include <unistd.h>

#include <map>
#include <memory>
#include <mutex>
#include <new>

#include "alloc.h"
#include "fic2_abi.h"
#include "gin_host_eic.h"
#include "param.h"
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"
#include "transport/net_ib/connect.h"

PCCL_PARAM(GinEicQpDepth, "GIN_EIC_QP_DEPTH", 1024);
extern int64_t ncclParamIbPkey();
extern int64_t ncclParamIbSl();
extern int64_t ncclParamIbTc();
extern int64_t ncclParamGinErrorQuerySec();

static constexpr size_t EIC_PAGE_SIZE = 4096;
static constexpr size_t EIC_GPU_QUEUE_ALIGN = 1u << 16;

#define PCCL_EIC_SEND_WQE_BB 128
#define PCCL_EIC_CQE_SIZE 64
#define PCCL_EIC_CQE_EP_FACTOR 2

template <typename T>
class EicHostGpuMem {
 public:
  T* host = nullptr;
  T* gpu = nullptr;
  size_t count = 0;

  ncclResult_t allocate(size_t n) {
    if (n > SIZE_MAX / sizeof(T)) return ncclInvalidArgument;
    count = n;
    if (n == 0) return ncclSuccess;
    NCCLCHECK(ncclCalloc(&host, n));
    HGGCCHECK(hggcMalloc((void**)&gpu, n * sizeof(T)));
    HGGCCHECK(hggcMemset(gpu, 0, n * sizeof(T)));
    return ncclSuccess;
  }

  ncclResult_t copyToGpu() {
    if (count == 0) return ncclSuccess;
    HGGCCHECK(hggcMemcpy(gpu, host, count * sizeof(T), hggcMemcpyHostToDevice));
    return ncclSuccess;
  }

  void release() {
    if (host != nullptr) (void)ncclFree(host);
    if (gpu != nullptr) (void)hggcFree(gpu);
    host = nullptr;
    gpu = nullptr;
    count = 0;
  }

  ncclResult_t releaseChecked() {
    if (gpu != nullptr) {
      HGGCCHECK(hggcFree(gpu));
      gpu = nullptr;
    }
    NCCLCHECK(ncclFree(host));
    count = 0;
    return ncclSuccess;
  }

  ~EicHostGpuMem() { release(); }
};

static ncclResult_t directAlignedAlloc(void** ptr, size_t bytes) {
  size_t size = (bytes + EIC_PAGE_SIZE - 1) & ~(EIC_PAGE_SIZE - 1);
  if (size == 0) size = EIC_PAGE_SIZE;
  HGGCCHECK(hggcMalloc(ptr, size));
  return ncclSuccess;
}

static ncclResult_t directControlAlloc(void** base, void** aligned, size_t bytes,
                                       int fillByte) {
  size_t size = bytes + EIC_GPU_QUEUE_ALIGN - 1;
  HGGCCHECK(hggcMalloc(base, size));
  int syncMemops = 1;
  HGCHECK(hgPointerSetAttribute(&syncMemops, HG_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                                (HGdeviceptr)*base));
  HGGCCHECK(hggcMemset(*base, fillByte, size));
  *aligned = (void*)(((uintptr_t)*base + EIC_GPU_QUEUE_ALIGN - 1) &
                     ~(EIC_GPU_QUEUE_ALIGN - 1));
  return ncclSuccess;
}

struct DirectMmioMapping {
  void* gpuPage;
  unsigned refs;
  bool ownsRegistration;
};

static std::mutex directMmioMutex;
static std::map<void*, DirectMmioMapping> directMmioMappings;

static ncclResult_t directMapMmio(void* reg, void** gpuReg) {
  if (reg == nullptr || gpuReg == nullptr) return ncclInvalidArgument;
  size_t pageSize = (size_t)sysconf(_SC_PAGESIZE);
  void* page = (void*)((uintptr_t)reg & ~(pageSize - 1));
  size_t offset = (uintptr_t)reg - (uintptr_t)page;
  std::lock_guard<std::mutex> lock(directMmioMutex);
  auto it = directMmioMappings.find(page);
  if (it != directMmioMappings.end()) {
    it->second.refs++;
    *gpuReg = (void*)((uintptr_t)it->second.gpuPage + offset);
    return ncclSuccess;
  }

  hggcError_t hstatus = hggcHostRegister(
    page, pageSize, hggcHostRegisterPortable | hggcHostRegisterMapped |
                    hggcHostRegisterIoMemory);
  bool owns = hstatus == hggcSuccess;
  if (hstatus == hggcErrorHostMemoryAlreadyRegistered) {
    (void)hggcGetLastError();
  } else if (hstatus != hggcSuccess) {
    WARN("GIN/EIC failed to map MMIO page %p: hggc=%d", page, hstatus);
    return ncclSystemError;
  }

  void* gpuPage = nullptr;
  hstatus = hggcHostGetDevicePointer(&gpuPage, page, 0);
  if (hstatus != hggcSuccess) {
    if (owns) (void)hggcHostUnregister(page);
    return ncclSystemError;
  }
  directMmioMappings[page] = {gpuPage, 1, owns};
  *gpuReg = (void*)((uintptr_t)gpuPage + offset);
  return ncclSuccess;
}

static ncclResult_t directUnmapMmio(void* reg) {
  if (reg == nullptr) return ncclSuccess;
  size_t pageSize = (size_t)sysconf(_SC_PAGESIZE);
  void* page = (void*)((uintptr_t)reg & ~(pageSize - 1));
  std::lock_guard<std::mutex> lock(directMmioMutex);
  auto it = directMmioMappings.find(page);
  if (it == directMmioMappings.end()) return ncclInternalError;
  if (it->second.refs > 1) {
    it->second.refs--;
    return ncclSuccess;
  }
  if (it->second.ownsRegistration) HGGCCHECK(hggcHostUnregister(page));
  directMmioMappings.erase(it);
  return ncclSuccess;
}

static void* eicLibrary;
static pcclEicFunctionTable eicFunctions;

ncclResult_t ncclGinEicLoad() {
  if (eicLibrary != nullptr) return ncclSuccess;
  eicLibrary = dlopen("libfic2.so", RTLD_NOW | RTLD_LOCAL);
  if (eicLibrary == nullptr) eicLibrary = dlopen("libfic2.so.1", RTLD_NOW | RTLD_LOCAL);
  if (eicLibrary != nullptr) {
    eicFunctions.createCq = reinterpret_cast<decltype(eicFunctions.createCq)>(
      dlsym(eicLibrary, "eic_create_cq_custom"));
    if (eicFunctions.createCq != nullptr) return ncclSuccess;
    ncclGinEicUnload();
  }
  INFO(NCCL_NET, "GIN/EIC: libfic2 GPU CQ ABI unavailable");
  return ncclInvalidUsage;
}

void ncclGinEicUnload() {
  if (eicLibrary != nullptr) dlclose(eicLibrary);
  eicLibrary = nullptr;
  eicFunctions = {};
}

struct EicQpEndpoint {
  uint32_t qpn;
  uint16_t lid;
  uint8_t mtu;
  uint8_t reserved;
  uint8_t gid[16];
};

struct EicQp {
  struct ibv_qp* qp = nullptr;
  uint8_t dscpSelect = 0;
  struct ibv_cq* sendCq = nullptr;
  struct ibv_cq* recvCq = nullptr;
  struct pcclEicQpContext qpContext = {};
  struct pcclEicCqContext sendCqContext = {};
  struct pcclEicCqContext recvCqContext = {};
  void* sqBase = nullptr;
  void* rqBase = nullptr;
  void* sendCqBase = nullptr;
  void* recvCqBase = nullptr;
  void* sq = nullptr;
  void* rq = nullptr;
  void* sendCqBuffer = nullptr;
  void* recvCqBuffer = nullptr;
  void* sqDoorbellGpu = nullptr;
  void* cqDoorbellGpu = nullptr;
  size_t sqLength = 0;
  size_t rqLength = 0;
  size_t cqLength = 0;
};

struct EicContext {
  ncclIbStats asyncStats{};
  EicCollComm* comm = nullptr;
  const pcclEicFunctionTable* functions = &eicFunctions;
  uint8_t port = 1;
  uint8_t trafficClass = 0;
  uint8_t serviceLevel = 0;
  int gidIndex = 0;
  struct ibv_port_attr portAttr = {};
  union ibv_gid gid = {};
  int nContexts = 0;
  int nCounters = 0;
  int nSignals = 0;
  uint32_t queueDepth = 0;
  EicQp* mainQps = nullptr;
  uint64_t* signals = nullptr;
  uint64_t* counters = nullptr;
  struct ibv_mr* signalMr = nullptr;
  EicHostGpuMem<pcclxGinEicMrAddress> remoteSignals;
  EicHostGpuMem<pcclxGinEicGPUContext> gpuContexts;
  EicHostGpuMem<pcclxGinEicQp> gpuMainQps;
  uint64_t* indexPool = nullptr;
  int* lockPool = nullptr;
  void* sinkBuffer = nullptr;
  struct ibv_mr* sinkMr = nullptr;
  EicHostGpuMem<pcclxGinEicReadback> readbacks;
  pcclxGinEicGetSlot* getSlots = nullptr;
  pcclxGinEicReadTarget* readTargets = nullptr;
  uint64_t* readbackBytes = nullptr;
  struct ibv_mr* readbackMr = nullptr;
  ncclNetDeviceHandle_t* deviceHandle = nullptr;
  std::mutex qpScanMutex;
  uint64_t lastQpScanTime = 0;
  bool lastQpScanHadError = false;
};

struct EicMrHandle {
  struct ibv_mr** mrs = nullptr;
  size_t segments = 0;
  EicHostGpuMem<pcclxGinEicMrAddress> local;
  EicHostGpuMem<pcclxGinEicMrAddress> remote;
  EicHostGpuMem<pcclxGinEicMemHandle> device;
  EicMrHandle* next = nullptr;
};

static uint32_t roundUpPowerOfTwo(uint32_t value) {
  uint32_t result = 1;
  while (result < value) result <<= 1;
  return result;
}

static uint32_t eicQueueDepth(int requested) {
  const int64_t depth = requested == 0 ? pcclParamGinEicQpDepth() : requested;
  return depth > 0 && depth <= 32768 ? static_cast<uint32_t>(depth) : 0;
}

static ncclResult_t eicCreateQp(EicContext* context, EicQp* out) {
  uint32_t numWqebb = roundUpPowerOfTwo(
    // A warp of independent thread issuers can reserve two WQEs per lane
    // before publication. Keep the credit window larger than that batch.
    context->queueDepth < 128 ? 128 : context->queueDepth);
  int numCqe = (int)numWqebb;
  out->sqLength = (size_t)numWqebb * PCCL_EIC_SEND_WQE_BB;
  out->rqLength = ((size_t)numWqebb * 32 + 4095) & ~4095ULL;
  out->cqLength = (size_t)numCqe * PCCL_EIC_CQE_EP_FACTOR * PCCL_EIC_CQE_SIZE;

  NCCLCHECK(directControlAlloc(&out->sqBase, &out->sq, out->sqLength, 0));
  NCCLCHECK(directControlAlloc(&out->rqBase, &out->rq, out->rqLength, 0));
  NCCLCHECK(directControlAlloc(&out->sendCqBase, &out->sendCqBuffer,
                               out->cqLength, 0xff));
  NCCLCHECK(directControlAlloc(&out->recvCqBase, &out->recvCqBuffer,
                               out->cqLength, 0xff));

  out->sendCqContext.alloc_type = PCCL_EIC_ALLOC_GPU;
  out->sendCqContext.addr = out->sendCqBuffer;
  out->sendCqContext.len = out->cqLength;
  out->sendCq = context->functions->createCq(
    context->comm->net->ib.context, numCqe, &out->sendCqContext, nullptr, 0);
  if (out->sendCq == nullptr) return ncclSystemError;
  out->sendCq->cq_context = &context->asyncStats;

  out->recvCqContext.alloc_type = PCCL_EIC_ALLOC_GPU;
  out->recvCqContext.addr = out->recvCqBuffer;
  out->recvCqContext.len = out->cqLength;
  out->recvCq = context->functions->createCq(
    context->comm->net->ib.context, numCqe, &out->recvCqContext, nullptr, 0);
  if (out->recvCq == nullptr) return ncclSystemError;
  out->recvCq->cq_context = &context->asyncStats;

  struct ibv_qp_init_attr init = {};
  init.send_cq = out->sendCq;
  init.recv_cq = out->recvCq;
  init.qp_type = IBV_QPT_RC;
  init.cap.max_send_wr = numWqebb;
  init.cap.max_recv_wr = numWqebb;
  init.cap.max_send_sge = 1;
  init.cap.max_recv_sge = 1;
  out->qpContext.alloc_type = PCCL_EIC_ALLOC_GPU;
  out->qpContext.sq_addr = out->sq;
  out->qpContext.sq_len = out->sqLength;
  out->qpContext.rq_addr = out->rq;
  out->qpContext.rq_len = out->rqLength;
  init.qp_context = &out->qpContext;
  NCCLCHECK(wrap_ibv_create_qp(&out->qp, context->comm->net->ib.pd, &init));
  out->qp->qp_context = &context->asyncStats;

  NCCLCHECK(directMapMmio(out->qpContext.sq_tail_reg, &out->sqDoorbellGpu));
  NCCLCHECK(directMapMmio(out->sendCqContext.cq_tail_reg, &out->cqDoorbellGpu));
  struct ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = ncclParamIbPkey();
  attr.port_num = context->port;
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                         IBV_ACCESS_REMOTE_READ;
  NCCLCHECK(wrap_ibv_modify_qp(
    out->qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                    IBV_QP_ACCESS_FLAGS));
  return ncclSuccess;
}

static ncclResult_t eicDestroyQp(EicQp* qp) {
  // The provider owns the CPU mappings behind these registers. Drop the GPU
  // registrations before destroying the QP/CQ objects that publish them.
  if (qp->sqDoorbellGpu != nullptr) {
    NCCLCHECK(directUnmapMmio(qp->qpContext.sq_tail_reg));
    qp->sqDoorbellGpu = nullptr;
  }
  if (qp->cqDoorbellGpu != nullptr) {
    NCCLCHECK(directUnmapMmio(qp->sendCqContext.cq_tail_reg));
    qp->cqDoorbellGpu = nullptr;
  }
  if (qp->qp != nullptr) {
    NCCLCHECK(wrap_ibv_destroy_qp(qp->qp));
    qp->qp = nullptr;
  }
  if (qp->sendCq != nullptr) {
    NCCLCHECK(wrap_ibv_destroy_cq(qp->sendCq));
    qp->sendCq = nullptr;
  }
  if (qp->recvCq != nullptr) {
    NCCLCHECK(wrap_ibv_destroy_cq(qp->recvCq));
    qp->recvCq = nullptr;
  }
  if (qp->sqBase != nullptr) {
    HGGCCHECK(hggcFree(qp->sqBase));
    qp->sqBase = nullptr;
  }
  if (qp->rqBase != nullptr) {
    HGGCCHECK(hggcFree(qp->rqBase));
    qp->rqBase = nullptr;
  }
  if (qp->sendCqBase != nullptr) {
    HGGCCHECK(hggcFree(qp->sendCqBase));
    qp->sendCqBase = nullptr;
  }
  if (qp->recvCqBase != nullptr) {
    HGGCCHECK(hggcFree(qp->recvCqBase));
    qp->recvCqBase = nullptr;
  }
  *qp = EicQp{};
  return ncclSuccess;
}

static constexpr int eicAccess = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                                 IBV_ACCESS_REMOTE_READ;

static ncclResult_t agree(EicCollComm* comm, ncclResult_t status, size_t size = 0) {
  EicCollComm::PeerStatus local = {size, static_cast<uint32_t>(status), 0};
  auto* net = comm->net;
  NCCLCHECK(net->allGather(net, &local, comm->peers, sizeof(local)));
  for (int rank = 0; rank < net->nranks; rank++) {
    const auto& remote = comm->peers[rank];
    if (remote.status != ncclSuccess) {
      WARN("GIN/EIC: rank %d failed a collective setup operation (%u)", rank, remote.status);
      return remote.status < pcclNumResults ? static_cast<ncclResult_t>(remote.status) : ncclRemoteError;
    }
  }
  for (int rank = 0; rank < net->nranks; rank++) {
    if (comm->peers[rank].size != size) {
      WARN("GIN/EIC: mismatched collective metadata from rank %d", rank);
      return ncclInvalidUsage;
    }
  }
  return ncclSuccess;
}

static EicQpEndpoint eicEndpoint(const EicContext* context, const EicQp& qp) {
  EicQpEndpoint endpoint{};
  endpoint.qpn = qp.qp->qp_num;
  endpoint.lid = context->portAttr.lid;
  endpoint.mtu = context->portAttr.active_mtu;
  memcpy(endpoint.gid, context->gid.raw, sizeof(endpoint.gid));
  return endpoint;
}

static ncclResult_t eicConnectQp(EicContext* context, EicQp& qp, const EicQpEndpoint& peer) {
  struct ncclIbConnectionMetadata info{};
  union ibv_gid remoteGid{};
  memcpy(remoteGid.raw, peer.gid, sizeof(remoteGid.raw));
  info.lid = peer.lid;
  info.ib_port = context->port;
  info.spn = remoteGid.global.subnet_prefix;
  info.iid = remoteGid.global.interface_id;
  auto remoteMtu = static_cast<enum ibv_mtu>(peer.mtu);
  info.mtu = remoteMtu < context->portAttr.active_mtu ? remoteMtu : context->portAttr.active_mtu;
  NCCLCHECK(ncclIbRtrQp(qp.qp, peer.qpn, &info, context->comm->net->dev,
                       context->trafficClass, context->serviceLevel));
  // libfic2 selects its second DSCP slot for DSCP 34. The shared RTR helper
  // writes GRH traffic_class only on the zero-LID path.
  constexpr uint8_t secondHopDscp = 34;
  qp.dscpSelect = peer.lid == 0 && (context->trafficClass >> 2) == secondHopDscp;
  return ncclIbRtsQp(qp.qp);
}

static ncclResult_t eicCreateLocalContext(EicContext* context, int qpCount) {
  auto* net = context->comm->net;
  auto* ibCtx = net->ib.context;
  context->port = ncclIbDevs[net->dev].port;
  NCCLCHECK(wrap_ibv_query_port(ibCtx, context->port, &context->portAttr));
  NCCLCHECK(net->getGidIndex(ibCtx, context->port, &context->portAttr, &context->gidIndex));
  NCCLCHECK(wrap_ibv_query_gid(ibCtx, context->port, context->gidIndex, &context->gid));
  if (context->nSignals != 0) {
    size_t signalBytes = size_t(context->nContexts) * context->nSignals * sizeof(uint64_t);
    // Indexed signal MRs are small and addressed independently of the application window.
    if (signalBytes > pcclxGinEicMrSegmentBytes) return ncclInvalidArgument;
    NCCLCHECK(directAlignedAlloc(reinterpret_cast<void**>(&context->signals), signalBytes));
    HGGCCHECK(hggcMemset(context->signals, 0, signalBytes));
    NCCLCHECK(wrap_ibv_reg_mr(&context->signalMr, net->ib.pd, context->signals, signalBytes, eicAccess));
    NCCLCHECK(context->remoteSignals.allocate(net->nranks));
  }
  if (context->nCounters != 0) {
    size_t counterBytes = size_t(context->nContexts) * context->nCounters * sizeof(uint64_t);
    NCCLCHECK(directAlignedAlloc(reinterpret_cast<void**>(&context->counters), counterBytes));
    HGGCCHECK(hggcMemset(context->counters, 0, counterBytes));
  }

  context->mainQps = new (std::nothrow) EicQp[qpCount];
  if (context->mainQps == nullptr) return ncclSystemError;
  for (int i = 0; i < qpCount; i++) NCCLCHECK(eicCreateQp(context, &context->mainQps[i]));
  return ncclSuccess;
}

static ncclResult_t eicConnectContextQps(EicContext* context, int index,
                                         const EicQpEndpoint* remote) {
  auto* net = context->comm->net;
  auto* qps = context->mainQps + index * net->nranks;
  auto& responder = context->mainQps[context->nContexts * net->nranks + index];
  for (int peer = 0; peer < net->nranks; peer++) {
    const auto endpoint = peer == net->rank ? eicEndpoint(context, responder) : remote[peer];
    NCCLCHECK(eicConnectQp(context, qps[peer], endpoint));
  }
  return eicConnectQp(context, responder, eicEndpoint(context, qps[net->rank]));
}

static ncclResult_t eicExportContext(EicContext* context) {
  const auto* net = context->comm->net;
  const size_t issueQps = size_t(context->nContexts) * net->nranks;
  constexpr size_t stateSlots = 5;
  constexpr size_t lockSlots = 2;
  constexpr size_t sinkSlotBytes = sizeof(pcclxGinEicQpSink);
  const size_t sinkBytes = issueQps * sinkSlotBytes;
  if (sinkBytes > pcclxGinEicMrSegmentBytes) return ncclInvalidArgument;

  NCCLCHECK(directAlignedAlloc(&context->sinkBuffer, sinkBytes));
  NCCLCHECK(wrap_ibv_reg_mr(&context->sinkMr, net->ib.pd, context->sinkBuffer, sinkBytes, eicAccess));
  const size_t indexBytes = issueQps * stateSlots * sizeof(uint64_t);
  HGGCCHECK(hggcMalloc(reinterpret_cast<void**>(&context->indexPool), indexBytes));
  HGGCCHECK(hggcMemset(context->indexPool, 0, indexBytes));
  const size_t lockBytes = issueQps * lockSlots * sizeof(int);
  HGGCCHECK(hggcMalloc(reinterpret_cast<void**>(&context->lockPool), lockBytes));
  HGGCCHECK(hggcMemset(context->lockPool, 0, lockBytes));
  NCCLCHECK(context->gpuMainQps.allocate(issueQps));
  NCCLCHECK(context->gpuContexts.allocate(context->nContexts));

  const size_t sqSlots = context->mainQps[0].sqLength / PCCL_EIC_SEND_WQE_BB;
  int devices = 0, current = 0;
  HGGCCHECK(hggcGetDevice(&current));
  HGGCCHECK(hggcGetDeviceCount(&devices));
  if (devices <= 0 || devices > UINT16_MAX) return ncclInvalidArgument;
  const size_t targets = size_t(devices) + 1;  // Each visible PPU and host memory.
  HGGCCHECK(hggcMalloc(reinterpret_cast<void**>(&context->readTargets),
                       issueQps * targets * sizeof(pcclxGinEicReadTarget)));
  const size_t getBytes = issueQps * sqSlots * sizeof(pcclxGinEicGetSlot);
  HGGCCHECK(hggcMalloc(reinterpret_cast<void**>(&context->getSlots), getBytes));
  HGGCCHECK(hggcMemset(context->getSlots, 0, getBytes));
  const size_t readbackSize = issueQps * sizeof(uint64_t);
  NCCLCHECK(ncclIbMalloc(reinterpret_cast<void**>(&context->readbackBytes), readbackSize));
  NCCLCHECK(wrap_ibv_reg_mr(&context->readbackMr, net->ib.pd, context->readbackBytes,
                             readbackSize, IBV_ACCESS_LOCAL_WRITE));
  NCCLCHECK(context->readbacks.allocate(issueQps));
  // Initialize the sink pointers in a single copy, also zeroing all frontiers.
  std::unique_ptr<pcclxGinEicQpSink[]> sinks(new (std::nothrow) pcclxGinEicQpSink[issueQps]{});
  if (!sinks) return ncclSystemError;
  for (size_t i = 0; i < issueQps; i++) {
    const auto& host = context->mainQps[i];
    auto& device = context->gpuMainQps.host[i];
    auto* indices = context->indexPool + i * stateSlots;
    auto* locks = context->lockPool + i * lockSlots;
    device.qpn = host.qp->qp_num;
    device.cqn = host.sendCqContext.cq_id;
    device.nwqes = host.sqLength / PCCL_EIC_SEND_WQE_BB;
    device.ncqes = host.cqLength / PCCL_EIC_CQE_SIZE;
    device.sqWqe = host.sq;
    device.sqDoorbell = host.sqDoorbellGpu;
    device.cqCqe = host.sendCqBuffer;
    device.cqDoorbell = host.cqDoorbellGpu;
    device.resvHead = indices;
    device.readyHead = indices + 1;
    device.prodIdx = indices + 2;
    device.consIdx = indices + 3;
    device.cqTail = indices + 4;
    device.postLock = locks;
    device.pollLock = locks + 1;
    device.sinkAddr = reinterpret_cast<uintptr_t>(context->sinkBuffer) + i * sinkSlotBytes;
    device.sinkLkey = context->sinkMr->lkey;
    device.dscpSelect = host.dscpSelect;
    auto& rb = context->readbacks.host[i];
    rb.self = context->gpuMainQps.gpu + (i / net->nranks) * net->nranks + net->rank;
    rb.slots = context->getSlots + i * sqSlots;
    rb.pending = context->readTargets + i * targets;
    rb.capacity = targets;
    rb.home = current + 1;
    rb.hostByte = reinterpret_cast<uintptr_t>(context->readbackBytes + i);
    rb.hostLkey = context->readbackMr->lkey;
    sinks[i].readback = context->readbacks.gpu + i;
    sinks[i].version = PCCLX_GIN_EIC_VERSION;
  }
  NCCLCHECK(context->readbacks.copyToGpu());
  HGGCCHECK(hggcMemcpy(context->sinkBuffer, sinks.get(), sinkBytes, hggcMemcpyHostToDevice));
  for (int i = 0; i < context->nContexts; i++) {
    auto& gpu = context->gpuContexts.host[i];
    gpu.mainQps = context->gpuMainQps.gpu + size_t(i) * net->nranks;
    if (context->nCounters != 0) gpu.counters = context->counters + size_t(i) * context->nCounters;
    if (context->nSignals != 0) {
      gpu.signals = context->signals + size_t(i) * context->nSignals;
      gpu.remoteSignals = context->remoteSignals.gpu;
      gpu.signalOffset = size_t(i) * context->nSignals * sizeof(uint64_t);
    }
  }
  NCCLCHECK(context->gpuMainQps.copyToGpu());
  NCCLCHECK(context->gpuContexts.copyToGpu());
  context->deviceHandle = new (std::nothrow) ncclNetDeviceHandle_t{};
  if (context->deviceHandle == nullptr) return ncclSystemError;
  context->deviceHandle->netDeviceType = PCCLX_NET_DEVICE_GIN_EIC;
  context->deviceHandle->netDeviceVersion = PCCLX_GIN_EIC_VERSION;
  context->deviceHandle->handle = context->gpuContexts.gpu;
  return ncclSuccess;
}

ncclResult_t ncclGinEicCreateContext(void* coll, ncclGinConfig_t* config,
                                     void** ginCtx, ncclNetDeviceHandle_t** device) {
  *ginCtx = nullptr;
  *device = nullptr;
  auto* comm = static_cast<EicCollComm*>(coll);
  auto* net = comm->net;
  const uint32_t depth = eicQueueDepth(config->queueDepth);
  const bool valid = config->nContexts > 0 && config->nSignals >= 0 && config->nCounters >= 0 &&
                     net->nranks > 0 && net->nranks < INT_MAX &&
                     config->nContexts <= INT_MAX / (net->nranks + 1) &&
                     depth != 0;
  const uint64_t counts = (uint64_t(uint32_t(config->nContexts)) << 32) | uint32_t(config->nSignals);
  NCCLCHECK(agree(comm, valid ? ncclSuccess : ncclInvalidArgument, counts));
  ncclResult_t status = ncclSuccess;
  auto* ctx = new (std::nothrow) EicContext;
  auto* local = new (std::nothrow) EicQpEndpoint[net->nranks];
  auto* remote = new (std::nothrow) EicQpEndpoint[net->nranks];
  if (ctx == nullptr || local == nullptr || remote == nullptr) {
    status = ncclSystemError;
  } else {
    ctx->comm = comm;
    ctx->nContexts = config->nContexts;
    ctx->nSignals = config->nSignals;
    ctx->nCounters = config->nCounters;
    ctx->queueDepth = depth;
    const int fallback = config->trafficClass == NCCL_NET_TRAFFIC_CLASS_UNDEF ? 0 : config->trafficClass;
    const int64_t ibTc = ncclParamIbTc();
    const int64_t ibSl = ncclParamIbSl();
    ctx->trafficClass = static_cast<uint8_t>(ibTc == -1 ? fallback : ibTc);
    ctx->serviceLevel = static_cast<uint8_t>(ibSl == -1 ? fallback : ibSl);
    status = eicCreateLocalContext(ctx, ctx->nContexts * (net->nranks + 1));
  }
  NCCLCHECKGOTO(agree(comm, status), status, fail);
  if (ctx->nSignals != 0) {
    pcclxGinEicMrAddress signal = {reinterpret_cast<uintptr_t>(ctx->signals), ctx->signalMr->rkey, 0};
    NCCLCHECKGOTO(net->allGather(net, &signal, ctx->remoteSignals.host, sizeof(signal)), status, fail);
    status = ctx->remoteSignals.copyToGpu();
    NCCLCHECKGOTO(agree(comm, status), status, fail);
  }
  for (int context = 0; context < ctx->nContexts; context++) {
    const auto* qps = ctx->mainQps + context * net->nranks;
    for (int peer = 0; peer < net->nranks; peer++) local[peer] = eicEndpoint(ctx, qps[peer]);
    NCCLCHECKGOTO(net->allToAll(net, local, remote, sizeof(*local)), status, fail);
    status = eicConnectContextQps(ctx, context, remote);
    NCCLCHECKGOTO(agree(comm, status), status, fail);
  }
  status = eicExportContext(ctx);
  NCCLCHECKGOTO(agree(comm, status), status, fail);
  *ginCtx = ctx;
  *device = ctx->deviceHandle;
  delete[] remote;
  delete[] local;
  INFO(NCCL_INIT|NCCL_NET, "GIN/EIC: device context ready dev=%s rank=%d contexts=%d peers=%d depth=%u",
       ncclIbDevs[net->dev].devName, net->rank, ctx->nContexts, net->nranks, ctx->queueDepth);
  return ncclSuccess;
fail:
  delete[] remote;
  delete[] local;
  if (ctx != nullptr && ncclGinEicDestroyContext(ctx) != ncclSuccess) {
    WARN("GIN/EIC: partial context cleanup failed");
    *ginCtx = ctx;
  }
  return status;
}

ncclResult_t ncclGinEicDestroyContext(void* ginCtx) {
  auto* ctx = static_cast<EicContext*>(ginCtx);
  if (ctx == nullptr) return ncclSuccess;
  if (ctx->mainQps != nullptr) {
    const int count = ctx->nContexts * (ctx->comm->net->nranks + 1);
    for (int i = 0; i < count; i++) NCCLCHECK(eicDestroyQp(&ctx->mainQps[i]));
    delete[] ctx->mainQps;
    ctx->mainQps = nullptr;
  }
  if (ctx->sinkMr != nullptr) {
    NCCLCHECK(wrap_ibv_dereg_mr(ctx->sinkMr));
    ctx->sinkMr = nullptr;
  }
  if (ctx->readbackMr != nullptr) {
    NCCLCHECK(wrap_ibv_dereg_mr(ctx->readbackMr));
    ctx->readbackMr = nullptr;
  }
  NCCLCHECK(ncclFree(ctx->readbackBytes));
  NCCLCHECK(ctx->readbacks.releaseChecked());
  if (ctx->readTargets != nullptr) {
    HGGCCHECK(hggcFree(ctx->readTargets));
    ctx->readTargets = nullptr;
  }
  if (ctx->getSlots != nullptr) {
    HGGCCHECK(hggcFree(ctx->getSlots));
    ctx->getSlots = nullptr;
  }
  if (ctx->signalMr != nullptr) {
    NCCLCHECK(wrap_ibv_dereg_mr(ctx->signalMr));
    ctx->signalMr = nullptr;
  }
  if (ctx->sinkBuffer != nullptr) {
    HGGCCHECK(hggcFree(ctx->sinkBuffer));
    ctx->sinkBuffer = nullptr;
  }
  if (ctx->signals != nullptr) {
    HGGCCHECK(hggcFree(ctx->signals));
    ctx->signals = nullptr;
  }
  if (ctx->counters != nullptr) {
    HGGCCHECK(hggcFree(ctx->counters));
    ctx->counters = nullptr;
  }
  if (ctx->indexPool != nullptr) {
    HGGCCHECK(hggcFree(ctx->indexPool));
    ctx->indexPool = nullptr;
  }
  if (ctx->lockPool != nullptr) {
    HGGCCHECK(hggcFree(ctx->lockPool));
    ctx->lockPool = nullptr;
  }
  NCCLCHECK(ctx->remoteSignals.releaseChecked());
  NCCLCHECK(ctx->gpuMainQps.releaseChecked());
  NCCLCHECK(ctx->gpuContexts.releaseChecked());
  delete ctx->deviceHandle;
  delete ctx;
  return ncclSuccess;
}

static ncclResult_t eicRegisterLocalMr(EicCollComm* comm, EicMrHandle* handle,
                                       void* data, size_t size, int access, uint16_t target) {
  const size_t segments = (size - 1) / pcclxGinEicMrSegmentBytes + 1;
  if (segments > INT_MAX / sizeof(pcclxGinEicMrAddress) ||
      segments > SIZE_MAX / comm->net->nranks) return ncclInvalidArgument;
  handle->mrs = new (std::nothrow) struct ibv_mr*[segments]{};
  if (handle->mrs == nullptr) return ncclSystemError;
  handle->segments = segments;
  NCCLCHECK(handle->local.allocate(segments));
  NCCLCHECK(handle->remote.allocate(segments * comm->net->nranks));
  NCCLCHECK(handle->device.allocate(1));
  size_t offset = 0;
  for (size_t i = 0; i < segments; i++) {
    size_t bytes = size - offset;
    if (bytes > pcclxGinEicMrSegmentBytes) bytes = pcclxGinEicMrSegmentBytes;
    char* base = static_cast<char*>(data) + offset;
    NCCLCHECK(wrap_ibv_reg_mr(&handle->mrs[i], comm->net->ib.pd, base, bytes, access));
    handle->local.host[i] = {reinterpret_cast<uintptr_t>(base), handle->mrs[i]->lkey, handle->mrs[i]->rkey};
    offset += bytes;
  }
  handle->device.host[0] = {handle->local.gpu, handle->remote.gpu, size, segments, target};
  return ncclSuccess;
}

static ncclResult_t eicLocalTarget(void* data, int type, uint16_t* target) {
  if (type == NCCL_PTR_HOST) {
    *target = 0;
    return ncclSuccess;
  }
  hggcPointerAttributes attr{};
  HGGCCHECK(hggcPointerGetAttributes(&attr, data));
  if (attr.type != hggcMemoryTypeDevice || attr.device < 0 || attr.device >= UINT16_MAX)
    return ncclInvalidArgument;
  *target = static_cast<uint16_t>(attr.device + 1);
  return ncclSuccess;
}

ncclResult_t ncclGinEicRegMrSym(void* coll, void* data, size_t size, int type, uint64_t mrFlags,
                                void** mhandle, void** ginHandle) {
  *mhandle = nullptr;
  *ginHandle = nullptr;
  auto* comm = static_cast<EicCollComm*>(coll);
  auto* net = comm->net;
  auto* handle = new (std::nothrow) EicMrHandle;
  pcclxGinEicMrAddress* exported = nullptr;
  ncclResult_t status;
  if (data == nullptr || size == 0) {
    status = ncclInvalidArgument;
  } else if (handle == nullptr) {
    status = ncclSystemError;
  } else {
    // Use the stock SOE driver's VA registration. Each registration covers
    // only the pages it can represent in its own MTT.
    (void)mrFlags;
    uint16_t target;
    status = eicLocalTarget(data, type, &target);
    if (status == ncclSuccess)
      status = eicRegisterLocalMr(comm, handle, data, size, eicAccess, target);
    if (status == ncclSuccess)
      status = ncclCalloc(&exported, handle->segments);
  }
  NCCLCHECKGOTO(agree(comm, status, size), status, fail);
  for (size_t i = 0; i < handle->segments; i++)
    exported[i] = {handle->local.host[i].base, handle->mrs[i]->rkey, 0};
  NCCLCHECKGOTO(net->allGather(net, exported, handle->remote.host,
                              handle->segments * sizeof(*exported)), status, fail);
  status = handle->local.copyToGpu();
  if (status == ncclSuccess) status = handle->remote.copyToGpu();
  if (status == ncclSuccess) status = handle->device.copyToGpu();
  NCCLCHECKGOTO(agree(comm, status), status, fail);
  *mhandle = handle;
  *ginHandle = handle->device.gpu;
  (void)ncclFree(exported);
  INFO(NCCL_INIT|NCCL_NET, "GIN/EIC: registered VA window dev=%s bytes=%zu MRs=%zu",
       ncclIbDevs[net->dev].devName, size, handle->segments);
  return ncclSuccess;
fail:
  (void)ncclFree(exported);
  if (handle != nullptr && ncclGinEicDeregMrSym(coll, handle) != ncclSuccess) {
    handle->next = comm->failedMrs;
    comm->failedMrs = handle;
  }
  return status;
}

ncclResult_t ncclGinEicDeregMrSym(void*, void* mhandle) {
  auto* handle = static_cast<EicMrHandle*>(mhandle);
  if (handle == nullptr) return ncclSuccess;
  ncclResult_t result = ncclSuccess;
  for (size_t i = 0; i < handle->segments; i++) {
    if (handle->mrs[i] == nullptr) continue;
    ncclResult_t status = wrap_ibv_dereg_mr(handle->mrs[i]);
    if (status == ncclSuccess) handle->mrs[i] = nullptr;
    else if (result == ncclSuccess) result = status;
  }
  if (result != ncclSuccess) return result;
  NCCLCHECK(handle->device.releaseChecked());
  NCCLCHECK(handle->remote.releaseChecked());
  NCCLCHECK(handle->local.releaseChecked());
  delete[] handle->mrs;
  delete handle;
  return ncclSuccess;
}

ncclResult_t ncclGinEicCloseColl(void* coll) {
  auto* comm = static_cast<EicCollComm*>(coll);
  while (comm->failedMrs != nullptr) {
    auto* handle = comm->failedMrs;
    auto* next = handle->next;
    NCCLCHECK(ncclGinEicDeregMrSym(coll, handle));
    comm->failedMrs = next;
  }
  NCCLCHECK(ncclGinIbCloseColl(comm->net));
  delete[] comm->peers;
  delete comm;
  return ncclSuccess;
}

ncclResult_t ncclGinEicProgress(void*) { return ncclSuccess; }

static bool eicScanQpsForError(const EicContext* ctx) {
  const int nranks = ctx->comm->net->nranks;
  const int issueQps = ctx->nContexts * nranks;
  const int count = issueQps + ctx->nContexts;
  for (int i = 0; i < count; i++) {
    auto* qp = ctx->mainQps[i].qp;
    if (qp == nullptr) continue;
    // Modern verbs may fill the public rate_limit tail even for a state query.
    struct { struct ibv_qp_attr attr; uint32_t rateLimit; } state{};
    struct ibv_qp_init_attr init{};
    const ncclResult_t rc = wrap_ibv_query_qp(qp, &state.attr, IBV_QP_STATE, &init);
    if (rc != ncclSuccess || state.attr.qp_state == IBV_QPS_ERR) {
      const bool isResponder = i >= issueQps;
      const int contextId = isResponder ? (i - issueQps) : (i / nranks);
      const int peer = isResponder ? ctx->comm->net->rank : (i % nranks);
      WARN("GIN/EIC: %s QP error detected (context=%d peer=%d qpn=0x%x state=%d rc=%d)",
           isResponder ? "responder" : "issue", contextId, peer,
           qp->qp_num, static_cast<int>(state.attr.qp_state), static_cast<int>(rc));
      return true;
    }
  }
  return false;
}

ncclResult_t ncclGinEicQueryLastError(void* ginCtx, bool* hasError) {
  auto* ctx = static_cast<EicContext*>(ginCtx);
  *hasError = false;
  if (ctx == nullptr || ctx->mainQps == nullptr) return ncclSuccess;
  if (__atomic_load_n(&ctx->asyncStats.fatalErrorCount, __ATOMIC_RELAXED)) {
    *hasError = true;
    return ncclSuccess;
  }

  // Throttle the verbs scan and share its last completed result with all callers.
  std::lock_guard<std::mutex> lock(ctx->qpScanMutex);
  const int64_t interval = ncclParamGinErrorQuerySec();
  const uint64_t elapsedSeconds = (clockNano() - ctx->lastQpScanTime) / 1000000000ULL;
  if (interval >= 0 && (ctx->lastQpScanTime == 0 || elapsedSeconds >= static_cast<uint64_t>(interval))) {
    ctx->lastQpScanHadError = eicScanQpsForError(ctx);
    ctx->lastQpScanTime = clockNano();
  }
  // An async event may have arrived while this caller was waiting or scanning.
  *hasError = ctx->lastQpScanHadError || __atomic_load_n(&ctx->asyncStats.fatalErrorCount, __ATOMIC_RELAXED);
  return ncclSuccess;
}
