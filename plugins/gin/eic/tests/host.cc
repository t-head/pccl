// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

#include "alloc.h"
#include "comm.h"
#include "gin/gin_host.h"
#include "transport/net_ib/connect.h"

static bool validDevice = true;
static bool peerMemory;
static bool dmaBufEnabled, gpuDmaBuf;
static unsigned connectCalls, dmaQueries, acknowledgements, registered;
static std::atomic<unsigned> hardwareQueries{0};
static ibv_qp* failedQueryQp;
static constexpr uint64_t queryIntervalNs = 10ULL * 1000000000;
static uint64_t queryTimeNs = 2 * queryIntervalNs;
static int physicalFlags;
static uint32_t expectedSlots;
static int doorbell;
static ibv_async_event pendingEvent{};
static bool eventReady;
static std::vector<ibv_ah_attr> rtrAddresses;

extern "C" hggcError_t hggcGetDevice(int* id) {
  *id = 0;
  return validDevice ? hggcSuccess : hggcErrorInvalidDevice;
}
extern "C" HGresult hgDeviceGetAttribute(int* value, HGdevice_attribute attr, HGdevice device) {
  assert(device == 0 && attr == HG_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED);
  ++dmaQueries;
  *value = gpuDmaBuf;
  return HGGC_SUCCESS;
}
int64_t ncclParamDmaBufEnable() { return dmaBufEnabled; }
static hggcError_t mockMalloc(void** p, size_t bytes) {
  *p = malloc(bytes);
  assert(*p);
  return hggcSuccess;
}
static hggcError_t mockMemset(void* p, int value, size_t bytes) {
  memset(p, value, bytes);
  return hggcSuccess;
}
static hggcError_t mockMemcpy(void* dst, const void* src, size_t bytes, hggcMemcpyKind) {
  memcpy(dst, src, bytes);
  return hggcSuccess;
}
static hggcError_t mockFree(void* p) {
  free(p);
  return hggcSuccess;
}
static hggcError_t mockDevicePointer(void** gpu, void* host, unsigned) {
  *gpu = host;
  return hggcSuccess;
}
static hggcError_t mockDeviceCount(int* count) {
  *count = 2;
  return hggcSuccess;
}
static hggcError_t mockAttributes(hggcPointerAttributes* attr, const void* address) {
  attr->type = hggcMemoryTypeDevice;
  attr->device = address == &doorbell ? 1 : 0;
  return hggcSuccess;
}

// Compile the plugin entries with host-backed ring memory. libpccl supplies the
// actual event dispatcher, window policy, parameter loader and public query.
#undef hgPointerSetAttribute
#define hgPointerSetAttribute(value, attr, ptr) ((void)(value), HGGC_SUCCESS)
#define hggcMalloc mockMalloc
#define hggcMemset mockMemset
#define hggcMemcpy mockMemcpy
#define hggcFree mockFree
#define hggcHostRegister(...) hggcSuccess
#define hggcHostUnregister(...) hggcSuccess
#define hggcHostGetDevicePointer mockDevicePointer
#define hggcGetDeviceCount mockDeviceCount
#define hggcPointerGetAttributes mockAttributes
#define clockNano() queryTimeNs
#include "../gin_host_eic.cc"
#undef clockNano
#include "../gin_eic.cc"

ncclResult_t ncclIbPeerMemSupport() { return peerMemory ? ncclSuccess : ncclSystemError; }

ncclResult_t ncclGinIbConnect(void*, void**, int, int, void*, void**) {
  ++connectCalls;
  return ncclSystemError;  // Stop after confirming entry into the shared IB handshake.
}

ncclResult_t ncclIbGetPhysProperties(int, ncclNetProperties_t* props) {
  props->ptrSupport = physicalFlags;
  return ncclSuccess;
}

static ncclResult_t registerWindow(void*, void* data, size_t, int, uint64_t, void** host, void** gpu) {
  ++registered;
  *host = *gpu = data;
  return ncclSuccess;
}

static void testCapabilities() {
  uint16_t target = 0;
  assert(eicLocalTarget(&doorbell, NCCL_PTR_HGGC, &target) == ncclSuccess && target == 2);
  assert(eicLocalTarget(&target, NCCL_PTR_HGGC, &target) == ncclSuccess && target == 1);
  assert(eicLocalTarget(&doorbell, NCCL_PTR_HOST, &target) == ncclSuccess && target == 0);
  ncclSharedResources shared{};
  pcclComm comm{};
  comm.sharedRes = &shared;
  auto api = pcclGinPlugin_v13;
  assert(api.regMrSymDmaBuf == nullptr);
  api.regMrSym = registerWindow;
  shared.ginState.ncclGin = &api;
  shared.ginState.ginCommCount = 1;
  eicDeviceCount = 1;
  eicDevices[0] = 0;
  for (int flags : {NCCL_PTR_HOST, NCCL_PTR_HOST | NCCL_PTR_HGGC, NCCL_PTR_HOST | NCCL_PTR_HGGC | NCCL_PTR_DMABUF}) {
    physicalFlags = flags;
    auto& props = shared.ginState.ginProps[0];
    assert(api.getProperties(0, &props) == ncclSuccess);
    assert(props.ptrSupport == (flags & ~NCCL_PTR_DMABUF));
    for (bool multiple : {false, true}) {
      void* host[NCCL_GIN_MAX_CONNECTIONS]{};
      ncclGinWindow_t gpu[NCCL_GIN_MAX_CONNECTIONS]{};
      registered = 0;
      auto status = ncclGinRegister(&comm, &doorbell, sizeof(doorbell), host, gpu, 0, multiple, NCCL_PTR_HGGC);
      assert(status == (multiple ? ncclInvalidArgument : ncclSuccess));
      assert(registered == unsigned(!multiple));
    }
  }
  for (bool enabled : {false, true}) {
    dmaBufEnabled = enabled;
    for (bool pm : {false, true}) {
      peerMemory = pm;
      for (bool supported : {false, true}) {
        gpuDmaBuf = supported;
        // Exercise the real shared preflight as the positive control for the
        // DMA-BUF-only case. EIC must still require peer memory in that case.
        assert(ncclGinIbGdrGpuSupport(pm) == (pm || (enabled && supported) ? ncclSuccess : ncclInvalidUsage));
        dmaQueries = 0;
        connectCalls = 0;
        void* out = &doorbell;
        auto rc = eicConnect(nullptr, nullptr, 2, 0, nullptr, &out);
        assert(rc == (pm ? ncclSystemError : ncclInvalidUsage));
        assert(out == nullptr && connectCalls == unsigned(pm) && dmaQueries == 0);
      }
    }
  }
  validDevice = false;
  void* out = &doorbell;
  connectCalls = 0;
  assert(eicConnect(nullptr, nullptr, 2, 0, nullptr, &out) == ncclUnhandledHggcError);
  assert(out == nullptr && connectCalls == 0);
  validDevice = true;
}

static ibv_cq* createCq(ibv_context* verbs, int slots, pcclEicCqContext* desc, ibv_comp_channel*, int) {
  assert(uint32_t(slots) == expectedSlots && desc->alloc_type == PCCL_EIC_ALLOC_GPU);
  assert(desc->addr && desc->len == size_t(slots) * 2 * 64);
  desc->cq_tail_reg = &doorbell;
  auto* cq = new ibv_cq{};
  cq->context = verbs;
  cq->cq_context = desc;
  return cq;
}

ncclResult_t wrap_ibv_create_qp(ibv_qp** out, ibv_pd* pd, ibv_qp_init_attr* init) {
  auto* desc = static_cast<pcclEicQpContext*>(init->qp_context);
  assert(desc->alloc_type == PCCL_EIC_ALLOC_GPU && init->cap.max_send_wr == expectedSlots);
  assert(desc->sq_addr && desc->sq_len == size_t(expectedSlots) * 128);
  assert(desc->rq_addr && init->qp_type == IBV_QPT_RC);
  desc->sq_tail_reg = desc->rq_tail_reg = &doorbell;
  auto* qp = new ibv_qp{};
  qp->pd = pd;
  qp->qp_context = desc;
  qp->send_cq = init->send_cq;
  qp->recv_cq = init->recv_cq;
  *out = qp;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_modify_qp(ibv_qp* qp, ibv_qp_attr* attr, int mask) {
  assert(mask & IBV_QP_STATE);
  if (attr->qp_state == IBV_QPS_RTR) {
    assert(mask & IBV_QP_AV);
    rtrAddresses.push_back(attr->ah_attr);
  } else {
    assert(attr->qp_state == IBV_QPS_INIT || attr->qp_state == IBV_QPS_RTS);
  }
  qp->state = attr->qp_state;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_query_port(ibv_context*, uint8_t, ibv_port_attr* port) {
  *port = {};
  port->link_layer = ncclIbDevs[0].link;
  if (port->link_layer == IBV_LINK_LAYER_INFINIBAND) port->lid = 1;
  port->active_mtu = IBV_MTU_4096;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_query_gid(ibv_context*, uint8_t, int, ibv_gid* gid) {
  *gid = {};
  return ncclSuccess;
}
static ibv_mr* localWriteMr;
static ibv_mr* failDeregOnce;

ncclResult_t wrap_ibv_reg_mr(ibv_mr** mr, ibv_pd* pd, void* addr, size_t bytes, int access) {
  *mr = new ibv_mr{};
  (*mr)->pd = pd;
  (*mr)->addr = addr;
  (*mr)->length = bytes;
  (*mr)->lkey = 17;
  if (access == IBV_ACCESS_LOCAL_WRITE) localWriteMr = *mr;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_dereg_mr(ibv_mr* mr) {
  if (mr == failDeregOnce) {
    failDeregOnce = nullptr;
    return ncclSystemError;
  }
  if (mr == localWriteMr) localWriteMr = nullptr;
  delete mr;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_query_qp(ibv_qp* qp, ibv_qp_attr* attr, int mask, ibv_qp_init_attr*) {
  assert(mask == IBV_QP_STATE);
  ++hardwareQueries;
  if (qp == failedQueryQp) return ncclSystemError;
  attr->qp_state = qp->state;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_destroy_qp(ibv_qp* qp) { delete qp; return ncclSuccess; }
ncclResult_t wrap_ibv_destroy_cq(ibv_cq* cq) { delete cq; return ncclSuccess; }
ncclResult_t wrap_ibv_get_async_event(ibv_context*, ibv_async_event* out) {
  if (!eventReady) return ncclSystemError;
  *out = pendingEvent;
  eventReady = false;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_event_type_str(char** text, ibv_event_type) {
  static char name[] = "injected";
  *text = name;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_ack_async_event(ibv_async_event* event) {
  assert(event->event_type == pendingEvent.event_type);
  ++acknowledgements;
  return ncclSuccess;
}

struct Fixture {
  pcclEicFunctionTable provider{createCq};
  ncclGinIbCollComm net{};
  EicCollComm coll{};
  EicQp qps[2]{};
  EicContext backend{};
  pcclGinStateDevComm device{};
  ncclSharedResources shared{};
  pcclComm comm{};

  explicit Fixture(uint32_t depth) {
    net.nranks = 1;
    coll.net = &net;
    backend.comm = &coll;
    backend.functions = &provider;
    backend.nContexts = 1;
    backend.mainQps = qps;
    backend.queueDepth = depth;
    for (auto& q : qps) {
      assert(eicCreateQp(&backend, &q) == ncclSuccess);
      assert(q.qp->qp_context == &backend.asyncStats);
      assert(q.sendCq->cq_context == &backend.asyncStats && q.recvCq->cq_context == &backend.asyncStats);
      q.qp->state = IBV_QPS_RTS;
    }
    device.ginCtx[0] = &backend;
    shared.ginState.connected = true;
    shared.ginState.ginCommCount = 1;
    shared.ginState.ncclGin = &pcclGinPlugin_v13;
    shared.ginState.devComms = &device;
    comm.sharedRes = &shared;
  }
  ~Fixture() {
    for (auto& q : qps) assert(eicDestroyQp(&q) == ncclSuccess);
  }
  ncclResult_t query() {
    ncclResult_t status = ncclInternalError;
    assert(pcclCommGetAsyncError(&comm, &status) == ncclSuccess);
    return status;
  }
};

static void testDepth(int requested, const char* pccl, const char* nccl, uint32_t effective, uint32_t slots) {
  // Each process gets the same initially empty production parameter cache.
  pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    unsetenv("PCCL_GIN_EIC_QP_DEPTH");
    unsetenv("NCCL_GIN_EIC_QP_DEPTH");
    if (pccl) setenv("PCCL_GIN_EIC_QP_DEPTH", pccl, 1);
    if (nccl) setenv("NCCL_GIN_EIC_QP_DEPTH", nccl, 1);
    uint32_t depth = eicQueueDepth(requested);
    assert(depth == effective);
    if (depth) {
      expectedSlots = slots;
      Fixture test(depth);
    }
    _exit(0);
  }
  int status;
  assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

enum class Target { Qp, SendCq, RecvCq, OtherQp };

struct TrafficCase {
  int ginClass, tc, sl;
  uint32_t slot;
};

static void testTrafficClass(uint8_t link, const char* tc, const char* sl, std::initializer_list<TrafficCase> cases) {
  // Isolate the real IB parameter cache while keeping multiple GIN contexts
  // alive in each process to catch accidental sharing between communicators.
  pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    unsetenv("PCCL_IB_TC");
    unsetenv("PCCL_IB_SL");
    unsetenv("NCCL_IB_TC");
    unsetenv("NCCL_IB_SL");
    if (tc) assert(setenv("PCCL_IB_TC", tc, 1) == 0);
    if (sl) assert(setenv("PCCL_IB_SL", sl, 1) == 0);
    expectedSlots = 128;
    eicFunctions.createCq = createCq;
    ncclGinIbCollComm net{};
    ncclIbDevs[net.dev].link = link;
    net.nranks = 2;
    net.getGidIndex = [](ibv_context*, uint8_t, ibv_port_attr*, int* index) {
      *index = 0;
      return ncclSuccess;
    };
    net.allGather = [](ncclGinIbCollComm*, void* src, void* dst, size_t len) {
      memcpy(dst, src, len);
      memcpy(static_cast<char*>(dst) + len, src, len);
      return ncclSuccess;
    };
    net.allToAll = [](ncclGinIbCollComm*, void* src, void* dst, size_t len) {
      assert(len == sizeof(EicQpEndpoint));
      memcpy(dst, src, 2 * len);
      static_cast<EicQpEndpoint*>(dst)[1].lid = 1;  // A peer without GRH TC.
      return ncclSuccess;
    };
    EicCollComm::PeerStatus peers[2]{};
    EicCollComm coll{&net, peers, nullptr};
    std::vector<EicContext*> contexts;
    const long pageSize = sysconf(_SC_PAGESIZE);
    assert(pageSize > 0);
    for (const auto& c : cases) {
      ncclGinConfig_t config{};
      config.nContexts = 1;
      config.queueDepth = 128;
      config.trafficClass = c.ginClass;
      void* ctx = nullptr;
      ncclNetDeviceHandle_t* handle = nullptr;
      rtrAddresses.clear();
      assert(ncclGinEicCreateContext(&coll, &config, &ctx, &handle) == ncclSuccess);
      assert(handle && handle->handle && rtrAddresses.size() == 3);
      auto* backend = static_cast<EicContext*>(ctx);
      assert(handle->netDeviceVersion == PCCLX_GIN_EIC_VERSION && backend->readbackMr == localWriteMr);
      assert(localWriteMr->addr == backend->readbackBytes && localWriteMr->length == 2 * sizeof(uint64_t));
      assert(reinterpret_cast<uintptr_t>(localWriteMr->addr) % static_cast<size_t>(pageSize) == 0);
      for (int peer = 0; peer < net.nranks; ++peer) {
        const auto& qp = backend->gpuMainQps.gpu[peer];
        const auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(qp.sinkAddr);
        const auto* rb = sink->readback;
        assert(sink->version == PCCLX_GIN_EIC_VERSION && !sink->trackedEnd);
        assert(rb->capacity == 3 && !rb->count && rb->pending == backend->readTargets + peer * 3);
        assert(rb->home == 1 && !rb->otherGetEnd);
        assert(sink->postedGetEnd == 0 && sink->visibleGetEnd == 0);
        assert(rb == backend->readbacks.gpu + peer && rb->self == backend->gpuMainQps.gpu + net.rank);
        assert(rb->hostByte == reinterpret_cast<uintptr_t>(backend->readbackBytes + peer));
        assert(rb->hostLkey == localWriteMr->lkey && rb->slots == backend->getSlots + peer * qp.nwqes);
      }
      for (size_t i = 0; i < rtrAddresses.size(); ++i) {
        const auto& av = rtrAddresses[i];  // Self, remote peer, self responder.
        const bool hasGrh = link == IBV_LINK_LAYER_ETHERNET && i != 1;
        assert(av.is_global == hasGrh && av.sl == c.sl);
        assert(av.grh.traffic_class == (hasGrh ? c.tc : 0));
      }
      contexts.push_back(static_cast<EicContext*>(ctx));
    }
    size_t i = 0;
    for (const auto& c : cases) {
      auto* ctx = contexts[i++];
      assert(ctx->trafficClass == c.tc);
      auto* exported = static_cast<pcclxGinEicGPUContext*>(ctx->deviceHandle->handle);
      assert(exported->mainQps[0].dscpSelect == c.slot && exported->mainQps[1].dscpSelect == 0);
      if (i == 1) {
        failDeregOnce = ctx->readbackMr;
        assert(ncclGinEicDestroyContext(ctx) == ncclSystemError);
        assert(ctx->mainQps == nullptr && ctx->readbackMr->addr == ctx->readbackBytes);
      }
      assert(ncclGinEicDestroyContext(ctx) == ncclSuccess);
    }
    _exit(0);
  }
  int status;
  assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void testCrossSubnetIbGrhTrafficClass() {
  rtrAddresses.clear();
  ncclIbDevs[0].port = 1;
  ncclIbDevs[0].gidIndex = 0;
  ibv_qp qp{};
  ncclIbConnectionMetadata info{};
  info.lid = 1;
  info.ib_port = 1;
  info.mtu = IBV_MTU_4096;
  info.spn = htobe64(0xfe80000000000001ULL);  // Differs from mocked local GID subnet 0.
  info.iid = htobe64(0x0000000000000002ULL);
  assert(ncclIbRtrQp(&qp, 0x42, &info, 0, 136, 5) == ncclSuccess);
  assert(rtrAddresses.size() == 1);
  assert(rtrAddresses[0].is_global == 1);
  assert(rtrAddresses[0].grh.traffic_class == 136);
  assert(rtrAddresses[0].sl == 5);
  assert(pcclIbResolveFifoTrafficClass(-1, 136) == 136);
  assert(pcclIbResolveFifoTrafficClass(96, 136) == 96);
  assert(pcclIbResolveFifoTrafficClass(-2, 136) == 136);
  assert(pcclIbResolveFifoTrafficClass(256, 136) == 136);

  uint8_t globalTc = 0x55;
  assert(pcclIbParseGlobalTrafficClass("Global tclass=228\n", &globalTc) && globalTc == 228);
  assert(pcclIbParseGlobalTrafficClass("Global tclass=0", &globalTc) && globalTc == 0);
  assert(pcclIbParseGlobalTrafficClass("Global tclass=255  \t\n", &globalTc) && globalTc == 255);
  globalTc = 0x55;
  assert(!pcclIbParseGlobalTrafficClass("Global tclass=-1\n", &globalTc) && globalTc == 0x55);
  assert(!pcclIbParseGlobalTrafficClass("Global tclass=256\n", &globalTc) && globalTc == 0x55);
  assert(!pcclIbParseGlobalTrafficClass("Global tclass=228abc\n", &globalTc) && globalTc == 0x55);
  assert(!pcclIbParseGlobalTrafficClass("Per-QP tclass=228\n", &globalTc) && globalTc == 0x55);
  assert(!pcclIbParseGlobalTrafficClass(nullptr, &globalTc) && globalTc == 0x55);
  assert(!pcclIbQueryGlobalTrafficClass(nullptr, 1, &globalTc));
  assert(!pcclIbQueryGlobalTrafficClass("mlx5_nonexistent_test_dev", 1, &globalTc));
}

static void testEvent(ibv_event_type type, Target target, int index, bool fatal) {
  expectedSlots = 128;
  Fixture test(128), other(128);
  assert(test.query() == ncclSuccess && other.query() == ncclSuccess);
  const unsigned scans = hardwareQueries, acks = acknowledgements;
  auto& q = test.qps[index];
  ibv_qp ordinary{};
  ncclIbStats ordinaryStats{};
  ordinary.qp_context = &ordinaryStats;
  pendingEvent.event_type = type;
  switch (target) {
    case Target::Qp: pendingEvent.element.qp = q.qp; break;
    case Target::SendCq: pendingEvent.element.cq = q.sendCq; break;
    case Target::RecvCq: pendingEvent.element.cq = q.recvCq; break;
    case Target::OtherQp: pendingEvent.element.qp = &ordinary; break;
  }
  eventReady = true;
  ncclIbDev dev{};
  ncclIbAsyncThreadMain(&dev);
  assert(!eventReady && acknowledgements == acks + 1);
  assert(ordinaryStats.fatalErrorCount == int(target == Target::OtherQp));
  assert(test.backend.asyncStats.fatalErrorCount == int(fatal));
  assert(q.qpContext.alloc_type == 4 && q.sendCqContext.alloc_type == 4 && q.recvCqContext.alloc_type == 4);
  auto expected = fatal ? ncclRemoteError : ncclSuccess;
  assert(test.query() == expected && hardwareQueries == scans);
  queryTimeNs += queryIntervalNs;
  assert(test.query() == expected && test.query() == expected);
  assert(hardwareQueries == scans + (fatal ? 0 : 2));
  assert(other.query() == ncclSuccess);
}

static void testHardwareScanCache() {
  expectedSlots = 128;
  for (bool failVerbsQuery : {false, true}) {
    Fixture test(128), other(128);
    auto* qp = test.qps[0].qp;
    if (failVerbsQuery) failedQueryQp = qp;
    else qp->state = IBV_QPS_ERR;

    unsigned scans = hardwareQueries.load();
    assert(test.query() == ncclRemoteError);
    assert(test.query() == ncclRemoteError && hardwareQueries == scans + 1);
    queryTimeNs += queryIntervalNs;
    assert(test.query() == ncclRemoteError && hardwareQueries == scans + 2);
    assert(test.backend.asyncStats.fatalErrorCount == 0 && other.query() == ncclSuccess);

    failedQueryQp = nullptr;
    qp->state = IBV_QPS_RTS;
    scans = hardwareQueries.load();
    queryTimeNs += queryIntervalNs - 1;
    assert(test.query() == ncclRemoteError && hardwareQueries == scans);
    ++queryTimeNs;
    assert(test.query() == ncclSuccess && test.query() == ncclSuccess);
    assert(hardwareQueries == scans + 2);  // Both QPs were checked in the healthy scan.
  }
}

static void testConcurrentHardwareScan() {
  expectedSlots = 128;
  Fixture test(128);
  test.qps[0].qp->state = IBV_QPS_ERR;
  const unsigned scans = hardwareQueries.load();
  constexpr unsigned callerCount = 8;
  std::atomic<unsigned> ready{0};
  std::thread callers[callerCount];
  for (auto& caller : callers) {
    caller = std::thread([&] {
      ++ready;
      while (ready.load() != callerCount) std::this_thread::yield();
      for (int i = 0; i < 100; ++i) assert(test.query() == ncclRemoteError);
    });
  }
  for (auto& caller : callers) caller.join();
  assert(hardwareQueries == scans + 1);
}

int main() {
  assert(setenv("PCCL_GIN_ERROR_QUERY_SEC", "10", 1) == 0);
  testDepth(0, nullptr, nullptr, 1024, 1024);
  testDepth(0, "129", "512", 129, 256);
  testDepth(0, nullptr, "513", 513, 1024);
  testDepth(257, "129", "512", 257, 512);
  testDepth(1, nullptr, nullptr, 1, 128);
  testDepth(128, nullptr, nullptr, 128, 128);
  testDepth(32768, nullptr, nullptr, 32768, 32768);
  testDepth(32769, nullptr, nullptr, 0, 0);
  testDepth(-1, "128", nullptr, 0, 0);
  testDepth(0, "0", nullptr, 0, 0);
  testDepth(0, "-1", nullptr, 0, 0);
  testDepth(0, "32769", nullptr, 0, 0);
  testCapabilities();
  testTrafficClass(IBV_LINK_LAYER_ETHERNET, nullptr, nullptr, {{NCCL_NET_TRAFFIC_CLASS_UNDEF, 0, 0, 0},
                                                             {136, 136, 0, 1}});
  testTrafficClass(IBV_LINK_LAYER_ETHERNET, "0", "0", {{136, 0, 0, 0}});
  testTrafficClass(IBV_LINK_LAYER_ETHERNET, "-1", "-1", {{5, 5, 0, 0}, {136, 136, 0, 1}});
  testTrafficClass(IBV_LINK_LAYER_ETHERNET, "7", "-1", {{5, 7, 0, 0}});
  testTrafficClass(IBV_LINK_LAYER_ETHERNET, "-1", "3", {{34, 34, 3, 0}, {135, 135, 3, 0}, {136, 136, 3, 1},
                                                      {139, 139, 3, 1}, {140, 140, 3, 0}});
  testTrafficClass(IBV_LINK_LAYER_ETHERNET, "136", "0", {{5, 136, 0, 1}});
  testTrafficClass(IBV_LINK_LAYER_ETHERNET, "136", "3", {{5, 136, 3, 1}});
  testTrafficClass(IBV_LINK_LAYER_ETHERNET, "-2", "-2", {{136, 0, 0, 0}});
  testTrafficClass(IBV_LINK_LAYER_ETHERNET, "256", "16", {{136, 0, 0, 0}});
  testTrafficClass(IBV_LINK_LAYER_ETHERNET, nullptr, nullptr, {{-2, 0, 0, 0}, {256, 0, 0, 0}});
  testTrafficClass(IBV_LINK_LAYER_INFINIBAND, nullptr, nullptr, {{5, 5, 5, 0}, {136, 136, 0, 0}});
  testTrafficClass(IBV_LINK_LAYER_INFINIBAND, "136", "-1", {{5, 136, 5, 0}, {136, 136, 0, 0}});
  testTrafficClass(IBV_LINK_LAYER_INFINIBAND, "7", "0", {{5, 7, 0, 0}});
  testTrafficClass(IBV_LINK_LAYER_INFINIBAND, "-1", "16", {{5, 5, 0, 0}});
  testCrossSubnetIbGrhTrafficClass();
  testHardwareScanCache();
  testConcurrentHardwareScan();
  testEvent(IBV_EVENT_QP_FATAL, Target::Qp, 0, true);
  testEvent(IBV_EVENT_QP_REQ_ERR, Target::Qp, 1, true);
  testEvent(IBV_EVENT_QP_ACCESS_ERR, Target::Qp, 0, true);
  testEvent(IBV_EVENT_CQ_ERR, Target::SendCq, 1, true);
  testEvent(IBV_EVENT_CQ_ERR, Target::RecvCq, 0, true);
  testEvent(IBV_EVENT_COMM_EST, Target::Qp, 1, false);
  testEvent(IBV_EVENT_QP_FATAL, Target::OtherQp, 0, false);
  puts("EIC host regression passed: QP depth and traffic class, registration, preflight, "
       "scan caching, event propagation and isolation");
}
