#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production EIC transfer splitter with recorded WQEs."""

import pathlib
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[3]
header = root / 'src/include/pccl_device/gin/eic/gin_eic.h'
source = header.read_text()

def scoped_function(declaration):
    return source.rindex('template <bool ctaShared', 0, source.index(declaration))

state_fence = source[scoped_function('PCCL_DEVICE_INLINE void qpStateFence'):
                     source.index('// NIC-visibility fence')]
release_lock = source[scoped_function('PCCL_DEVICE_INLINE void lockRelease'):
                      source.index('// A warp must not receive interleaved tickets')]
batch_type = source[source.index('struct EicBatch {'):source.index('PCCL_DEVICE_INLINE uint64_t eicReserveWqeSlots')]
reserve_slots = source[source.index('PCCL_DEVICE_INLINE uint64_t eicReserveWqeSlots'):
                       source.index('PCCL_DEVICE_INLINE void* eicGetWqePtr')]
submit_batch = source[scoped_function('PCCL_DEVICE_INLINE void eicSubmitBatch'):source.index('struct Segment {')]
routing = source[source.index('struct Segment {'):source.index('PCCL_DEVICE_INLINE pcclxGinEicGPUContext* getContext')]
transfer = source[scoped_function('PCCL_DEVICE_INLINE uint64_t postTransfer'):
                  source.index('PCCL_DEVICE_INLINE uint64_t postTransfer(pcclGinCtx')]
context_access = source[source.index('PCCL_DEVICE_INLINE pcclxGinEicGPUContext* getContext'):
                        scoped_function('PCCL_DEVICE_INLINE uint64_t postTransfer')]
put_value = source[scoped_function('PCCL_DEVICE_INLINE void postPutValue'):
                   source.index('\n}\n', source.index('PCCL_DEVICE_INLINE void postPutValue')) + 3]
trait_start = source.rindex('template <>', 0, source.index('struct pcclGinApi_PutValue<'))
put_value_trait = source[trait_start:source.index('\n};', trait_start) + 3]
request_helpers = source[source.index('struct Request {'):scoped_function('PCCL_DEVICE_INLINE void postPutValue')]
flush_start = source.rindex('template <>', 0, source.index('struct pcclGinApi_FlushAsync<'))
wait_start = source.rindex('template <>', 0, source.index('struct pcclGinApi_Wait<'))
request_traits = source[flush_start:source.index('\n};', wait_start) + 3]
group_max = source[source.index('PCCL_DEVICE_INLINE uint64_t eicGroupMax'):
                   source.index('PCCL_DEVICE_INLINE uint32_t eicSqGroup')]
sq_doorbell = source[source.index('PCCL_DEVICE_INLINE uint64_t eicReadSqFrontier'):
                     source.index('PCCL_DEVICE_INLINE uint8_t eicCqeStatus')]
poll_cq = source[source.index('PCCL_DEVICE_INLINE void eicCommitCqTail'):
                 source.index('PCCL_DEVICE_INLINE void eicQuiet')]
cq_decoder = source[source.index('PCCL_DEVICE_INLINE uint8_t eicCqeStatus'):
                    source.index('PCCL_DEVICE_INLINE void eicRememberTarget')]
readback_state = source[source.index('PCCL_DEVICE_INLINE pcclxGinEicReadback* eicReadbackState'):
                        source.index('// Only pollLock touches')]
assert 'eicPollCqAt(qp, ticket, ctx.abortFlag) == 0' in source
prelude = r'''
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdio>
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"

#include "pccl_device/gin/eic/gin_eic_hw.h"

#define PCCL_DEVICE_INLINE inline
#define __trap() throw 1

namespace pccl { namespace utility {
template <typename T> T loadConst(const T* value) { return *value; }
}}

struct Wqe {
  uint64_t local, remote;
  uint32_t lkey, rkey, bytes;
  bool write, signal;
  uint64_t value;
};
static std::vector<Wqe> entries;
static std::vector<uint64_t> submitted;
static std::vector<uint64_t> published;
static uint64_t capacity;
static bool lastSubmitCtaShared;
void atomicMax(unsigned long long* ptr, unsigned long long value) { if (*ptr < value) *ptr = value; }

''' + batch_type + r'''
uint64_t eicReserveWqeSlots(pcclxGinEicQp* qp, uint32_t count, bool ring = false, EicBatch* batch = nullptr) {
  if (batch) *batch = {*qp->resvHead, 1, count, ring ? count : 0u};
  auto base = *qp->resvHead;
  *qp->resvHead += count;
  return base;
}
template <bool ctaShared = false>
bool eicEnsureSlots(pcclxGinEicQp*, uint64_t end) { return end <= capacity; }
void eicWriteRdmaWqe(pcclxGinEicQp*, uint64_t local, uint32_t lkey,
                    uint64_t remote, uint32_t rkey, uint32_t size, uint64_t index, bool write) {
  assert(index == entries.size());
  entries.push_back({local, remote, lkey, rkey, size, write, false, 0});
}
void eicWriteInlineWqe(pcclxGinEicQp*, const void* data, uint32_t size,
                       uint64_t remote, uint32_t rkey, uint64_t index) {
  assert(index == entries.size());
  uint64_t payload = 0;
  assert(size <= sizeof(payload));
  std::memcpy(&payload, data, size);
  entries.push_back({0, remote, 0, rkey, size, true, false, payload});
}
void eicWriteAtomicAddWqe(pcclxGinEicQp*, uint64_t value, uint64_t remote, uint32_t rkey, uint64_t index) {
  assert(index == entries.size());
  entries.push_back({0, remote, 0, rkey, 8, false, true, value});
}
template <bool ctaShared>
void eicSubmit(pcclxGinEicQp*, uint64_t base, uint64_t last, bool ring) {
  assert(base <= last && last + 1 == entries.size());
  lastSubmitCtaShared = ctaShared;
  published.push_back(last);
  if (ring) submitted.push_back(last);
}
template <bool cta>
void eicSubmitBatch(pcclxGinEicQp* qp, const EicBatch& batch) {
  assert(batch.group == 1 && (!batch.notify || batch.notify == batch.total));
  eicSubmit<cta>(qp, batch.first, batch.first + batch.total - 1, batch.notify != 0);
}
'''
put_value_types = r'''
struct pcclGinCtx { void* handle; int contextId; int resourceSharingMode; };
using pcclGinWindow_t = void*;
struct pcclGinSignalDescriptor {
  int type;
  struct { int signalId; } indexedSignal;
  struct { void* signalWindow; size_t signalOffset; } vaSignal;
};
enum pcclGinSignalOp_t { pcclGinSignalInc, pcclGinSignalAdd, pcclxGinSignalSet };
enum { PCCL_GIN_SIGNAL_TYPE_NONE, PCCL_GIN_SIGNAL_TYPE_INDEXED, PCCL_GIN_SIGNAL_TYPE_VA };
enum { PCCL_GIN_RESOURCE_SHARING_GPU, PCCL_GIN_RESOURCE_SHARING_CTA };
enum { PCCLX_NET_DEVICE_GIN_EIC, pcclGinOptFlagsAggregateRequests = 2 };
struct pcclGinDescriptorSmem {};
namespace hggc { enum thread_scope { thread_scope_system, thread_scope_device }; }
void __threadfence_system() {}
template <int> struct pcclGinApi_PutValue;
struct Coop {
  int rank;
  int* syncs;
  int thread_rank() const { return rank; }
  void sync() const { ++*syncs; }
};
'''
put_value_caller = r'''
using namespace pcclx::gin::eic;

template <typename T>
void runPutValue(pcclxGinEicQp* qp, pcclxGinEicMemHandle* window, size_t offset, int peer, T data,
                 bool signal, bool cta = true, uint32_t flags = 0, pcclGinSignalOp_t op = pcclGinSignalAdd,
                 int rank = 0) {
  pcclxGinEicQp qps[] = {*qp, *qp};
  const pcclxGinEicMrAddress signals[] = {{22222, 30, 0}, {12345, 44, 0}};
  pcclxGinEicGPUContext ctx{};
  ctx.mainQps = qps;
  ctx.remoteSignals = signals;
  pcclGinSignalDescriptor desc{};
  desc.type = signal ? PCCL_GIN_SIGNAL_TYPE_INDEXED : PCCL_GIN_SIGNAL_TYPE_NONE;
  int syncs = 0;
  pcclGinCtx callCtx{&ctx, 0, cta ? PCCL_GIN_RESOURCE_SHARING_CTA : PCCL_GIN_RESOURCE_SHARING_GPU};
  pcclGinApi_PutValue<PCCLX_NET_DEVICE_GIN_EIC>::call(callCtx, Coop{rank, &syncs}, peer, window, offset,
      data, desc, op, 5, false, nullptr, hggc::thread_scope_device, hggc::thread_scope_device, flags);
  assert(syncs == 2);
}
'''
wait_mocks = r'''
template <int> struct pcclGinApi_FlushAsync;
template <int> struct pcclGinApi_Wait;
namespace hggc { enum memory_order { relaxed }; }
struct alignas(uint64_t) pcclGinRequest_t { char opaque[16]; };
uint64_t atomicRead(uint64_t* ptr) { return *ptr; }
void eicRingPendingDb(pcclxGinEicQp*) {}
unsigned activeMask, expectedGroup;
uintptr_t expectedKey;
uint64_t expectedEnd;
bool polled, joined, finished;
uint64_t eicReadSqFrontier(unsigned long long& value) { return value; }
uint32_t __activemask() { return activeMask; }
uint32_t __match_any_sync(uint32_t mask, unsigned long long key) {
  assert(!polled && mask == activeMask && key == expectedKey);
  return expectedGroup;
}
int eicPollCqAt(pcclxGinEicQp*, uint64_t ticket, uint32_t* abortFlag) {
  assert(ticket + 1 == expectedEnd);
  polled = true;
  return *abortFlag ? -1 : 0;
}
void __syncwarp(uint32_t group) {
  assert(polled && !finished && !joined && group == expectedGroup);
  joined = true;
}
template <bool wait> void eicFinishGets(pcclxGinEicQp*, uint64_t end, uint32_t*) {
  assert(wait && polled && end == expectedEnd);
  finished = true;
}
'''
tests = r'''
void testFlushRequest() {
  pcclxGinEicGPUContext context{};
  pcclxGinEicQp qps[2]{};
  pcclxGinEicQpSink sink{};
  context.mainQps = qps;
  pcclGinCtx ctx{&context, 0, PCCL_GIN_RESOURCE_SHARING_CTA};
  uint32_t abort = 0;
  activeMask = expectedGroup = 1;
  auto run = [&](unsigned peer, uint64_t ready, int fill) {
    qps[peer].readyHead = &ready;
    qps[peer].sinkAddr = reinterpret_cast<uintptr_t>(&sink);
    sink.postedGetEnd = expectedEnd = ready;
    expectedKey = ready ? reinterpret_cast<uintptr_t>(qps) : 0;
    polled = joined = finished = false;
    pcclGinRequest_t req;
    std::memset(&req, fill, sizeof(req));
    pcclGinApi_FlushAsync<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, peer, &req, 0);
    // Engram skips unused all-zero slots before calling wait.
    uint32_t words[4];
    std::memcpy(words, &req, sizeof(words));
    if (words[0] || words[1] || words[2] || words[3])
      pcclGinApi_Wait<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, req, false, nullptr, hggc::relaxed, &abort);
    assert(polled == (ready != 0) && finished == polled && !joined);
    assert(words[2] == peer && words[3] == 1);
  };
  for (int fill : {0, 0x5a}) {
    run(0, 1, fill);
    run(0, 2, fill);
    run(1, 1, fill);
    run(0, 0, fill);
  }
  puts("EIC_FLUSH_REQUEST_PASS peer_zero first_ticket empty_queue");
}

void testWaitGroup() {
  pcclxGinEicGPUContext context{};
  pcclxGinEicQp qps[2]{};
  pcclxGinEicQpSink sink{};
  qps[1].sinkAddr = reinterpret_cast<uintptr_t>(&sink);
  uint64_t ready = 8;
  qps[1].readyHead = &ready;
  expectedEnd = ready;
  context.mainQps = qps;
  pcclGinCtx ctx{&context, 0, PCCL_GIN_RESOURCE_SHARING_CTA};
  auto run = [&](uint64_t posted, uint64_t visible, bool batch, unsigned group, uint32_t abort) {
    activeMask = 0x2a;
    expectedGroup = group;
    expectedKey = batch ? reinterpret_cast<uintptr_t>(qps) : 0;
    polled = joined = finished = false;
    sink.postedGetEnd = posted;
    sink.visibleGetEnd = visible;
    pcclGinRequest_t req{};
    pcclGinApi_FlushAsync<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, 1, &req, 0);
    pcclGinApi_Wait<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, req, false, nullptr, hggc::relaxed, &abort);
    assert(polled && joined == (batch && group == 0x22) && finished == !abort);
  };
  run(8, 0, true, 0x22, 0);  // Only the two GET lanes sharing a self SQ rendezvous.
  run(8, 0, true, 0x22, 1);  // An aborted lane still reaches the join.
  run(8, 0, true, 0x02, 0);
  run(0, 0, false, 0x22, 0); // PUT only.
  run(9, 0, false, 0x22, 0); // An earlier request never waits on a later GET.
  run(8, 8, false, 0x22, 0);
  puts("EIC_WAIT_GROUP_PASS sparse_mask scope abort prefix visible");
}

int main() {
  testFlushRequest();
  testWaitGroup();
  constexpr size_t span = pcclxGinEicMrSegmentBytes;
  assert((span + 4095 + 4095) / 4096 == 16384); // Safe at the worst initial page offset.
  const pcclxGinEicMrAddress local[] = {{1000, 11, 41}, {2000, 12, 42}, {3000, 13, 43}};
  const pcclxGinEicMrAddress remote[] = {
    {4000, 21, 0}, {5000, 22, 0}, {6000, 23, 0},
    {7000, 31, 0}, {8000, 32, 0}, {9000, 33, 0},
  };
  pcclxGinEicMemHandle handle{local, remote, 2 * span + 13, 3, 2};
  assert(resolveSegment(&handle, 2 * span + 12, 1).remaining == 1);
  assert(resolveSegment(&handle, 2 * span + 12, -1).key == 13);
  uint64_t reservation = 0;
  pcclxGinEicQp qp{};
  pcclxGinEicGetSlot slots[8]{};
  pcclxGinEicQpSink sink{};
  pcclxGinEicReadback rb{};
  rb.slots = slots;
  sink.readback = &rb;
  sink.version = PCCLX_GIN_EIC_VERSION;
  qp.sinkAddr = reinterpret_cast<uintptr_t>(&sink);
  qp.nwqes = 8;
  qp.resvHead = &reservation;
  capacity = UINT64_MAX;
  auto ticket = postTransfer(&qp, &handle, span - 4, &handle, span - 8, 16, 1, true,
                             true, {12345, 44, 8}, 5, true);
  assert(ticket == 3 && submitted == std::vector<uint64_t>{3});
  assert(entries[0].bytes == 4 && entries[0].lkey == 11 && entries[0].rkey == 31);
  assert(entries[0].local == 1000 + span - 8 && entries[0].remote == 7000 + span - 4);
  assert(entries[1].bytes == 4 && entries[1].lkey == 11 && entries[1].rkey == 32 && entries[1].remote == 8000);
  assert(entries[2].bytes == 8 && entries[2].lkey == 12 && entries[2].rkey == 32 && entries[2].local == 2000);
  assert(entries[3].signal && entries[3].value == 5 && entries[3].remote == 12345 && entries[3].rkey == 44);

  reservation = 0;
  entries.clear();
  submitted.clear();
  ticket = postTransfer(&qp, &handle, 0, &handle, 0, span + 8, 0, false, false, {}, 0, false);
  assert(ticket == 2 && submitted.empty());
  assert(entries[0].bytes == pcclxGinEicMaxTransferBytes);
  assert(entries[1].bytes == span - pcclxGinEicMaxTransferBytes);
  assert(entries[2].bytes == 8 && entries[2].rkey == 22 && !entries[2].write);
  assert(sink.postedGetEnd == 3 && slots[0].end == 1 && slots[2].end == 3);
  assert(slots[0].rkey == 41 && slots[1].rkey == 41 && slots[2].rkey == 42);
  assert(slots[0].target == 2 && slots[1].target == 2 && slots[2].target == 2);
  assert(rb.otherGetEnd == 3);
  sink.readback = nullptr;  // A v100 plugin cannot service a new GET.
  try {
    (void)postTransfer(&qp, &handle, 0, &handle, 0, 8, 0, false, false, {}, 0, true);
    assert(false);
  } catch (int) { assert(reservation == 3 && entries.size() == 3); }
  sink.readback = &rb;

  reservation = 0;
  entries.clear();
  capacity = 2;
  ticket = postTransfer(&qp, &handle, span - 4, &handle, span - 8, 16, 1, true,
                        true, {12345, 44, 8}, 5, true);
  assert(ticket == UINT64_MAX && entries.size() == 2 && !entries.back().signal && submitted.empty());

  auto reset = [&] {
    reservation = 0;
    entries.clear();
    submitted.clear();
    published.clear();
    capacity = UINT64_MAX;
  };
  auto assertNoPublication = [&] {
    assert(reservation == 0 && entries.empty() && submitted.empty() && published.empty());
  };
  bool trapped = false;

  reset();
  try {
    (void)postTransfer(&qp, &handle, 0, &handle, handle.bytes - 8, 16, 1, true,
                       false, {}, 0, true);
  } catch (int) {
    trapped = true;
  }
  assert(trapped);
  assertNoPublication();

  reset();
  trapped = false;
  try {
    (void)postTransfer(&qp, &handle, handle.bytes - 8, &handle, 0, 16, 1, true,
                       false, {}, 0, true);
  } catch (int) {
    trapped = true;
  }
  assert(trapped);
  assertNoPublication();

  reset();
  trapped = false;
  try {
    (void)postTransfer(&qp, &handle, SIZE_MAX - 3, &handle, 0, 8, 1, true,
                       false, {}, 0, true);
  } catch (int) {
    trapped = true;
  }
  assert(trapped);
  assertNoPublication();

  reset();
  ticket = postTransfer(&qp, &handle, handle.bytes - 8, &handle, handle.bytes - 8,
                        8, 1, true, false, {}, 0, true);
  assert(ticket == 0 && entries.size() == 1 && entries[0].bytes == 8);
  assert(entries[0].local == 3000 + 5 && entries[0].remote == 9000 + 5);
  assert(entries[0].lkey == 13 && entries[0].rkey == 33);
  assert(published == std::vector<uint64_t>{0});
  assert(submitted == std::vector<uint64_t>{0});

  reset();
  trapped = false;
  try {
    runPutValue(&qp, &handle, handle.bytes - 4, 1, 0x1122334455667788ULL, false);
  } catch (int) {
    trapped = true;
  }
  assert(trapped);
  assertNoPublication();

  reset();
  runPutValue(&qp, &handle, handle.bytes - 8, 1, 0x1122334455667788ULL, false);
  assert(entries.size() == 1 && entries[0].bytes == 8);
  assert(entries[0].remote == 9000 + 5 && entries[0].rkey == 33);
  assert(published == std::vector<uint64_t>{0});
  assert(submitted == std::vector<uint64_t>{0});

  const uint64_t sample = 0x1122334455667788ULL;
  uint32_t halves[2];
  std::memcpy(halves, &sample, sizeof(sample));
  for (bool cta : {false, true}) {
    for (bool aggregate : {false, true}) {
      for (auto op : {pcclGinSignalInc, pcclGinSignalAdd}) {
        reset();
        runPutValue(&qp, &handle, span - 4, 1, sample, true, cta,
                    aggregate ? pcclGinOptFlagsAggregateRequests : 0, op);
        assert(reservation == 3 && entries.size() == 3 && lastSubmitCtaShared == cta);
        assert(entries[0].bytes == 4 && entries[0].value == halves[0]);
        assert(entries[0].rkey == 31 && entries[0].remote == 7000 + span - 4);
        assert(entries[1].bytes == 4 && entries[1].value == halves[1]);
        assert(entries[1].rkey == 32 && entries[1].remote == 8000);
        assert(entries[2].signal && entries[2].rkey == 44 && entries[2].remote == 12345);
        assert(entries[2].value == (op == pcclGinSignalInc ? 1u : 5u));
        assert((published == std::vector<uint64_t>{0, 2}));
        assert(submitted == (aggregate ? std::vector<uint64_t>{} : std::vector<uint64_t>{2}));
      }
    }
    reset();
    capacity = 1;
    runPutValue(&qp, &handle, span - 4, 1, sample, true, cta);
    assert(entries.size() == 1 && !entries[0].signal && submitted.empty());
    assert(published == std::vector<uint64_t>{0});
    reset();
    runPutValue(&qp, &handle, span - 4, 1, sample, true, cta, 0, pcclGinSignalAdd, 1);
    assertNoPublication();
  }

  puts("EIC_VA_SEGMENTS_PASS asymmetric_boundaries local_and_peer_keys get_max_transfer tail signal_once credits range_preflight exact_window_end put_value");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-va-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(prelude + put_value_types + 'namespace pcclx { namespace gin { namespace eic {\n'
                    + routing + context_access + readback_state + transfer + put_value + '\n}}}\n'
                    + put_value_trait + put_value_caller + wait_mocks + request_helpers + request_traits + tests)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-I', str(root / 'src/include'),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

host_source = (pathlib.Path(__file__).with_name('gin_host_eic.cc')).read_text()
register_local = host_source[host_source.index('static ncclResult_t eicRegisterLocalMr'):
                             host_source.index('static ncclResult_t eicLocalTarget')]
deregister = host_source[host_source.index('ncclResult_t ncclGinEicDeregMrSym(void*,'):
                         host_source.index('ncclResult_t ncclGinEicCloseColl')]
host_prelude = r'''
#include <cassert>
#include <climits>
#include <cstdio>
#include <new>
#include <vector>
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"
enum ncclResult_t { ncclSuccess, ncclInvalidArgument, ncclSystemError };
#define NCCLCHECK(expr) do { auto rc = (expr); if (rc != ncclSuccess) return rc; } while (0)
template <typename T>
struct MockBuffer {
  std::vector<T> entries;
  T* host = nullptr;
  T* gpu = nullptr;
  ncclResult_t allocate(size_t n) {
    entries.resize(n);
    host = gpu = entries.data();
    return ncclSuccess;
  }
  ncclResult_t releaseChecked() {
    entries.clear();
    return ncclSuccess;
  }
};
struct ibv_mr { uint32_t lkey, rkey; };
struct EicMrHandle {
  ibv_mr** mrs = nullptr;
  size_t segments = 0;
  MockBuffer<pcclxGinEicMrAddress> local, remote;
  MockBuffer<pcclxGinEicMemHandle> device;
};
struct Net {
  int nranks;
  struct { void* pd; } ib;
};
struct EicCollComm { Net* net; };
static std::vector<size_t> lengths;
static std::vector<uint32_t> deregistered;
static size_t failRegistration = 0;
static uint32_t failDeregistration = 0;
ncclResult_t wrap_ibv_reg_mr(ibv_mr** out, void*, void*, size_t bytes, int) {
  lengths.push_back(bytes);
  if (lengths.size() == failRegistration) return ncclSystemError;
  const auto key = static_cast<uint32_t>(lengths.size());
  *out = new ibv_mr{key, key + 100};
  return ncclSuccess;
}
ncclResult_t wrap_ibv_dereg_mr(ibv_mr* mr) {
  if (mr->lkey == failDeregistration) return ncclSystemError;
  deregistered.push_back(mr->lkey);
  delete mr;
  return ncclSuccess;
}
'''
host_tests = r'''
int main() {
  constexpr auto span = pcclxGinEicMrSegmentBytes;
  Net net{2, {nullptr}};
  EicCollComm comm{&net};
  std::vector<char> allocation(2 * span + 14);
  auto* memory = allocation.data() + 1; // The driver may have to pin a partial first page.
  auto* handle = new EicMrHandle;
  failRegistration = 3;
  assert(eicRegisterLocalMr(&comm, handle, memory, 2 * span + 13, 0, 1) == ncclSystemError);
  assert((lengths == std::vector<size_t>{span, span, 13}));
  assert(handle->mrs[0] != nullptr && handle->mrs[1] != nullptr && handle->mrs[2] == nullptr);
  assert(handle->local.host[1].base == reinterpret_cast<uintptr_t>(memory) + span);
  assert(handle->local.host[1].localRkey == handle->mrs[1]->rkey);
  failDeregistration = 1;
  assert(ncclGinEicDeregMrSym(&comm, handle) == ncclSystemError);
  assert((deregistered == std::vector<uint32_t>{2}));
  assert(handle->mrs[0] != nullptr && handle->mrs[1] == nullptr);
  failDeregistration = 0;
  assert(ncclGinEicDeregMrSym(&comm, handle) == ncclSuccess);
  assert((deregistered == std::vector<uint32_t>{2, 1}));
  puts("EIC_VA_MR_ROLLBACK_PASS rollback retries do not double deregister");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-va-reg-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(host_prelude + register_local + deregister + host_tests)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-I', str(root / 'src/include'),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

device_atomics = r'''
namespace hggc {
enum thread_scope { thread_scope_device };
enum memory_order { memory_order_relaxed, memory_order_acquire, memory_order_release };
template<typename T, thread_scope> struct atomic_ref {
  T& word;
  explicit atomic_ref(T& w) : word(w) {}
  T load(memory_order) const { return word; }
  void store(T value, memory_order) const { word = value; }
};
}
'''
doorbell_prelude = device_atomics + r'''
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"
#define PCCL_DEVICE_INLINE inline
static bool mmioNeedsFence = false;
static pcclxGinEicQpSink* activeSink = nullptr;
static void (*onBusy)() = nullptr;
static std::vector<uint64_t> rings;
int blockFences = 0;
int deviceFences = 0;
void __threadfence_block() { ++blockFences; }
void __threadfence() { ++deviceFences; mmioNeedsFence = false; }
void atomicExch(int* ptr, int value) { assert(!mmioNeedsFence); *ptr = value; }
void membar() { __threadfence(); }
int currentLane = 17;
uint32_t active = 1u << 17;
int* laneLocks[32] = {};
uint64_t* laneHeads[32] = {};
uint32_t laneRequests[32] = {};
uint64_t laneTargets[32] = {};
int joins = 0;
namespace pccl { namespace utility { int lane() { return currentLane; } } }
uint32_t __activemask() { return active; }
uint32_t __match_any_sync(uint32_t mask, unsigned long long key) {
  uint32_t group = 0;
  for (int i = 0; i < 32; ++i)
    if ((mask & (1u << i)) && (uintptr_t(laneLocks[i]) == key || uintptr_t(laneHeads[i]) == key))
      group |= 1u << i;
  assert(group & (1u << currentLane));
  return group;
}
template <typename T> T __shfl_sync(uint32_t group, T value, int src) {
  assert(group & (1u << src));
  assert(laneLocks[src] == laneLocks[currentLane]);
  if (sizeof(T) == sizeof(uint32_t)) {
    assert(value == laneRequests[currentLane]);
    return laneRequests[src];
  }
  return laneTargets[src];
}
unsigned long long atomicAdd(unsigned long long* ptr, unsigned long long value) {
  const auto old = *ptr;
  *ptr += value;
  return old;
}
void __syncwarp(uint32_t group) {
  assert((group & (1u << currentLane)) && !*laneLocks[currentLane] && !mmioNeedsFence);
  ++joins;
}
int __ffs(uint32_t mask) { return __builtin_ffs(static_cast<int>(mask)); }
template <typename T> T atomicRead(T* ptr) { return *ptr; }
unsigned long long atomicCAS(unsigned long long* ptr, unsigned long long expected,
                             unsigned long long value) {
  const auto old = *ptr;
  if (old == expected) *ptr = value;
  return old;
}
int atomicCAS(int* ptr, int expected, int value) {
  int old = *ptr;
  if (old == expected) *ptr = value;
  else if (onBusy != nullptr) onBusy();
  return old;
}
unsigned long long atomicMax(unsigned long long* ptr, unsigned long long value) {
  if (activeSink != nullptr && ptr == &activeSink->acknowledged) {
    assert(!mmioNeedsFence && !rings.empty() && rings.back() >= value);
  }
  unsigned long long old = *ptr;
  if (value > old) *ptr = value;
  return old;
}
void eicRingDb(pcclxGinEicQp*, uint64_t next) { rings.push_back(next); mmioNeedsFence = true; }
'''
doorbell_tests = r'''
template<bool ctaShared>
void testWriteBatch() {
  // Four lanes reserve six slots across a 32-bit rollover. The last two
  // lanes defer their requests, so only the first three slots can be rung.
  const uint64_t first = 0xfffffffeull;
  uint64_t reserved = first, ready = first, producer = first;
  int lock = 0;
  pcclxGinEicQp qp{};
  pcclxGinEicQpSink sink{};
  qp.resvHead = &reserved;
  qp.readyHead = &ready;
  qp.prodIdx = &producer;
  qp.postLock = &lock;
  qp.sinkAddr = uintptr_t(&sink);
  const int lanes[] = {1, 3, 7, 31};
  const uint32_t offsets[] = {0, 1, 3, 4};
  active = 0;
  for (int i = 0; i < 4; ++i) {
    const int lane = lanes[i];
    active |= 1u << lane;
    laneLocks[lane] = &lock;
    laneHeads[lane] = &reserved;
    laneRequests[lane] = (i < 2 ? 0x80000000u : 0u) | (1u + i % 2);
    laneTargets[lane] = first;
  }
  EicBatch batch[4];
  for (int i = 0; i < 4; ++i) {
    currentLane = lanes[i];
    auto ticket = eicReserveWqeSlots(&qp, 1 + i % 2, i < 2, &batch[i]);
    assert(ticket == first + offsets[i] && batch[i].first == first);
    assert(batch[i].group == active && batch[i].total == 6 && batch[i].notify == 3);
  }
  assert(reserved == first + 6);
  rings.clear();
  joins = 0;
  // Replay the issuer last. Only it can publish the whole reservation.
  for (int i = 3; i >= 0; --i) {
    currentLane = lanes[i];
    assert(ready == first && rings.empty());
    eicSubmitBatch<ctaShared>(&qp, batch[i]);
    laneHeads[currentLane] = nullptr;
  }
  assert(joins == 8 && ready == reserved && producer == first + 3 && lock == 0);
  assert((rings == std::vector<uint64_t>{first + 3}));
  active = 1u << currentLane;
  eicRingPendingDb<ctaShared>(&qp);
  assert(producer == reserved && rings.size() == 2 && rings.back() == reserved);
}

template<bool ctaShared>
void testDoorbellGroups() {
  // Replay a sparse warp with interleaved QPs. The largest ticket is not
  // necessarily the leader's or the last lane's. Include a 32-bit rollover.
  uint64_t producer[3] = {}, ready[3] = {0x100000011ull, 64, 55};
  int locks[3] = {};
  pcclxGinEicQp qp[3]{};
  pcclxGinEicQpSink sinks[3]{};
  const int lanes[] = {1, 3, 7, 13, 17, 31};
  const int owners[] = {0, 1, 0, 2, 1, 0};
  const uint64_t targets[] = {0xfffffffeu, 48, 0x100000001ull, 42, 32, 0xffffffffu};
  for (int i = 0; i < 3; ++i) {
    qp[i].postLock = &locks[i];
    qp[i].readyHead = &ready[i];
    qp[i].prodIdx = &producer[i];
    qp[i].sinkAddr = uintptr_t(&sinks[i]);
  }
  active = 0;
  for (int i = 0; i < 6; ++i) {
    active |= 1u << lanes[i];
    laneLocks[lanes[i]] = &locks[owners[i]];
    laneTargets[lanes[i]] = targets[i];
  }
  rings.clear();
  joins = 0;
  for (int i = 0; i < 6; ++i) {
    currentLane = lanes[i];
    auto* q = &qp[owners[i]];
    eicRingSqDb<ctaShared>(q, targets[i], eicSqGroup(q));
  }
  assert((rings == std::vector<uint64_t>{0x100000001ull, 48, 42}));
  assert(joins == 5);
  for (int i = 0; i < 3; ++i)
    assert(!locks[i] && producer[i] == rings[i] && sinks[i].acknowledged == rings[i]);
  rings.clear();
  active = 1u << 17;
  currentLane = 17;
}
int main() {
  testWriteBatch<false>();
  testWriteBatch<true>();
  puts("EIC_WRITE_BATCH_PASS sparse_members mixed_counts deferred_suffix");
  testDoorbellGroups<false>();
  testDoorbellGroups<true>();
  uint64_t ready = 0, producer = 0;
  int lock = 0;
  pcclxGinEicQp qp{};
  pcclxGinEicQpSink sink{};
  qp.readyHead = &ready;
  qp.prodIdx = &producer;
  qp.postLock = &lock;
  laneLocks[currentLane] = &lock;
  qp.sinkAddr = reinterpret_cast<uintptr_t>(&sink);
  activeSink = &sink;
  eicTryRingPendingDb(&qp);
  assert(rings.empty());
  ready = 2;
  eicTryRingPendingDb(&qp);
  assert((rings == std::vector<uint64_t>{2}) && producer == 2 && lock == 0);
  eicAdvanceSqDoorbell(&qp, 2);
  assert(rings.size() == 1);
  ready = 4;
  lock = 1;
  eicTryRingPendingDb(&qp);
  assert(rings.size() == 1 && producer == 2);
  lock = 0;
  eicTryRingPendingDb(&qp);
  assert((rings == std::vector<uint64_t>{2, 4}) && producer == 4);
  ready = producer = 6;
  eicTryRingPendingDb(&qp);
  assert(rings.size() == 2);
  ready = 7;
  blockFences = deviceFences = 0;
  eicTryRingPendingDb<true>(&qp);
  // CTA scope for the software acquisition, device scope after the MMIO.
  assert(blockFences == 1 && deviceFences == 1 && producer == 7 && lock == 0);
  ready = 8;
  blockFences = deviceFences = 0;
  eicTryRingPendingDb<false>(&qp);
  assert(blockFences == 0 && deviceFences == 2 && producer == 8 && lock == 0);

  // The owner published 12 but has not issued its MMIO. Advertise 6 while it
  // is paused, then return after its physical acknowledgement, still under lock.
  producer = 12;
  ready = 48;
  lock = 1;
  static int attempts = 0;
  onBusy = [] {
    assert(++attempts <= 2);
    if (attempts == 2) {
      assert(activeSink->requested == 6 && activeSink->acknowledged == 0);
      eicRingDb(nullptr, 12);
      membar();
      atomicMax(&activeSink->acknowledged, 12);
    }
  };
  eicRingSqDb(&qp, 6, eicSqGroup(&qp));
  assert(attempts == 2 && lock == 1 && rings.back() == 12);
  onBusy = nullptr;
  atomicExch(&lock, 0);
  sink.requested = 32;
  eicRingSqDb(&qp, 24, eicSqGroup(&qp));
  assert(producer == 32 && sink.acknowledged == 32 && rings.back() == 32);
  const size_t count = rings.size();
  eicRingSqDb(&qp, 20, eicSqGroup(&qp));
  assert(rings.size() == count && sink.acknowledged == 32);
  eicRingSqDb<true>(&qp, 40, eicSqGroup(&qp));
  assert(producer == 40 && sink.acknowledged == 40);
  eicTryRingPendingDb(&qp);
  assert(producer == 48 && rings.back() == 48 && lock == 0);
  const size_t before = rings.size();
  eicSubmit(&qp, 48, 49, false);
  assert(ready == 50 && producer == 48 && rings.size() == before);
  eicSubmit(&qp, 50, 50, true);
  assert(ready == 51 && producer == 51 && rings.size() == before + 1);
  sink.requested = 80; // A future request cannot advance past readyHead.
  eicSubmit(&qp, 51, 51, true);
  assert(producer == 52 && sink.acknowledged == 52 && rings.back() == 52);
  puts("EIC_QP_DOORBELL_PASS sparse_members mixed_qps absolute_max retry deferred");
  puts("EIC_CREDIT_DOORBELL_PASS retry_only_new_frontier acknowledged_mmio deferred_suffix");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-credit-doorbell-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(doorbell_prelude + state_fence + release_lock + batch_type + reserve_slots +
                    sq_doorbell + submit_batch + doorbell_tests)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-I', str(root / 'src/include'),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

poll_prelude = r'''
#include <cassert>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "pccl_device/gin/eic/gin_eic_hw.h"
#define PCCL_DEVICE_INLINE inline
#define __device__
#define __noinline__ __attribute__((noinline))
struct FatalCqeTrap {};
#define __trap() throw FatalCqeTrap{}
char fatalDiagnostic[256];
int captureDiagnostic(const char* format, ...) {
  va_list args;
  va_start(args, format);
  int n = std::vsnprintf(fatalDiagnostic, sizeof(fatalDiagnostic), format, args);
  va_end(args);
  assert(n > 0 && size_t(n) < sizeof(fatalDiagnostic));
  return n;
}
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"
pcclxGinEicQpSink pollSink{};
uint64_t eicReadSqFrontier(unsigned long long& x) { return x; }
pcclxGinEicQp makeQp(int* poll, uint64_t* cons, uint64_t* tail, void* cq,
                     uint32_t count, int* post, uint64_t* prod) {
  pcclxGinEicQp qp{};
  qp.qpn = 0x123; qp.cqn = 0x456;
  qp.pollLock = poll; qp.consIdx = cons; qp.cqTail = tail;
  qp.cqCqe = cq; qp.ncqes = count; qp.nwqes = count / 2;
  qp.postLock = post; qp.prodIdx = prod;
  qp.sinkAddr = reinterpret_cast<uintptr_t>(&pollSink);
  return qp;
}
uint32_t pollWarpMask = 1;
uint32_t pollGroup = 1;
uint64_t peerTarget = 0;
int mmioRounds = 0;
uint32_t __activemask() { return pollWarpMask; }
uint32_t __match_any_sync(uint32_t mask, unsigned long long) {
  assert(mask == pollWarpMask);
  return pollGroup;
}
int __ffs(uint32_t value) { return __builtin_ffs(static_cast<int>(value)); }
uint32_t __ballot_sync(uint32_t group, bool value) { assert(group == pollGroup); return value ? 1u : 0u; }
uint64_t __shfl_sync(uint32_t group, uint64_t value, int src) {
  assert(group == pollGroup && (group & (1u << src)));
  return src == 0 ? value : peerTarget;
}
int __shfl_sync(uint32_t group, int state, int src) {
  assert(group == pollGroup && src == 0);
  return state;
}
uint32_t abortAfter = 0;
namespace pccl { namespace utility {
int lane() { return 0; }
bool testAbort(uint32_t* abortFlag, uint32_t& steps) {
  assert(++steps < 64);  // A missed trap must not leave the host test spinning.
  return (abortFlag && *abortFlag) || (abortAfter && steps >= abortAfter);
}
}}
template <typename T> T atomicRead(T* ptr) { return *ptr; }
int atomicCAS(int* ptr, int expected, int value) {
  int old = *ptr;
  if (old == expected) *ptr = value;
  return old;
}
unsigned long long atomicCAS(unsigned long long* ptr, unsigned long long expected,
                             unsigned long long value) {
  unsigned long long old = *ptr;
  if (old == expected) *ptr = value;
  return old;
}
unsigned long long atomicMax(unsigned long long* ptr, unsigned long long value) {
  unsigned long long old = *ptr;
  if (value > old) *ptr = value;
  return old;
}
template <bool ctaShared> void qpStateFence() {}
void membar() {}
int systemFences = 0;
void __threadfence_system() { systemFences++; }
template <bool ctaShared = false> void lockRelease(int* lock) { *lock = 0; }
int refreshes = 0, notifications = 0, delayedScans = 0;
uint64_t deferredReady = 0;
bool delayedCredit = false;
template <bool ctaShared> void eicTryRingPendingDb(pcclxGinEicQp* qp) {
  refreshes++;
  if (delayedCredit && !deferredReady) {
    if (++delayedScans == 2) deferredReady = 1;
    return;
  }
  if (deferredReady > *qp->prodIdx) {
    *qp->prodIdx = deferredReady;
    notifications++;
  }
}
int readyReads = 0;
bool readyCqe = false;
#define printf captureDiagnostic
#define eicCqeReady decodeRingCqe
''' + cq_decoder + r'''
#undef eicCqeReady
#undef printf
bool eicCqeReady(pcclxGinEicQp* qp, uint64_t ticket, bool& misplaced) {
  if (qp->cqCqe) return decodeRingCqe(qp, ticket, misplaced);
  if (!readyCqe) return false;
  assert(++readyReads <= 4);
  if (readyReads == 4) *qp->postLock = 0;
  return true;
}
uint64_t lastDb, retiredGets;
void eicUpdateCqDb(pcclxGinEicQp* qp, uint64_t tail) {
  assert(*qp->postLock && *qp->pollLock);
  lastDb = tail;
  ++mmioRounds;
}
void eicRetireGets(pcclxGinEicQp* qp, uint64_t end) {
  assert(*qp->pollLock && *qp->consIdx < end && lastDb == *qp->cqTail);
  retiredGets = end;
}
'''
poll_tests = r'''
template <bool ctaShared>
void testCreditBatch() {
  constexpr uint64_t first = 65534; // Cross both the physical ring and 16-bit request ID wrap.
  constexpr unsigned batchLimit = ctaShared ? 8 : 64;
  constexpr unsigned cqSlots = 256;
  fic2_soe_hw_cqe cq[cqSlots];
  uint64_t completed, tail, submitted;
  int pollLock = 0, postLock = 0;
  auto qp = makeQp(&pollLock, &completed, &tail, cq, cqSlots, &postLock, &submitted);
  pcclxGinEicGetSlot slots[cqSlots / 2]{};
  pcclxGinEicReadback rb{};
  auto reset = [&]() {
    memset(slots, 0, sizeof(slots));
    rb.slots = slots;
    pollSink = {};
    pollSink.version = PCCLX_GIN_EIC_VERSION;
    pollSink.readback = &rb;
    pollLock = postLock = 0;
    fatalDiagnostic[0] = '\0';
    memset(cq, 0xff, sizeof(cq));
    completed = first;
    tail = lastDb = first * PCCLX_EIC_EP_NUM;
    retiredGets = first;
    submitted = first + batchLimit + 2;
    for (uint64_t ticket = first; ticket < submitted; ++ticket) {
      uint64_t pos = ticket * PCCLX_EIC_EP_NUM;
      auto& c = cq[pos % qp.ncqes];
      c.raw = 0;
      auto* raw = reinterpret_cast<uint8_t*>(&c);
      raw[4] = uint8_t(ticket);
      raw[5] = uint8_t(ticket >> 8);
      c.opcode = (ticket & 1) ? FIC2_SOE_WC_READ : FIC2_SOE_WC_WRITE;
      c.own = uint8_t(1 ^ ((pos / qp.ncqes) & 1));
      cq[(pos + 1) % qp.ncqes] = c;
    }
  };
  auto expect = [&](unsigned count, bool credit) {
    int before = systemFences;
    assert(eicPollCqAt<ctaShared>(&qp, first, nullptr, credit) == 0);
    assert(completed == first + count && tail == completed * PCCLX_EIC_EP_NUM);
    assert(systemFences == before + 1);
    assert(eicPollCqAt<ctaShared>(&qp, completed - 1, nullptr) == 0 && systemFences == before + 2);
    assert(fatalDiagnostic[0] == '\0');
  };
  auto expectFatal = [&](uint64_t target, uint64_t badTicket, uint8_t status, const char* reason,
                         uint32_t* abortFlag, bool credit, unsigned ep = 0) {
    const auto cqIndex = badTicket * PCCLX_EIC_EP_NUM + ep;
    auto& bad = cq[cqIndex % cqSlots];
    bad.raw = status;
    try {
      (void)eicPollCqAt<ctaShared>(&qp, target, abortFlag, credit);
      assert(false && "failed CQE returned");
    } catch (const FatalCqeTrap&) {
      char expected[sizeof(fatalDiagnostic)];
      std::snprintf(expected, sizeof(expected),
                    "GIN/EIC fatal CQE: qpn=0x123 cqn=0x456 cq_index=%llu req_id=%u opcode=0x%02x status=0x%02x reason=%s\n",
                    static_cast<unsigned long long>(cqIndex), unsigned(uint16_t(badTicket)),
                    unsigned(bad.opcode), unsigned(status), reason);
      assert(std::strcmp(expected, fatalDiagnostic) == 0);
      assert(completed == first && tail == first * PCCLX_EIC_EP_NUM);
    }
  };
  reset();
  expect(batchLimit, true);
  reset();
  expectFatal(first, first + batchLimit - 1, 0x40, "send MR local protection error", nullptr, true);
  reset();
  expect(1, false);
  reset();
  submitted = first + 3;
  expect(3, true);
  reset();
  uint32_t noAbort = 0;
  auto& third = cq[((first + 2) * PCCLX_EIC_EP_NUM) % qp.ncqes];
  third.own = 0xff;
  expectFatal(first + 2, first + 1, 0x02, "remote access error (NAK 0x62)", &noAbort, false);
  reset();
  expectFatal(first + 2, first + 2, 0xfe, "unknown EIC CQE status", &noAbort, false);
  reset();
  expectFatal(first + 2, first, 0x40, "send MR local protection error", &noAbort, false, 1);
  reset();
  expectFatal(first + 2, first + 1, 0x02, "remote access error (NAK 0x62)", &noAbort, false, 1);
  reset();
  reinterpret_cast<uint8_t*>(&third)[4] ^= 1;
  expect(2, true);
  for (unsigned ep = 0; ep < 2; ++ep) {
    reset();
    cq[(first * 2 + (ep ^ 1)) % cqSlots].own = 0xff;
    expectFatal(first, first, 0x40, "send MR local protection error", &noAbort, false, ep);
    reset();
    cq[first * 2 % cqSlots].own = 0xff;
    expectFatal(first + 1, first + 1, 0x02, "remote access error (NAK 0x62)", &noAbort, false, ep);
  }

  // A ready PUT after a partial GET must not release the GET or skip its
  // other EP. Also exercise PUT and atomic gaps, stale IDs and both wraps.
  auto gap = [&](unsigned opcode, unsigned ep, bool wrongId, bool credit, bool peers) {
    reset();
    pollWarpMask = peers ? 3 : 1;
    pollSink.postedGetEnd = first + 2;
    submitted = first + 3;
    auto* pair = &cq[((first + 1) * PCCLX_EIC_EP_NUM) % cqSlots];
    pair[0].opcode = pair[1].opcode = opcode;
    const auto original = pair[ep];
    if (wrongId) reinterpret_cast<uint8_t*>(&pair[ep])[5] ^= 1;
    else pair[ep].own ^= 1;
    auto poll = [&]() { return eicPollCqAt<ctaShared>(&qp, first + 2, &noAbort, credit); };
    abortAfter = 3;
    assert(poll() == -1);
    abortAfter = 0;
    assert(completed == first + 1 && retiredGets == completed);
    assert(tail == lastDb && tail == completed * PCCLX_EIC_EP_NUM && !pollLock && !postLock);
    pair[ep] = original;
    assert(poll() == 0);
    assert(completed == first + 3 && retiredGets == completed);
    assert(tail == lastDb && tail == completed * PCCLX_EIC_EP_NUM && !pollLock && !postLock);
    pollWarpMask = 1;
    pollSink.postedGetEnd = 0;
  };
  for (unsigned ep = 0; ep < 2; ++ep) {
    for (unsigned wrongId = 0; wrongId < 2; ++wrongId) {
      gap(FIC2_SOE_WC_READ, ep, wrongId, false, false);
      gap(FIC2_SOE_WC_READ, ep, wrongId, true, false);
      gap(FIC2_SOE_WC_READ, ep, wrongId, false, true);
      gap(FIC2_SOE_WC_WRITE, ep, wrongId, false, false);
      gap(FIC2_SOE_WC_NOFETCH_ADD, ep, wrongId, true, false);
    }
  }
  // Physical order 1,0,2 across the 16-bit request ID wrap. The logical
  // prefix can complete behind a hole, but a credit wait must also free CQ.
  auto at = [&](unsigned pos, unsigned ep) -> fic2_soe_hw_cqe& {
    return cq[((first + pos) * 2 + ep) % cqSlots];
  };
  // An older request can be far behind a newer, still empty physical pair.
  reset();
  submitted = first + 9;
  for (unsigned ep = 0; ep < 2; ++ep) {
    at(0, ep).own = 0xff;
    at(0, ep).req_id = uint16_t(first + 8);
    at(8, ep).req_id = uint16_t(first);
  }
  assert(eicPollCqAt<ctaShared>(&qp, first, &noAbort) == 0);
  assert(completed == first + 1 && tail == first * 2 && !pollLock && !postLock);
  for (unsigned ep = 0; ep < 2; ++ep) at(0, ep).own = uint8_t(1 ^ ((first * 2 / cqSlots) & 1));
  assert(eicPollCqAt<ctaShared>(&qp, first + 8, &noAbort) == 0);
  assert(completed == submitted && tail == submitted * 2);

  reset();
  submitted = first + 3;
  for (unsigned ep = 0; ep < 2; ++ep) {
    at(0, ep).req_id = uint16_t(first + 1);
    at(1, ep).req_id = uint16_t(first);
  }
  const auto missing = at(0, 1).own;
  at(0, 1).own = 0xff;
  assert(eicPollCqAt<ctaShared>(&qp, first, &noAbort) == 0);
  assert(completed == first + 1 && tail == first * 2);
  abortAfter = 3;
  assert(eicPollCqAt<ctaShared>(&qp, first, &noAbort, true) == -1);
  abortAfter = 0;
  assert(completed == first + 1 && tail == first * 2);
  at(0, 1).own = missing;
  assert(eicPollCqAt<ctaShared>(&qp, first, &noAbort, true) == 0);
  assert(completed == submitted && tail == submitted * 2);

  // Independent endpoint permutations. Give back the leading CQ pair
  // before either half of the oldest WQE is present, then overwrite it.
  reset();
  submitted = first + 3;
  for (unsigned i = 0; i < 3; ++i) {
    at(i, 0).req_id = uint16_t(first + ((i + 1) % 3));
    at(i, 1).req_id = uint16_t(first + ((i + 2) % 3));
  }
  const auto saved = at(1, 1).own;
  at(1, 1).own = 0xff;
  abortAfter = 4;
  assert(eicPollCqAt<ctaShared>(&qp, first + 2, &noAbort) == -1);
  abortAfter = 0;
  assert(tail == (first + 1) * 2 && completed == first && retiredGets == first);
  at(0, 0).raw = at(0, 1).raw = 0x40; // Must never read this returned pair again.
  at(1, 1).own = saved;
  pollWarpMask = 3;
  assert(eicPollCqAt(&qp, first + 2, &noAbort) == 0);
  pollWarpMask = 1;
  assert(completed == submitted && tail == submitted * 2);
  for (const auto& slot : slots) assert(!slot.doneMask && !slot.seenMask);
  reset();
  // Lanes 0 and 2 share a QP, lane 1 belongs to another. The leader
  // waits through lane 2's ticket and returns the entire prefix once.
  pollWarpMask = 7;
  pollGroup = 5;
  peerTarget = first + 3;
  const int beforeGroup = mmioRounds;
  assert(eicPollCqAt<ctaShared>(&qp, first, &noAbort) == 0);
  assert(completed == first + 4 && tail == 2 * completed);
  assert(!pollLock && !postLock && mmioRounds == beforeGroup + 1);
  pollGroup = 1;
  reset();
  // Simulate this QP's leader in a warp with another independent GET QP.
  // The device integration test exercises all participating lanes together.
  pollWarpMask = 3;
  pollSink.postedGetEnd = first + 3;
  const int previousRounds = mmioRounds;
  assert(eicPollCqAt(&qp, first + 2, &noAbort) == 0);
  assert(completed == first + 3 && tail == 2 * (first + 3));
  assert(!pollLock && !postLock && mmioRounds == previousRounds + 1);
  reset();
  cq[(first * 2) % cqSlots].raw = 0x40;
  try {
    (void)eicPollCqAt(&qp, first, &noAbort);
    assert(false);
  } catch (const FatalCqeTrap&) {
    assert(completed == first && tail == first * 2 && mmioRounds == previousRounds + 1);
  }
  pollWarpMask = 1;
  pollSink.postedGetEnd = 0;
}
int main() {
  int pollLock = 0;
  uint64_t completed = 1, cqTail = 2, producer = 1;
  int sharedPostLock = 0;
  auto qp = makeQp(&pollLock, &completed, &cqTail, nullptr, 2, &sharedPostLock, &producer);
  assert(eicPollCqAt(&qp, 0, nullptr, true) == 0 && refreshes == 0);
  assert(systemFences == 1 && pollLock == 0);
  completed = cqTail = 0;
  uint32_t abort = 1;
  assert(eicPollCqAt(&qp, 0, &abort) == -1);
  assert(systemFences == 1 && completed == 0 && pollLock == 0);
  readyCqe = true;
  sharedPostLock = 1;
  assert(eicPollCqAt<true>(&qp, 0, nullptr, true) == 0 && refreshes == 0);
  assert(readyReads == 4 && systemFences == 2 && completed == 1 && cqTail == 2);
  assert(eicPollCqAt(&qp, 0, nullptr) == 0);
  assert(readyReads == 4 && systemFences == 3);
  completed = cqTail = producer = 0;
  readyReads = 0;
  delayedCredit = true;
  assert(eicPollCqAt(&qp, 0, nullptr, true) == 0);
  assert(delayedScans == 2 && refreshes == 3 && notifications == 1);
  assert(producer == 1 && completed == 1 && cqTail == 2 && systemFences == 4);
  testCreditBatch<true>();
  testCreditBatch<false>();
  puts("EIC_CQ_PAIRS_PASS contiguous dual_owner ids errors wrap abort_resume");
  puts("EIC_POLL_ABORT_ACQUIRE_PASS abort_and_cached_completion");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-poll-abort-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(poll_prelude + group_max + poll_cq + poll_tests)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-Wno-unknown-pragmas',
                    '-I', str(root / 'src/include'),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

wqe_address = source[source.index('PCCL_DEVICE_INLINE void* eicGetWqePtr'):
                     source.index('PCCL_DEVICE_INLINE void eicStoreSqe')]
remember_gets = source[source.index('PCCL_DEVICE_INLINE void eicRememberTarget'):
                       source.index('template <bool getWait = false>\nPCCL_DEVICE_INLINE void eicFinishGets')]
finish_gets = source[source.index('PCCL_DEVICE_INLINE uint64_t eicPostReadback'):
                     scoped_function('PCCL_DEVICE_INLINE void eicSubmitBatch')]
readback_test = device_atomics + r'''
#define __device__
#define __noinline__
template<typename T> T atomicRead(T* p) { return *p; }
uint64_t eicReadSqFrontier(unsigned long long& v) { return v; }
void membar() {}
void __threadfence_system() {}
template<bool cta = false> void qpStateFence() {}
void lockRelease(int* p) { *p = 0; }
void atomicExch(unsigned long long* p, unsigned long long x) { *p = x; }
int atomicCAS(int* p, int old, int x) { int v = *p; if (v == old) *p = x; return v; }
unsigned long long atomicAdd(unsigned long long* ptr, unsigned long long n) {
  auto old = *ptr; *ptr += n; return old;
}
int __popc(uint32_t mask) { return __builtin_popcount(mask); }
pcclxGinEicQp* sharedDataQp = nullptr;
unsigned readbackJoins = 0;
void __syncwarp(uint32_t mask) {
  if (mask == 1) return; // The self READ has only one issuer.
  assert(mask == 5 && sharedDataQp);
  auto* sink = reinterpret_cast<pcclxGinEicQpSink*>(sharedDataQp->sinkAddr);
  assert(!sink->readback->lock && sink->visibleGetEnd == 65553);
  ++readbackJoins;
}
uint32_t __activemask() { return sharedDataQp ? 7 : 1; }
uint32_t __match_any_sync(uint32_t, unsigned long long key) {
  return sharedDataQp && key == uintptr_t(sharedDataQp) ? 5 : 1;
}
int __ffs(uint32_t m) { return __builtin_ffs(m); }
uint64_t __shfl_sync(uint32_t group, uint64_t v, int src) {
  assert(group & (1u << src));
  return src == 2 ? 65553 : v;
}
int checksUntilAbort = 0;
namespace pccl { namespace utility {
int lane() { return 0; }
bool testAbort(uint32_t* p, uint32_t& steps) {
  assert(++steps < 16);
  return *p != 0 || (checksUntilAbort > 0 && --checksUntilAbort == 0);
}
}}
std::vector<uint64_t> polled;
bool interruptRead;
int eicPollCqAt(pcclxGinEicQp*, uint64_t ticket, uint32_t*) {
  polled.push_back(ticket);
  if (interruptRead) { interruptRead = false; return -1; }
  return 0;
}
''' + group_max + wqe_address + remember_gets + finish_gets + r'''
template<bool peerWait>
void testReadback() {
  entries.clear(); polled.clear(); submitted.clear(); published.clear();
  pcclxGinEicQp qp{}, self{};
  pcclxGinEicReadback rb{};
  pcclxGinEicQpSink sink{};
  pcclxGinEicGetSlot slots[4]{};
  pcclxGinEicReadTarget targets[3]{};
  rb.pending = targets; rb.capacity = 3; rb.home = 1;
  fic2_soe_hw_sqe sq[4]{};
  int lock = 0;
  uint64_t cons = 65535, reserved = 0;
  qp.consIdx = &cons; qp.pollLock = &lock; qp.nwqes = 4; qp.sqWqe = sq;
  qp.sinkAddr = reinterpret_cast<uintptr_t>(&sink);
  self.resvHead = &reserved; rb.self = &self; rb.slots = slots;
  rb.hostByte = 1000; rb.hostLkey = 12; sink.readback = &rb; capacity = UINT64_MAX;

  slots[3] = {65532, 99, 1, 0, 0}; // Old generation occupying the same physical slot.
  slots[0] = {65537, 17, 1, 0, 0}; sq[0].sge[0].addr = 111;
  slots[2] = {65539, 19, 1, 0, 0}; sq[2].sge[0].addr = 222;
  sink.postedGetEnd = 65539;
  eicRetireGets(&qp, 65539); cons = 65539;
  assert(rb.count == 1 && targets[0].first == 65537 && rb.last == 65539);
  sq[2].sge[0].addr = 444; // Credits permit SQ reuse before the public wait.
  eicFinishGets<peerWait>(&qp, 65536, nullptr);
  assert(entries.empty()); // This request covers only PUT.
  uint32_t abort = 0;
  interruptRead = true;
  eicFinishGets<peerWait>(&qp, 65537, &abort);
  assert(entries.size() == 1 && !entries[0].write && entries[0].bytes == 1);
  assert(entries[0].local == 1000 && entries[0].lkey == 12 && entries[0].remote == 222 && entries[0].rkey == 19);
  assert(!sink.visibleGetEnd && rb.inFlightFirst == 65537);

  // Another waiter owns the READ covering GETs 65537 through 65539.
  // Only the preceding PUT-only request can finish before that READ.
  rb.lock = 1;
  for (uint64_t end : {65536u, 65537u, 65538u, 65539u}) {
    checksUntilAbort = 4;
    eicFinishGets<peerWait>(&qp, end, &abort);
    assert((checksUntilAbort > 0) == (end == 65536));
    assert(rb.lock == 1 && !sink.visibleGetEnd && rb.inFlightFirst == 65537);
    assert(entries.size() == 1 && polled == std::vector<uint64_t>{0});
  }
  checksUntilAbort = 0;
  rb.lock = 0;

  slots[3] = {65540, 21, 1, 0, 0}; sq[3].sge[0].addr = 333;
  sink.postedGetEnd = 65540; eicRetireGets(&qp, 65540); cons = 65540;
  eicFinishGets<peerWait>(&qp, 65536, nullptr);
  assert(polled == std::vector<uint64_t>{0});
  eicFinishGets<peerWait>(&qp, 65540, nullptr); // Resume the posted READ, then cover the new GET.
  eicFinishGets<peerWait>(&qp, 65537, nullptr);
  eicFinishGets<peerWait>(&qp, 65540, nullptr);
  assert((polled == std::vector<uint64_t>{0, 0, 1}));
  assert(entries.size() == 2 && entries[1].remote == 333 && entries[1].rkey == 21);
  assert(sink.visibleGetEnd == 65540 && !rb.count && rb.inFlightFirst == 0);
  // Reusing a ring slot with an old tag does not make it a GET, even
  // when a later outstanding GET raised the posted watermark.
  sink.postedGetEnd = 65547;
  eicRetireGets(&qp, 65544);
  assert(!rb.count && rb.last == 65540);
  cons = 65544;
  slots[1] = {65546, 23, 1, 0, 0}; sq[1].sge[0].addr = 555;
  eicRetireGets(&qp, 65547); cons = 65547;
  assert(rb.count == 1 && targets[0].first == 65546 && rb.last == 65546);
  assert(targets[0].address == 555 && targets[0].rkey == 23);
  // A,B,A,host. A's last MR changes across two retirement batches.
  slots[3] = {65548, 24, 2, 0, 0}; sq[3].sge[0].addr = 666;
  slots[0] = {65549, 25, 1, 0, 0}; sq[0].sge[0].addr = 777;
  slots[1] = {65550, 26, 0, 0, 0}; sq[1].sge[0].addr = 888;
  sink.postedGetEnd = 65550;
  rb.otherGetEnd = 65550;
  eicRetireGets(&qp, 65550); cons = 65550;
  assert(rb.count == 3);
  memset(sq, 0, sizeof(sq)); // Reuse must not affect pending addresses.
  eicFinishGets<peerWait>(&qp, 65546, nullptr);
  assert(entries.size() == 3 && entries[2].remote == 777 && entries[2].rkey == 25);
  assert(sink.visibleGetEnd == 65547 && rb.count == 2);
  interruptRead = true;
  eicFinishGets<peerWait>(&qp, 65549, &abort);
  assert(entries.size() == 4 && entries[3].remote == 666 && entries[3].rkey == 24);
  assert(sink.visibleGetEnd == 65547 && rb.inFlightFirst == 65548);
  eicFinishGets<peerWait>(&qp, 65549, nullptr);
  assert(entries.size() == 4 && sink.visibleGetEnd == 65549 && rb.count == 1);
  eicFinishGets<peerWait>(&qp, 65550, nullptr);
  assert(entries.size() == 5 && entries[4].remote == 888 && entries[4].rkey == 26);
  assert(sink.visibleGetEnd == 65550 && !rb.count);
  // After the other destinations retire, later GETs are local again.
  slots[2] = {65551, 27, 1, 0, 0}; sq[2].sge[0].addr = 999;
  sink.postedGetEnd = 65551;
  eicRetireGets(&qp, 65551); cons = 65551;
  assert(rb.count == 1 && rb.pending[0].target == 1);
  eicFinishGets<peerWait>(&qp, 65551, nullptr);
  assert(entries.size() == 6 && entries[5].remote == 999 && sink.visibleGetEnd == 65551);
  // Lane 2 needs a later GET than lane 0. Lane 1 waits on a different QP.
  sharedDataQp = &qp;
  readbackJoins = 0;
  slots[0] = {65553, 28, 1, 0, 0}; sq[0].sge[0].addr = 1111;
  sink.postedGetEnd = 65553;
  eicRetireGets(&qp, 65553); cons = 65553;
  eicFinishGets<peerWait>(&qp, 65552, nullptr);
  assert(entries.size() == 7 && entries[6].remote == 1111 && readbackJoins == 1);
  sharedDataQp = nullptr;
}
int main() {
  testReadback<false>(); testReadback<true>();
  puts("EIC_GET_READBACK_PASS old_request slot_reuse aborted_read_resume per_target_coalescing");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-readback-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(prelude + readback_test)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-I', str(root / 'src/include'),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

wqe_builders = source[source.index('PCCL_DEVICE_INLINE void eicFillCommon'):
                      source.index('PCCL_DEVICE_INLINE void eicRingDb')]
dscp_test = r'''
#include <cassert>
#include <cstdio>
#include <cstring>
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"
#include "pccl_device/gin/eic/gin_eic_hw.h"
#define PCCL_DEVICE_INLINE inline
void eicStoreSqe(void* dst, const fic2_soe_hw_sqe* sqe) { std::memcpy(dst, sqe, sizeof(*sqe)); }
''' + wqe_address + wqe_builders + r'''
int main() {
  alignas(64) fic2_soe_hw_sqe rings[2][4];
  static_assert(sizeof(rings[0][0]) == FIC2_SEND_WQE_BB, "SQE stride");
  std::memset(rings, 0xff, sizeof(rings));
  uint64_t value = 7;
  for (unsigned slot = 0; slot < 2; ++slot) {
    pcclxGinEicQp qp{};
    qp.sqWqe = rings[slot];
    qp.nwqes = 4;
    qp.dscpSelect = slot;
    eicWriteRdmaWqe(&qp, 64, 1, 128, 2, 8, 0, false);
    eicWriteRdmaWqe(&qp, 64, 1, 128, 2, 8, 1, true);
    eicWriteInlineWqe(&qp, &value, sizeof(value), 128, 2, 2);
    eicWriteAtomicAddWqe(&qp, value, 128, 2, 3);
    for (const auto& sqe : rings[slot]) assert(sqe.dscp_sel == slot);
  }
  for (int i = 0; i < 4; ++i) {
    rings[1][i].dscp_sel = 0;
    assert(std::memcmp(&rings[0][i], &rings[1][i], sizeof(rings[0][i])) == 0);
  }
  std::puts("EIC_DSCP_SQE_PASS read write inline atomic");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-dscp-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(dscp_test)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-I', str(root / 'src/include'),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

macro_compat = r'''
#define MAX_INLINE_DATA 128
#define MAX_SEND_SGE 16
#define MAX_RECV_SGE 4
#define PKT_LIMITE_WRITE 32
#define CID_OFFSET 123
#define QP_OFFSET 7
#define EIC_GDA 1
#define EIC_EP_NUM 8
#define EP_DEVICE_ASSERT(cond) ((void)(cond))
#include "pccl_device/gin/eic/gin_eic_hw.h"
#if MAX_INLINE_DATA != 128 || MAX_SEND_SGE != 16 || MAX_RECV_SGE != 4
#error "application SGE macros were modified"
#endif
#if PKT_LIMITE_WRITE != 32 || CID_OFFSET != 123 || QP_OFFSET != 7
#error "application offset macros were modified"
#endif
#if EIC_GDA != 1 || EIC_EP_NUM != 8
#error "application EIC macros were modified"
#endif
#if PCCLX_EIC_MAX_INLINE_DATA != 96 || PCCLX_EIC_MAX_SEND_SGE != 8
#error "EIC inline/SGE ABI changed"
#endif
#if PCCLX_EIC_CID_OFFSET != 65536 || PCCLX_EIC_EP_NUM != 2
#error "EIC queue ABI changed"
#endif
int main() { return 0; }
'''
with tempfile.TemporaryDirectory(prefix='eic-macro-compat-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(macro_compat)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-I', str(root / 'src/include'),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
    print('EIC_MACRO_COMPAT_PASS application_definitions_preserved')
