#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production EIC transfer splitter, CQ polling, readback, and SQE writers."""

import pathlib
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[2]
header = root / 'src/include/pccl_device/gin/eic/gin_eic.h'
source = header.read_text()

state_fence = source[source.index('PCCL_DEVICE_INLINE void qpStateFence'):
                     source.index('// NIC-visibility fence')]
release_lock = source[source.index('PCCL_DEVICE_INLINE void lockRelease'):
                      source.index('// EIC uses a 128-byte WQEBB')]
wqe_address = source[source.index('// EIC uses a 128-byte WQEBB'):
                     source.index('// Direct zero-stack SQE writers')]
wqe_builders = source[source.index('// Direct zero-stack SQE writers'):
                      source.index('PCCL_DEVICE_INLINE void eicRingDb')]
sq_doorbell = source[source.index('PCCL_DEVICE_INLINE uint64_t eicReadSqFrontier'):
                     source.index('PCCL_DEVICE_INLINE uint8_t eicCqeStatus')]
cq_decoder = source[source.index('PCCL_DEVICE_INLINE uint8_t eicCqeStatus'):
                    source.index('template <bool kGetWait = false>\nPCCL_DEVICE_INLINE void eicFinishGets')]
poll_cq = source[source.index('PCCL_DEVICE_INLINE void eicCommitCqTail'):
                 source.index('PCCL_DEVICE_INLINE void eicQuiet')]
ensure_slots = source[source.index('// Returns false on success, true if a fatal CQE was latched in sink.'):
                      source.index('PCCL_DEVICE_INLINE uint64_t eicGroupMax')]
drain_and_finish = source[source.index('PCCL_DEVICE_INLINE uint64_t eicGroupMax'):
                          source.index('struct Segment {')]
try_reserve = source[source.index('// Try once to reserve `count`'):
                     source.index('PCCL_DEVICE_INLINE void eicAdvanceSqDoorbell')]
routing = source[source.index('struct Segment {'):
                 source.index('PCCL_DEVICE_INLINE pcclxGinEicGPUContext* getContext')]
context_access = source[source.index('PCCL_DEVICE_INLINE pcclxGinEicGPUContext* getContext'):
                        source.index('PCCL_DEVICE_INLINE uint64_t postTransfer')]
readback_state = source[source.index('PCCL_DEVICE_INLINE pcclxGinEicReadback* eicReadbackState'):
                        source.index('template <bool kGetWait = false>\nPCCL_DEVICE_INLINE void eicFinishGets')]
transfer = source[source.index('PCCL_DEVICE_INLINE uint64_t postTransfer'):
                  source.index('struct Request {')]
request_helpers = source[source.index('struct Request {'):
                         source.index('// True-leaf (0 sub-calls')]
put_value = source[source.index('template <typename Coop, typename T>'):
                   source.index('\n}\n', source.index('PCCL_DEVICE_INLINE void postPutValue')) + 3]
trait_start = source.rindex('template <>', 0, source.index('struct pcclGinApi_PutValue<'))
put_value_trait = source[trait_start:source.index('\n};', trait_start) + 3]
flush_start = source.rindex('template <>', 0, source.index('struct pcclGinApi_FlushAsync<'))
wait_start = source.rindex('template <>', 0, source.index('struct pcclGinApi_Wait<'))
request_traits = source[flush_start:source.index('\n};', wait_start) + 3]
assert 'eicPollCqAt(qp, ticket, ctx.abortFlag) == 0' in source

# ---------------------------------------------------------------------------
# 1. VA segment splitting, postTransfer<true/false>, postPutValue (incl.
#    multi-segment boundary), FlushAsync/Wait request encoding.
# ---------------------------------------------------------------------------
prelude = r'''
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdio>
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"
#include "pccl_device/gin/eic/gin_eic_hw.h"

#define PCCL_DEVICE_INLINE inline
#define __device__
#define __noinline__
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
static bool lastSubmitCtaShared;

unsigned long long atomicAdd(unsigned long long* ptr, unsigned long long value) {
  const auto old = *ptr;
  *ptr += value;
  return old;
}
unsigned long long atomicCAS(unsigned long long* ptr, unsigned long long expected,
                             unsigned long long value) {
  const auto old = *ptr;
  if (old == expected) *ptr = value;
  return old;
}
template <typename T> T atomicRead(T* ptr) { return *ptr; }
template <typename T> void storeRelaxed(T* ptr, T val) { *ptr = val; }
void atomicMax(unsigned long long* ptr, unsigned long long value) { if (*ptr < value) *ptr = value; }
template <bool = true>
void eicEnsureSlotsSingle(pcclxGinEicQp*, uint64_t, bool = false) {}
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
void eicSubmitSingle(pcclxGinEicQp* qp, uint64_t base, uint64_t last, bool ring, bool ctaShared = false) {
  assert(base <= last && last + 1 == entries.size());
  if (qp && qp->readyHead) *qp->readyHead = last + 1;
  lastSubmitCtaShared = ctaShared;
  published.push_back(last);
  if (ring) submitted.push_back(last);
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
void eicRingPendingDb(pcclxGinEicQp*, bool = false) {}
uint64_t expectedEnd;
bool polled, finished;
int eicPollCqAt(pcclxGinEicQp*, uint64_t ticket, uint32_t* abortFlag) {
  assert(ticket + 1 == expectedEnd);
  polled = true;
  return *abortFlag ? -1 : 0;
}
template <bool kGetWait = false>
void eicFinishGets(pcclxGinEicQp*, uint64_t end, uint32_t*) {
  assert(polled && end == expectedEnd);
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
  auto run = [&](unsigned peer, uint64_t ready, int fill) {
    qps[peer].readyHead = &ready;
    qps[peer].sinkAddr = reinterpret_cast<uintptr_t>(&sink);
    sink.postedGetEnd = expectedEnd = ready;
    polled = finished = false;
    pcclGinRequest_t req;
    std::memset(&req, fill, sizeof(req));
    pcclGinApi_FlushAsync<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, peer, &req, 0);
    // Engram skips unused all-zero slots before calling wait.
    uint32_t words[4];
    std::memcpy(words, &req, sizeof(words));
    if (words[0] || words[1] || words[2] || words[3])
      pcclGinApi_Wait<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, req, false, nullptr, hggc::relaxed, &abort);
    assert(polled == (ready != 0) && finished == polled);
    assert(words[2] == peer && words[3] == 1);
  };
  for (int fill : {0, 0x5a}) {
    run(0, 1, fill);
    run(0, 2, fill);
    run(1, 1, fill);
    run(0, 0, fill);
  }
  abort = 1;
  uint64_t ready = 8;
  qps[1].readyHead = &ready;
  qps[1].sinkAddr = reinterpret_cast<uintptr_t>(&sink);
  expectedEnd = ready;
  polled = finished = false;
  pcclGinRequest_t req{};
  pcclGinApi_FlushAsync<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, 1, &req, 0);
  pcclGinApi_Wait<PCCLX_NET_DEVICE_GIN_EIC>::call(ctx, req, false, nullptr, hggc::relaxed, &abort);
  assert(polled && !finished);
  puts("EIC_FLUSH_REQUEST_PASS peer_zero first_ticket empty_queue abort");
}

int main() {
  testFlushRequest();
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
  uint64_t reservation = 0, readyHead = 0;
  pcclxGinEicQp qp{};
  pcclxGinEicQpSink sink{};
  sink.version = PCCLX_GIN_EIC_VERSION;
  qp.sinkAddr = reinterpret_cast<uintptr_t>(&sink);
  qp.nwqes = 8;
  qp.resvHead = &reservation;
  qp.readyHead = &readyHead;
  auto ticket = postTransfer(false, &qp, &handle, span - 4, &handle, span - 8, 16, 1,
                             true, {12345, 44, 8}, 5, true);
  assert(ticket == 3 && readyHead == 4 && reservation == 4 && submitted == std::vector<uint64_t>{3});
  assert(entries[0].bytes == 4 && entries[0].lkey == 11 && entries[0].rkey == 31);
  assert(entries[0].local == 1000 + span - 8 && entries[0].remote == 7000 + span - 4);
  assert(entries[1].bytes == 4 && entries[1].lkey == 11 && entries[1].rkey == 32 && entries[1].remote == 8000);
  assert(entries[2].bytes == 8 && entries[2].lkey == 12 && entries[2].rkey == 32 && entries[2].local == 2000);
  assert(entries[3].signal && entries[3].value == 5 && entries[3].remote == 12345 && entries[3].rkey == 44);

  auto reset = [&] {
    reservation = 0;
    readyHead = 0;
    entries.clear();
    submitted.clear();
    published.clear();
  };
  auto assertNoPublication = [&] {
    assert(reservation == 0 && readyHead == 0 && entries.empty() && submitted.empty() && published.empty());
  };
  bool trapped = false;

  reset();
  try {
    (void)postTransfer(false, &qp, &handle, 0, &handle, handle.bytes - 8, 16, 1,
                       false, {}, 0, true);
  } catch (int) { trapped = true; }
  assert(trapped);
  assertNoPublication();

  reset();
  trapped = false;
  try {
    (void)postTransfer(false, &qp, &handle, handle.bytes - 8, &handle, 0, 16, 1,
                       false, {}, 0, true);
  } catch (int) { trapped = true; }
  assert(trapped);
  assertNoPublication();

  reset();
  trapped = false;
  try {
    (void)postTransfer(false, &qp, &handle, SIZE_MAX - 3, &handle, 0, 8, 1,
                       false, {}, 0, true);
  } catch (int) { trapped = true; }
  assert(trapped);
  assertNoPublication();

  reset();
  ticket = postTransfer(false, &qp, &handle, handle.bytes - 8, &handle, handle.bytes - 8,
                        8, 1, false, {}, 0, true);
  assert(ticket == 0 && readyHead == 1 && entries.size() == 1 && entries[0].bytes == 8);
  assert(entries[0].local == 3000 + 5 && entries[0].remote == 9000 + 5);
  assert(entries[0].lkey == 13 && entries[0].rkey == 33);
  assert(published == std::vector<uint64_t>{0});
  assert(submitted == std::vector<uint64_t>{0});

  reset();
  trapped = false;
  try {
    runPutValue(&qp, &handle, handle.bytes - 4, 1, 0x1122334455667788ULL, false);
  } catch (int) { trapped = true; }
  assert(trapped);
  assertNoPublication();

  reset();
  runPutValue(&qp, &handle, handle.bytes - 8, 1, 0x1122334455667788ULL, false);
  assert(entries.size() == 1 && entries[0].bytes == 8 && readyHead == 1);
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
        assert(reservation == 3 && readyHead == 3 && entries.size() == 3 && lastSubmitCtaShared == cta);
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
    runPutValue(&qp, &handle, span - 4, 1, sample, true, cta, 0, pcclGinSignalAdd, 1);
    assertNoPublication();
  }

  puts("EIC_VA_SEGMENTS_PASS asymmetric_boundaries local_and_peer_keys tail signal_once range_preflight exact_window_end put_value");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-va-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(prelude + put_value_types + 'namespace pcclx { namespace gin { namespace eic {\n'
                    + try_reserve + routing + context_access + transfer + put_value + '\n}}}\n'
                    + put_value_trait + put_value_caller + wait_mocks + request_helpers + request_traits + tests)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-Wno-unknown-pragmas',
                    '-I', str(root / 'src/include'), str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

# ---------------------------------------------------------------------------
# 2. Host MR registration rollback (unchanged).
# ---------------------------------------------------------------------------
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
  auto* memory = allocation.data() + 1;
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

# ---------------------------------------------------------------------------
# 3. Doorbell, spinlock, submission, and pending DB tests.
# ---------------------------------------------------------------------------
device_atomics = r'''
namespace hggc {
enum thread_scope { thread_scope_system, thread_scope_device };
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
#define __device__
#define __noinline__
static bool mmioNeedsFence = false;
static void (*onBusy)() = nullptr;
static std::vector<uint64_t> rings;
int blockFences = 0;
int deviceFences = 0;
void __threadfence_block() { ++blockFences; }
void __threadfence() { ++deviceFences; mmioNeedsFence = false; }
void atomicExch(int* ptr, int value) { assert(!mmioNeedsFence); *ptr = value; }
void membar() { __threadfence(); }
template <typename T> T atomicRead(T* ptr) { return *ptr; }
template <typename T> void storeRelaxed(T* ptr, T val) { *ptr = val; }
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
  unsigned long long old = *ptr;
  if (value > old) *ptr = value;
  return old;
}
void eicRingDb(pcclxGinEicQp*, uint64_t next) { rings.push_back(next); mmioNeedsFence = true; }
'''
doorbell_tests = r'''
int main() {
  uint64_t ready = 0, producer = 0;
  int lock = 0;
  pcclxGinEicQp qp{};
  pcclxGinEicQpSink sink{};
  qp.readyHead = &ready;
  qp.prodIdx = &producer;
  qp.postLock = &lock;
  qp.sinkAddr = reinterpret_cast<uintptr_t>(&sink);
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
  eicTryRingPendingDb(&qp, true);
  // CTA scope for software acquisition, device scope after MMIO.
  assert(blockFences == 1 && deviceFences == 1 && producer == 7 && lock == 0);
  ready = 8;
  blockFences = deviceFences = 0;
  eicTryRingPendingDb(&qp, false);
  assert(blockFences == 0 && deviceFences == 2 && producer == 8 && lock == 0);

  // Contended postLock retries via eicWithSpinLock until released.
  ready = 12;
  lock = 1;
  static int attempts = 0;
  static int* lockRef = &lock;
  onBusy = [] {
    if (++attempts == 2) *lockRef = 0;
  };
  eicRingSqDbSingle(&qp, 12, false);
  assert(attempts == 2 && lock == 0 && producer == 12 && rings.back() == 12);
  onBusy = nullptr;

  // Deferred suffix stays unpublished to NIC until an explicit submit or ringPendingDb.
  const size_t before = rings.size();
  eicSubmitSingle(&qp, 12, 13, false, false);
  assert(ready == 14 && producer == 12 && rings.size() == before);
  eicSubmitSingle(&qp, 14, 14, true, false);
  assert(ready == 15 && producer == 15 && rings.size() == before + 1 && rings.back() == 15);
  eicSubmitSingle(&qp, 15, 16, false, true);
  assert(ready == 17 && producer == 15 && rings.size() == before + 1);
  eicRingPendingDb(&qp, true);
  assert(producer == 17 && rings.size() == before + 2 && rings.back() == 17 && lock == 0);
  puts("EIC_QP_DOORBELL_PASS spinlock_retry deferred_suffix cta_scope");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-credit-doorbell-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(doorbell_prelude + state_fence + release_lock + sq_doorbell + doorbell_tests)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-Wno-unknown-pragmas',
                    '-I', str(root / 'src/include'), str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

# ---------------------------------------------------------------------------
# 4. CQ polling, OOO scanning, gaps, 16-bit wrap, fatal CQE diagnostics,
#    postLock contention, credit batching (8/64), and abort handling.
# ---------------------------------------------------------------------------
poll_prelude = r'''
#include <cassert>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>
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
int mmioRounds = 0;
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
uint32_t abortAfter = 0;
namespace pccl { namespace utility {
bool testAbort(uint32_t* abortFlag, uint32_t& steps) {
  assert(++steps < 64);  // A missed trap must not leave the host test spinning.
  return (abortFlag && *abortFlag) || (abortAfter && steps >= abortAfter);
}
}}
template <typename T> T atomicRead(T* ptr) { return *ptr; }
template <typename T> void storeRelaxed(T* ptr, T val) { *ptr = val; }
int atomicCAS(int* ptr, int expected, int value) {
  int old = *ptr;
  if (old == expected) *ptr = value;
  return old;
}
unsigned long long atomicMax(unsigned long long* ptr, unsigned long long value) {
  unsigned long long old = *ptr;
  if (value > old) *ptr = value;
  return old;
}
void qpStateFence(bool = false) {}
void membar() {}
int systemFences = 0;
void __threadfence_system() { systemFences++; }
void (*onPollHook)() = nullptr;
void lockRelease(int* lock, bool = false) {
  *lock = 0;
  if (onPollHook) onPollHook();
}
int refreshes = 0, notifications = 0, delayedScans = 0;
uint64_t deferredReady = 0;
bool delayedCredit = false;
void eicTryRingPendingDb(pcclxGinEicQp* qp, bool = false) {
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
#define eicCqeReadyAt decodeRingCqeAt
#define eicCqeReady decodeRingCqe
''' + cq_decoder + r'''
#undef eicCqeReady
#undef eicCqeReadyAt
#undef printf
int eicCqeReadyAt(pcclxGinEicQp* qp, fic2_soe_hw_cqe* cqCqe, uint32_t ncqes,
                  uint64_t ticket, bool& misplaced) {
  if (cqCqe) return decodeRingCqeAt(qp, cqCqe, ncqes, ticket, misplaced);
  if (!readyCqe) return 0;
  assert(++readyReads <= 4);
  if (readyReads == 4) *qp->postLock = 0;
  return 1;
}
int eicCqeReady(pcclxGinEicQp* qp, uint64_t ticket, bool& misplaced) {
  return eicCqeReadyAt(qp, static_cast<fic2_soe_hw_cqe*>(qp->cqCqe), qp->ncqes, ticket, misplaced);
}
uint64_t lastDb = 0;
void eicUpdateCqDb(pcclxGinEicQp* qp, uint64_t tail) {
  assert(*qp->postLock && *qp->pollLock);
  lastDb = tail;
  ++mmioRounds;
}
'''
poll_tests = r'''
// Run both production credit pollers (eicEnsureSlotsSlow and eicPollCreditTrueLeaf)
// directly without any synthetic wrapper loop.
enum CreditPoller { kWaitPoller, kEnsureSlowPoller, kCreditTrueLeafPoller };

template <bool ctaShared>
void testCreditBatch() {
  constexpr uint64_t first = 65534; // Cross both physical ring and 16-bit req_id wrap.
  constexpr unsigned batchLimit = ctaShared ? 8 : 64;
  constexpr unsigned cqSlots = 256;
  fic2_soe_hw_cqe cq[cqSlots];
  fic2_soe_hw_sqe sq[cqSlots / 2]{};
  uint64_t completed, tail, submitted;
  int pollLock = 0, postLock = 0;
  auto qp = makeQp(&pollLock, &completed, &tail, cq, cqSlots, &postLock, &submitted);
  qp.sqWqe = sq;
  pcclxGinEicGetSlot slots[cqSlots / 2]{};
  pcclxGinEicReadTarget pending[4]{};
  pcclxGinEicReadback rb{};
  auto reset = [&]() {
    onPollHook = nullptr;
    memset(slots, 0, sizeof(slots));
    memset(pending, 0, sizeof(pending));
    rb = {};
    rb.slots = slots;
    rb.pending = pending;
    rb.capacity = 4;
    pollSink = {};
    pollSink.version = PCCLX_GIN_EIC_VERSION;
    pollSink.readback = &rb;
    pollLock = postLock = 0;
    fatalDiagnostic[0] = '\0';
    memset(cq, 0xff, sizeof(cq));
    completed = first;
    tail = lastDb = first * PCCLX_EIC_EP_NUM;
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
  auto runProductionPoller = [&](uint64_t target, CreditPoller mode) {
    if (mode == kWaitPoller) {
      const int r = eicPollCqAtSingle(&qp, target, nullptr, ctaShared);
      if (r == -2) eicReportFatalCqe(&qp, target);
      assert(r == 0);
    } else if (mode == kEnsureSlowPoller) {
      if (eicEnsureSlotsSlow(&qp, target, ctaShared)) eicReportFatalCqe(&qp, target);
    } else {
      if (eicPollCreditTrueLeaf(&qp, target, ctaShared)) eicReportFatalCqe(&qp, target);
    }
  };
  auto expect = [&](unsigned count, CreditPoller mode) {
    int before = systemFences;
    int beforeMmio = mmioRounds;
    runProductionPoller(first, mode);
    assert(completed == first + count && tail == completed * PCCLX_EIC_EP_NUM);
    // Single system fence when this thread itself commits the target batch.
    assert(systemFences == before + 1);
    assert(mmioRounds == beforeMmio + 1); // Entire batch retired with 1 CQ doorbell MMIO.
    assert(eicPollCqAtSingle(&qp, completed - 1, nullptr, ctaShared) == 0 &&
           systemFences == before + 2);
    assert(fatalDiagnostic[0] == '\0');
    assert(!pollLock && !postLock);
  };
  auto expectFatalAtSlot = [&](uint64_t target, uint64_t cqIndex, uint16_t badReqId,
                               uint8_t opcode, uint8_t status, const char* reason,
                               uint32_t* abortFlag, CreditPoller mode) {
    try {
      if (mode == kWaitPoller) {
        const int r = eicPollCqAtSingle(&qp, target, abortFlag, ctaShared);
        if (r == -2) eicReportFatalCqe(&qp, target);
      } else if (mode == kEnsureSlowPoller) {
        if (eicEnsureSlotsSlow(&qp, target, ctaShared)) eicReportFatalCqe(&qp, target);
      } else {
        if (eicPollCreditTrueLeaf(&qp, target, ctaShared)) eicReportFatalCqe(&qp, target);
      }
      assert(false && "failed CQE returned");
    } catch (const FatalCqeTrap&) {
      char expected[sizeof(fatalDiagnostic)];
#ifdef PCCLX_DEVICE_GIN_EIC_ENABLE_DEBUG
      std::snprintf(expected, sizeof(expected),
                    "GIN/EIC fatal CQE: qpn=0x123 cqn=0x456 cq_index=%llu ep=%u req_id=%u opcode=0x%02x status=0x%02x target=%llu reason=%s\n",
                    static_cast<unsigned long long>(cqIndex),
                    static_cast<unsigned>(cqIndex & (PCCLX_EIC_EP_NUM - 1u)),
                    unsigned(badReqId), unsigned(opcode), unsigned(status),
                    static_cast<unsigned long long>(target), reason);
#else
      (void)reason;
      std::snprintf(expected, sizeof(expected),
                    "GIN/EIC fatal CQE: qpn=0x123 cqn=0x456 cq_index=%llu ep=%u req_id=%u opcode=0x%02x status=0x%02x target=%llu\n",
                    static_cast<unsigned long long>(cqIndex),
                    static_cast<unsigned>(cqIndex & (PCCLX_EIC_EP_NUM - 1u)),
                    unsigned(badReqId), unsigned(opcode), unsigned(status),
                    static_cast<unsigned long long>(target));
#endif
      assert(std::strcmp(expected, fatalDiagnostic) == 0);
      assert(completed == first && tail == first * PCCLX_EIC_EP_NUM);
      assert(!pollLock && !postLock);
    }
  };
  auto expectFatal = [&](uint64_t target, uint64_t badTicket, uint8_t status, const char* reason,
                         uint32_t* abortFlag, CreditPoller mode, unsigned ep = 0) {
    const auto cqIndex = badTicket * PCCLX_EIC_EP_NUM + ep;
    auto& bad = cq[cqIndex % cqSlots];
    bad.raw = status;
    expectFatalAtSlot(target, cqIndex, uint16_t(badTicket), bad.opcode, status, reason, abortFlag, mode);
  };
  for (CreditPoller mode : {kEnsureSlowPoller, kCreditTrueLeafPoller}) {
    reset();
    expect(batchLimit, mode);
    reset();
    expectFatal(first, first + batchLimit - 1, 0x40, "send MR local protection error", nullptr, mode);
    reset();
    submitted = first + 3;
    expect(3, mode);
    reset();
    auto& third = cq[((first + 2) * PCCLX_EIC_EP_NUM) % qp.ncqes];
    reinterpret_cast<uint8_t*>(&third)[4] ^= 1;
    expect(2, mode);
  }
  reset();
  expect(1, kWaitPoller);

  uint32_t noAbort = 0;
  reset();
  cq[((first + 2) * PCCLX_EIC_EP_NUM) % qp.ncqes].own = 0xff;
  expectFatal(first + 2, first + 1, 0x02, "remote access error (NAK 0x62)", &noAbort, kWaitPoller);
  reset();
  expectFatal(first + 2, first + 2, 0xfe, "unknown EIC CQE status", &noAbort, kWaitPoller);
  reset();
  expectFatal(first + 2, first, 0x40, "send MR local protection error", &noAbort, kWaitPoller, 1);
  reset();
  expectFatal(first + 2, first + 1, 0x02, "remote access error (NAK 0x62)", &noAbort, kWaitPoller, 1);
  for (unsigned ep = 0; ep < 2; ++ep) {
    reset();
    cq[(first * 2 + (ep ^ 1)) % cqSlots].own = 0xff;
    expectFatal(first, first, 0x40, "send MR local protection error", &noAbort, kWaitPoller, ep);
    reset();
    cq[first * 2 % cqSlots].own = 0xff;
    expectFatal(first + 1, first + 1, 0x02, "remote access error (NAK 0x62)", &noAbort, kWaitPoller, ep);
  }

  // Abortable partial GET/PUT/atomic gap tests run on eicPollCqAtSingle (the abortable poller),
  // while non-abort gap resolution runs directly through eicEnsureSlotsSlow and eicPollCreditTrueLeaf.
  static fic2_soe_hw_cqe* delayedSlot = nullptr;
  static fic2_soe_hw_cqe delayedVal{};
  static int delayedCountdown = 0;
  auto releaseDelayed = [] {
    if (delayedSlot && delayedCountdown > 0 && --delayedCountdown == 0) {
      *delayedSlot = delayedVal;
      delayedSlot = nullptr;
    }
  };
  auto gapWaitAbort = [&](unsigned opcode, unsigned ep, bool wrongId) {
    reset();
    pollSink.postedGetEnd = first + 2;
    slots[first % qp.nwqes].end = first + 1;
    slots[first % qp.nwqes].target = 1;
    slots[first % qp.nwqes].rkey = 77;
    submitted = first + 3;
    auto* pair = &cq[((first + 1) * PCCLX_EIC_EP_NUM) % cqSlots];
    pair[0].opcode = pair[1].opcode = opcode;
    const auto original = pair[ep];
    if (wrongId) reinterpret_cast<uint8_t*>(&pair[ep])[5] ^= 1;
    else pair[ep].own ^= 1;
    abortAfter = 3;
    assert(eicPollCqAtSingle(&qp, first + 2, &noAbort, ctaShared) == -1);
    abortAfter = 0;
    assert(completed == first + 1 && rb.last == completed);
    assert(tail == lastDb && tail == completed * PCCLX_EIC_EP_NUM && !pollLock && !postLock);
    pair[ep] = original;
    assert(eicPollCqAtSingle(&qp, first + 2, &noAbort, ctaShared) == 0);
    assert(completed == first + 3);
    assert(tail == lastDb && tail == completed * PCCLX_EIC_EP_NUM && !pollLock && !postLock);
  };
  auto gapCredit = [&](unsigned opcode, unsigned ep, bool wrongId, CreditPoller mode) {
    reset();
    pollSink.postedGetEnd = first + 2;
    slots[first % qp.nwqes].end = first + 1;
    slots[first % qp.nwqes].target = 1;
    slots[first % qp.nwqes].rkey = 77;
    submitted = first + 3;
    auto* pair = &cq[((first + 1) * PCCLX_EIC_EP_NUM) % cqSlots];
    pair[0].opcode = pair[1].opcode = opcode;
    delayedVal = pair[ep];
    delayedSlot = &pair[ep];
    delayedCountdown = 4;
    onPollHook = releaseDelayed;
    if (wrongId) reinterpret_cast<uint8_t*>(&pair[ep])[5] ^= 1;
    else pair[ep].own ^= 1;
    runProductionPoller(first + 2, mode);
    onPollHook = nullptr;
    assert(delayedSlot == nullptr && completed == first + 3 && rb.last == first + 1);
    assert(tail == lastDb && tail == completed * PCCLX_EIC_EP_NUM && !pollLock && !postLock);
  };
  for (unsigned ep = 0; ep < 2; ++ep) {
    for (unsigned wrongId = 0; wrongId < 2; ++wrongId) {
      gapWaitAbort(FIC2_SOE_WC_READ, ep, wrongId);
      gapWaitAbort(FIC2_SOE_WC_WRITE, ep, wrongId);
      gapCredit(FIC2_SOE_WC_READ, ep, wrongId, kEnsureSlowPoller);
      gapCredit(FIC2_SOE_WC_NOFETCH_ADD, ep, wrongId, kCreditTrueLeafPoller);
    }
  }

  auto at = [&](unsigned pos, unsigned ep) -> fic2_soe_hw_cqe& {
    return cq[((first + pos) * 2 + ep) % cqSlots];
  };
  // An older request behind a far-ahead still-empty physical pair.
  reset();
  submitted = first + 9;
  for (unsigned ep = 0; ep < 2; ++ep) {
    at(0, ep).own = 0xff;
    at(0, ep).req_id = uint16_t(first + 8);
    at(8, ep).req_id = uint16_t(first);
  }
  assert(eicPollCqAtSingle(&qp, first, &noAbort, ctaShared) == 0);
  assert(completed == first + 1 && tail == first * 2 && !pollLock && !postLock);
  for (unsigned ep = 0; ep < 2; ++ep) at(0, ep).own = uint8_t(1 ^ ((first * 2 / cqSlots) & 1));
  assert(eicPollCqAtSingle(&qp, first + 8, &noAbort, ctaShared) == 0);
  assert(completed == submitted && tail == submitted * 2);

  // Physical order 1,0,2 across 16-bit wrap: wait completes behind hole; both production
  // credit pollers wait until the physical CQ pair completes and return all credits.
  for (CreditPoller mode : {kEnsureSlowPoller, kCreditTrueLeafPoller}) {
    reset();
    submitted = first + 3;
    for (unsigned ep = 0; ep < 2; ++ep) {
      at(0, ep).req_id = uint16_t(first + 1);
      at(1, ep).req_id = uint16_t(first);
    }
    const auto savedSlot = at(0, 1);
    at(0, 1).own = 0xff;
    assert(eicPollCqAtSingle(&qp, first, &noAbort, ctaShared) == 0);
    assert(completed == first + 1 && tail == first * 2);
    // Fill missing physical CQE after 2 poll spins so both production credit pollers
    // genuinely wait on the OOO hole until the physical CQ pair completes, with only
    // 1 system fence (no redundant trailing fence when this thread committed CQ tail).
    delayedVal = savedSlot;
    delayedSlot = &at(0, 1);
    delayedCountdown = 2;
    onPollHook = releaseDelayed;
    const int fBefore = systemFences;
    runProductionPoller(first, mode);
    onPollHook = nullptr;
    assert(delayedSlot == nullptr && completed == submitted && tail == submitted * 2 && !pollLock && !postLock);
    assert(systemFences == fBefore + 1);
  }

  // Independent endpoint permutations: return leading CQ pair before oldest WQE
  // finishes, overwrite returned pair with error status, verify never re-read.
  reset();
  submitted = first + 3;
  for (unsigned i = 0; i < 3; ++i) {
    at(i, 0).req_id = uint16_t(first + ((i + 1) % 3));
    at(i, 1).req_id = uint16_t(first + ((i + 2) % 3));
  }
  const auto saved = at(1, 1).own;
  at(1, 1).own = 0xff;
  abortAfter = 4;
  assert(eicPollCqAtSingle(&qp, first + 2, &noAbort, ctaShared) == -1);
  abortAfter = 0;
  assert(tail == (first + 1) * 2 && completed == first);
  at(0, 0).raw = at(0, 1).raw = 0x40; // Must never read this returned pair again.
  at(1, 1).own = saved;
  assert(eicPollCqAtSingle(&qp, first + 2, &noAbort, ctaShared) == 0);
  assert(completed == submitted && tail == submitted * 2);
  for (const auto& slot : slots) assert(!slot.doneMask && !slot.seenMask);

  // OOO physical pair order [1, 0, 2]: req0 has EP1 error (0x02) and req2 has EP0 error (0x40).
  // wait(req0) must scan in physical pair order and report req0's EP1 error (not req2's EP0 error).
  reset();
  submitted = first + 3;
  for (unsigned ep = 0; ep < 2; ++ep) {
    at(0, ep).req_id = uint16_t(first + 1);
    at(1, ep).req_id = uint16_t(first + 0);
    at(2, ep).req_id = uint16_t(first + 2);
  }
  at(1, 1).raw = 0x02;
  at(2, 0).raw = 0x40;
  expectFatalAtSlot(first, (first + 1) * PCCLX_EIC_EP_NUM + 1, uint16_t(first),
                    at(1, 1).opcode, 0x02, "remote access error (NAK 0x62)", &noAbort, kWaitPoller);
  // Once latched, a concurrent poller exits immediately with the same fatal record without overwriting it.
  assert(eicPollCqAtSingle(&qp, first + 2, &noAbort, ctaShared) == -2);
  assert(eicEnsureSlotsSlow(&qp, first + 2, ctaShared));
  assert(eicPollCreditTrueLeaf(&qp, first + 2, ctaShared));

  // OOO [1, 0, 2] early-stop: when req0 succeeds on both EPs and req2 has EP0 error (0x40),
  // wait(req0) stops as soon as the SQ/CQ prefix [first, first+1) is satisfied without touching req2.
  reset();
  submitted = first + 3;
  for (unsigned ep = 0; ep < 2; ++ep) {
    at(0, ep).req_id = uint16_t(first + 1);
    at(1, ep).req_id = uint16_t(first + 0);
    at(2, ep).req_id = uint16_t(first + 2);
  }
  at(2, 0).raw = 0x40;
  assert(eicPollCqAtSingle(&qp, first, &noAbort, ctaShared) == 0);
  assert(completed == first + 1 && tail == (first + 2) * PCCLX_EIC_EP_NUM && !pollLock && !postLock);
  assert(fatalDiagnostic[0] == '\0');
  // Waiting on req2 then reports req2's EP0 error with target = first + 2.
  try {
    const int r = eicPollCqAtSingle(&qp, first + 2, &noAbort, ctaShared);
    assert(r == -2);
    eicReportFatalCqe(&qp, first + 2);
  } catch (const FatalCqeTrap&) {
    char expected[sizeof(fatalDiagnostic)];
    const uint64_t badCqIdx = (first + 2) * PCCLX_EIC_EP_NUM;
#ifdef PCCLX_DEVICE_GIN_EIC_ENABLE_DEBUG
    std::snprintf(expected, sizeof(expected),
                  "GIN/EIC fatal CQE: qpn=0x123 cqn=0x456 cq_index=%llu ep=0 req_id=%u opcode=0x%02x status=0x40 target=%llu reason=send MR local protection error\n",
                  static_cast<unsigned long long>(badCqIdx), unsigned(uint16_t(first + 2)),
                  unsigned(at(2, 0).opcode), static_cast<unsigned long long>(first + 2));
#else
    std::snprintf(expected, sizeof(expected),
                  "GIN/EIC fatal CQE: qpn=0x123 cqn=0x456 cq_index=%llu ep=0 req_id=%u opcode=0x%02x status=0x40 target=%llu\n",
                  static_cast<unsigned long long>(badCqIdx), unsigned(uint16_t(first + 2)),
                  unsigned(at(2, 0).opcode), static_cast<unsigned long long>(first + 2));
#endif
    assert(std::strcmp(expected, fatalDiagnostic) == 0);
    assert(!pollLock && !postLock);
  }

  // Directly exercise production eicTryCreditFastLeaf & eicEnsureSlotsSingle:
  // steady-state fast path, peer-completed fence, fatal CQE, and fallback conditions.
  reset();
  {
    const int f0 = systemFences, m0 = mmioRounds;
    eicEnsureSlotsSingle(&qp, first + qp.nwqes, ctaShared);
    assert(completed == first + batchLimit && tail == completed * PCCLX_EIC_EP_NUM);
    assert(systemFences == f0 + 1 && mmioRounds == m0 + 1 && !pollLock && !postLock);
    // Peer already completed target -> fast leaf returns 0 with a single peer system fence.
    const int f1 = systemFences, m1 = mmioRounds;
    assert(eicTryCreditFastLeaf(&qp, first, ctaShared) == 0);
    assert(systemFences == f1 + 1 && mmioRounds == m1 && !pollLock && !postLock);
  }
  // Fallback checks (must leave locks unlocked and return 1):
  reset();
  submitted = first;  // prodIdx <= target
  assert(eicTryCreditFastLeaf(&qp, first, ctaShared) == 1 && !pollLock && !postLock);
  reset();
  pollSink.postedGetEnd = first + 1;  // pending GET -> defer to slow poller
  assert(eicTryCreditFastLeaf(&qp, first, ctaShared) == 1 && !pollLock && !postLock);
  reset();
  pollSink.trackedEnd = first + 1;  // tracked OOO state -> defer to slow poller
  assert(eicTryCreditFastLeaf(&qp, first, ctaShared) == 1 && !pollLock && !postLock);
  reset();
  postLock = 1;  // contended postLock -> defer to slow poller
  assert(eicTryCreditFastLeaf(&qp, first, ctaShared) == 1 && !pollLock && postLock == 1);
  // Fatal CQE caught directly by eicTryCreditFastLeaf + reported via eicEnsureSlotsSingle:
  for (unsigned ep = 0; ep < 2; ++ep) {
    reset();
    const uint64_t badTicket = first + 2;
    const uint64_t badCqIdx = badTicket * PCCLX_EIC_EP_NUM + ep;
    cq[badCqIdx % cqSlots].raw = 0x40;
    try {
      eicEnsureSlotsSingle(&qp, first + qp.nwqes, ctaShared);
      assert(false && "fast leaf missed fatal CQE");
    } catch (const FatalCqeTrap&) {
      char expected[sizeof(fatalDiagnostic)];
#ifdef PCCLX_DEVICE_GIN_EIC_ENABLE_DEBUG
      std::snprintf(expected, sizeof(expected),
                    "GIN/EIC fatal CQE: qpn=0x123 cqn=0x456 cq_index=%llu ep=%u req_id=%u opcode=0x%02x status=0x40 target=%llu reason=send MR local protection error\n",
                    static_cast<unsigned long long>(badCqIdx), ep, unsigned(uint16_t(badTicket)),
                    unsigned(cq[badCqIdx % cqSlots].opcode), static_cast<unsigned long long>(first));
#else
      std::snprintf(expected, sizeof(expected),
                    "GIN/EIC fatal CQE: qpn=0x123 cqn=0x456 cq_index=%llu ep=%u req_id=%u opcode=0x%02x status=0x40 target=%llu\n",
                    static_cast<unsigned long long>(badCqIdx), ep, unsigned(uint16_t(badTicket)),
                    unsigned(cq[badCqIdx % cqSlots].opcode), static_cast<unsigned long long>(first));
#endif
      assert(std::strcmp(expected, fatalDiagnostic) == 0);
      assert(completed == first && tail == first * PCCLX_EIC_EP_NUM && !pollLock && !postLock);
    }
  }
}

void testOooPackedPrefixCursor() {
  // 1. Swapped first two pairs in a 2047-pair batch: verify packed upper-16
  //    prefix cursor advances monotonically across calls (O(N), no rescans)
  //    and full eicPollCqAtSingle drains and clears every mask cleanly.
  {
    constexpr uint32_t kNwqes = 2048;
    constexpr uint32_t kNcqes = kNwqes * PCCLX_EIC_EP_NUM;
    constexpr uint32_t kPairs = kNwqes - 1;
    std::vector<fic2_soe_hw_cqe> cq(kNcqes);
    std::vector<pcclxGinEicGetSlot> slots(kNwqes);
    pcclxGinEicQpSink sink{};
    pcclxGinEicReadback rb{};
    rb.slots = slots.data();
    sink.version = PCCLX_GIN_EIC_VERSION; sink.readback = &rb;

    int pollLock = 0, postLock = 0;
    uint64_t completed = 0, tail = 0, submitted = 0;
    pcclxGinEicQp qp{};
    qp.qpn = 0x123;
    qp.cqn = 0x456;
    qp.cqCqe = cq.data();
    qp.ncqes = kNcqes;
    qp.nwqes = kNwqes;
    qp.consIdx = &completed;
    qp.cqTail = &tail;
    qp.prodIdx = &submitted;
    qp.pollLock = &pollLock;
    qp.postLock = &postLock;
    qp.sinkAddr = reinterpret_cast<uintptr_t>(&sink);

    auto setupSwapped = [&](uint64_t first) {
      std::memset(cq.data(), 0xff, cq.size() * sizeof(fic2_soe_hw_cqe));
      std::memset(slots.data(), 0, slots.size() * sizeof(pcclxGinEicGetSlot));
      sink = pcclxGinEicQpSink{};
      sink.version = PCCLX_GIN_EIC_VERSION; sink.readback = &rb;
      pollLock = postLock = 0;
      completed = first;
      tail = first * PCCLX_EIC_EP_NUM;
      submitted = first + kPairs;
      for (uint32_t i = 0; i < kPairs; ++i) {
        const uint64_t pos = (first + i) * PCCLX_EIC_EP_NUM;
        const uint64_t req = (i == 0) ? (first + 1) : (i == 1 ? first : first + i);
        for (unsigned ep = 0; ep < 2; ++ep) {
          auto& c = cq[(pos + ep) % kNcqes];
          c.raw = 0;
          auto* raw = reinterpret_cast<uint8_t*>(&c);
          raw[4] = static_cast<uint8_t>(req);
          raw[5] = static_cast<uint8_t>(req >> 8);
          c.opcode = FIC2_SOE_WC_WRITE;
          c.own = static_cast<uint8_t>(1 ^ (((pos + ep) / kNcqes) & 1));
        }
      }
    };

    const uint64_t first = 65530;
    setupSwapped(first);
    uint32_t slotState = 0;
    uint32_t prevVerified = 0;
    uint32_t seenSlots = 0;
    while ((slotState = eicFindOooReadySlotBody(&qp, slotState, first + kPairs)) != UINT32_MAX) {
      const uint32_t verified = slotState >> 16;
      const uint32_t slotOff = slotState & 0xffffu;
      assert(verified >= prevVerified);
      assert(slotOff == seenSlots);
      if (slotOff < 4) assert(verified == 0);
      else assert(verified == (slotOff >> 1));
      prevVerified = verified;
      const uint32_t reqId = eicReadOooReqBody(&qp, slotOff);
      assert(reqId != UINT32_MAX);
      eicMarkOooReqBody(&qp, slotOff, reqId);
      ++slotState;
      ++seenSlots;
    }
    assert(seenSlots == kPairs * PCCLX_EIC_EP_NUM);
    assert(prevVerified == kPairs - 1);

    setupSwapped(first);
    uint32_t noAbort = 0;
    assert(eicPollCqAtSingle(&qp, first + kPairs - 1, &noAbort, false) == 0);
    assert(completed == first + kPairs && tail == (first + kPairs) * PCCLX_EIC_EP_NUM);
    assert(!pollLock && !postLock);
    for (const auto& s : slots) assert(s.doneMask == 0 && s.seenMask == 0);
  }

  // 2. Asymmetric begin != head (both begin < head and head < begin) combined
  //    with concurrent prodIdx growth mid-round: verify no entry is skipped.
  for (int mode = 0; mode < 2; ++mode) {
    constexpr uint32_t kNwqes = 32;
    constexpr uint32_t kNcqes = kNwqes * PCCLX_EIC_EP_NUM;
    std::vector<fic2_soe_hw_cqe> cq(kNcqes);
    std::vector<pcclxGinEicGetSlot> slots(kNwqes);
    std::memset(cq.data(), 0xff, cq.size() * sizeof(fic2_soe_hw_cqe));
    pcclxGinEicQpSink sink{};
    pcclxGinEicReadback rb{};
    rb.slots = slots.data();
    sink.version = PCCLX_GIN_EIC_VERSION; sink.readback = &rb;

    int pollLock = 0, postLock = 0;
    uint64_t completed = (mode == 0) ? 10 : 12;
    uint64_t head = (mode == 0) ? 12 : 10;
    uint64_t tail = head * PCCLX_EIC_EP_NUM;
    uint64_t submitted = 15;
    pcclxGinEicQp qp{};
    qp.cqCqe = cq.data();
    qp.ncqes = kNcqes;
    qp.nwqes = kNwqes;
    qp.consIdx = &completed;
    qp.cqTail = &tail;
    qp.prodIdx = &submitted;
    qp.pollLock = &pollLock;
    qp.postLock = &postLock;
    qp.sinkAddr = reinterpret_cast<uintptr_t>(&sink);

    for (uint64_t i = completed; i < 14; ++i) slots[i & (kNwqes - 1)].doneMask = 3;
    for (uint64_t i = head; i < 14; ++i) slots[i & (kNwqes - 1)].seenMask = 3;
    auto armPair = [&](uint64_t pairIdx, uint64_t req) {
      for (unsigned ep = 0; ep < 2; ++ep) {
        const uint64_t pos = pairIdx * PCCLX_EIC_EP_NUM + ep;
        auto& c = cq[pos % kNcqes];
        c.raw = 0;
        auto* raw = reinterpret_cast<uint8_t*>(&c);
        raw[4] = static_cast<uint8_t>(req);
        raw[5] = static_cast<uint8_t>(req >> 8);
        c.opcode = FIC2_SOE_WC_WRITE;
        c.own = static_cast<uint8_t>(1 ^ ((pos / kNcqes) & 1));
      }
    };
    armPair(14, 14);
    armPair(15, 15);

    // At submitted=15 (limit=15, base=10), [10,14) is verified -> verified=4.
    uint32_t st = eicFindOooReadySlotBody(&qp, 0, 20);
    assert((st >> 16) == 4u && (st & 0xffffu) == static_cast<uint32_t>((14 - head) * 2));
    eicMarkOooReqBody(&qp, st & 0xffffu, 14);
    ++st;
    st = eicFindOooReadySlotBody(&qp, st, 20);
    assert((st >> 16) == 4u && (st & 0xffffu) == static_cast<uint32_t>((14 - head) * 2 + 1));
    eicMarkOooReqBody(&qp, st & 0xffffu, 14);
    ++st;
    // Grow prodIdx concurrently from 15 -> 16 before the next call.
    submitted = 16;
    st = eicFindOooReadySlotBody(&qp, st, 20);
    // Must advance verified to 5 (index 14 verified) and NOT skip index 15.
    assert((st >> 16) == 5u && (st & 0xffffu) == static_cast<uint32_t>((15 - head) * 2));
    eicMarkOooReqBody(&qp, st & 0xffffu, 15);
    ++st;
    st = eicFindOooReadySlotBody(&qp, st, 20);
    assert((st >> 16) == 5u && (st & 0xffffu) == static_cast<uint32_t>((15 - head) * 2 + 1));
    eicMarkOooReqBody(&qp, st & 0xffffu, 15);
    ++st;
    assert(eicFindOooReadySlotBody(&qp, st, 20) == UINT32_MAX);
  }

  // 3. Max queue depth boundary (nwqes=32768, ncqes=65536, capacity=32767):
  //    verify packing at slotOff=65532/65533 and ++slotState=65534 never
  //    carries into upper 16 bits or aliases UINT32_MAX.
  {
    constexpr uint32_t kNwqes = 32768;
    constexpr uint32_t kNcqes = kNwqes * PCCLX_EIC_EP_NUM;
    constexpr uint32_t kCap = kNwqes - 1;
    std::vector<fic2_soe_hw_cqe> cq(kNcqes);
    std::vector<pcclxGinEicGetSlot> slots(kNwqes);
    std::memset(cq.data(), 0xff, cq.size() * sizeof(fic2_soe_hw_cqe));
    pcclxGinEicQpSink sink{};
    pcclxGinEicReadback rb{};
    rb.slots = slots.data();
    sink.version = PCCLX_GIN_EIC_VERSION; sink.readback = &rb;

    int pollLock = 0, postLock = 0;
    const uint64_t first = 65530;
    uint64_t completed = first;
    uint64_t tail = first * PCCLX_EIC_EP_NUM;
    uint64_t submitted = first + kCap;
    pcclxGinEicQp qp{};
    qp.cqCqe = cq.data();
    qp.ncqes = kNcqes;
    qp.nwqes = kNwqes;
    qp.consIdx = &completed;
    qp.cqTail = &tail;
    qp.prodIdx = &submitted;
    qp.pollLock = &pollLock;
    qp.postLock = &postLock;
    qp.sinkAddr = reinterpret_cast<uintptr_t>(&sink);

    for (uint32_t i = 0; i < kCap - 1; ++i) {
      auto& s = slots[(first + i) & (kNwqes - 1)];
      s.doneMask = 3;
      s.seenMask = 3;
    }
    const uint64_t lastTicket = first + kCap - 1;
    for (unsigned ep = 0; ep < 2; ++ep) {
      const uint64_t pos = lastTicket * PCCLX_EIC_EP_NUM + ep;
      auto& c = cq[pos % kNcqes];
      c.raw = 0;
      auto* raw = reinterpret_cast<uint8_t*>(&c);
      raw[4] = static_cast<uint8_t>(lastTicket);
      raw[5] = static_cast<uint8_t>(lastTicket >> 8);
      c.opcode = FIC2_SOE_WC_WRITE;
      c.own = static_cast<uint8_t>(1 ^ ((pos / kNcqes) & 1));
    }

    uint32_t st = eicFindOooReadySlotBody(&qp, 0, submitted);
    assert(st == (((kCap - 1) << 16) | ((kCap - 1) * 2)));      // 0x7ffefffc
    eicMarkOooReqBody(&qp, st & 0xffffu, static_cast<uint16_t>(lastTicket));
    ++st;
    assert((st >> 16) == (kCap - 1) && (st & 0xffffu) == (kCap - 1) * 2 + 1);
    st = eicFindOooReadySlotBody(&qp, st, submitted);
    assert(st == (((kCap - 1) << 16) | ((kCap - 1) * 2 + 1)));  // 0x7ffefffd
    eicMarkOooReqBody(&qp, st & 0xffffu, static_cast<uint16_t>(lastTicket));
    ++st;
    assert((st >> 16) == (kCap - 1) && (st & 0xffffu) == kCap * 2);  // 0xfffe, no carry
    assert(eicFindOooReadySlotBody(&qp, st, submitted) == UINT32_MAX);
  }
}

int main() {
  int pollLock = 0;
  uint64_t completed = 1, cqTail = 2, producer = 1;
  int sharedPostLock = 0;
  auto qp = makeQp(&pollLock, &completed, &cqTail, nullptr, 2, &sharedPostLock, &producer);

  // Cached-completion fence and postLock contention directly on both production credit pollers.
  for (int poller = 0; poller < 2; ++poller) {
    auto runCredit = [&](uint64_t target, bool cta) {
      if (poller == 0) assert(!eicEnsureSlotsSlow(&qp, target, cta));
      else assert(!eicPollCreditTrueLeaf(&qp, target, cta));
    };
    completed = 1; cqTail = 2; producer = 1; sharedPostLock = 0;
    refreshes = notifications = delayedScans = readyReads = 0;
    deferredReady = 0; delayedCredit = false; readyCqe = false;
    int f0 = systemFences;
    runCredit(0, false);
    assert(refreshes == 0 && systemFences == f0 + 1 && pollLock == 0);

    completed = cqTail = 0;
    if (poller == 0) {
      uint32_t abort = 1;
      assert(eicPollCqAtSingle(&qp, 0, &abort, false) == -1);
      assert(systemFences == f0 + 1 && completed == 0 && pollLock == 0);
    }

    readyCqe = true;
    sharedPostLock = 1;
    f0 = systemFences;
    runCredit(0, true);
    // Conditional fence: already fenced in eicCommitCqTailBody, so no duplicate trailing fence.
    assert(readyReads == 4 && refreshes == 0 && systemFences == f0 + 1 && completed == 1 && cqTail == 2);
    assert(eicPollCqAtSingle(&qp, 0, nullptr, false) == 0 && readyReads == 4 && systemFences == f0 + 2);

    completed = cqTail = producer = 0;
    readyReads = 0;
    delayedCredit = true;
    f0 = systemFences;
    runCredit(0, false);
    assert(delayedScans == 2 && refreshes == 3 && notifications == 1);
    assert(producer == 1 && completed == 1 && cqTail == 2 && systemFences == f0 + 1);

    // Peer-completed credit while spinning: this thread did not commit, so trailing fence fires.
    completed = cqTail = 0; producer = 1; readyCqe = false; delayedCredit = false;
    static uint64_t* peerConsPtr = nullptr;
    static uint64_t* peerTailPtr = nullptr;
    static int peerSpins = 0;
    peerConsPtr = &completed; peerTailPtr = &cqTail; peerSpins = 2;
    onPollHook = [] {
      if (peerSpins > 0 && --peerSpins == 0) { *peerConsPtr = 1; *peerTailPtr = 2; }
    };
    f0 = systemFences;
    runCredit(0, false);
    onPollHook = nullptr;
    assert(peerSpins == 0 && systemFences == f0 + 1 && pollLock == 0);
  }
  testCreditBatch<true>();
  testCreditBatch<false>();
  testOooPackedPrefixCursor();
  puts("EIC_CQ_PAIRS_PASS contiguous dual_owner ids errors wrap ooo_holes ooo_linear_prefix credit_batch production_pollers abort_resume");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-poll-abort-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(poll_prelude + poll_cq + ensure_slots + poll_tests)
    for label, extra in [('prod', []), ('debug', ['-DPCCLX_DEVICE_GIN_EIC_ENABLE_DEBUG'])]:
        binary = pathlib.Path(tmp) / f'test_{label}'
        subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-Wno-unknown-pragmas',
                        *extra, '-I', str(root / 'src/include'), str(path), '-o', str(binary)], check=True)
        subprocess.run([str(binary)], check=True)

# ---------------------------------------------------------------------------
# 5. GET readback retirement + drain coalescing + abort resume + multi-lane
#    warp leadership, broadcast, fence, and min-queue fallback.
# ---------------------------------------------------------------------------
retire_helpers = source[source.index('// Caller holds qp->pollLock continuously.\n// True leaf (<= 23 VGPRs): record one coalesced GET'):
                        source.index('template <bool kOutlineLeaves>\nstruct EicPollDispatch')]
readback_test = r'''
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"
#include "pccl_device/gin/eic/gin_eic_hw.h"
#define PCCL_DEVICE_INLINE inline
#define __device__
#define __noinline__
#define __trap() throw 1
''' + device_atomics + r'''
namespace pccl { namespace utility {
template <typename T> T loadConst(const T* value) { return *value; }
}}
struct Wqe {
  uint64_t local, remote;
  uint32_t lkey, rkey, bytes;
  bool write;
  uint64_t index;
};
static std::mutex wqeMu;
static std::vector<Wqe> entries;
static std::vector<std::pair<uint64_t, uint64_t>> submittedRanges;
static std::atomic<int> systemFenceCount{0};
static thread_local int tlsLane = 0;
static thread_local int tlsFences = 0;

struct WarpSim {
  std::mutex mu;
  std::condition_variable cv;
  uint32_t activeMask = 1u;
  int expected = 1;
  int arrived = 0;
  int gen = 0;
  uint64_t keys[32]{};
  uint64_t shflVals[32]{};

  void configure(uint32_t mask) {
    std::lock_guard<std::mutex> lk(mu);
    activeMask = mask;
    expected = __builtin_popcount(mask);
    arrived = 0;
    gen = 0;
  }
  void barrier(uint32_t mask) {
    const int n = __builtin_popcount(mask);
    if (n <= 1) return;
    std::unique_lock<std::mutex> lk(mu);
    const int myGen = gen;
    if (++arrived == n) {
      arrived = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(lk, [&] { return gen != myGen; });
    }
  }
  uint32_t matchAny(uint32_t mask, unsigned long long val) {
    const int n = __builtin_popcount(mask);
    if (n <= 1) return mask;
    std::unique_lock<std::mutex> lk(mu);
    keys[tlsLane] = val;
    const int myGen = gen;
    if (++arrived == n) {
      arrived = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(lk, [&] { return gen != myGen; });
    }
    uint32_t out = 0;
    for (int l = 0; l < 32; ++l) {
      if ((mask & (1u << l)) && keys[l] == val) out |= (1u << l);
    }
    return out;
  }
  uint64_t shfl(uint32_t mask, uint64_t val, int src) {
    const int n = __builtin_popcount(mask);
    if (n <= 1) return val;
    std::unique_lock<std::mutex> lk(mu);
    shflVals[tlsLane] = val;
    const int myGen = gen;
    if (++arrived == n) {
      arrived = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(lk, [&] { return gen != myGen; });
    }
    const uint64_t r = shflVals[src];
    const int myGen2 = gen;
    if (++arrived == n) {
      arrived = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(lk, [&] { return gen != myGen2; });
    }
    return r;
  }
} warpSim;

template<typename T> T atomicRead(T* p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
uint64_t eicReadSqFrontier(unsigned long long& v) { return __atomic_load_n(&v, __ATOMIC_SEQ_CST); }
void membar() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
void __threadfence_system() { ++tlsFences; systemFenceCount.fetch_add(1); }
void qpStateFence(bool = false) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
void lockRelease(int* p, bool = false) { __atomic_store_n(p, 0, __ATOMIC_SEQ_CST); }
void atomicExch(unsigned long long* p, unsigned long long x) { __atomic_exchange_n(p, x, __ATOMIC_SEQ_CST); }
int atomicCAS(int* p, int old, int x) {
  int expected = old;
  __atomic_compare_exchange_n(p, &expected, x, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
  return expected;
}
unsigned long long atomicCAS(unsigned long long* p, unsigned long long old, unsigned long long x) {
  unsigned long long expected = old;
  __atomic_compare_exchange_n(p, &expected, x, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
  return expected;
}
unsigned long long atomicMax(unsigned long long* p, unsigned long long x) {
  unsigned long long cur = __atomic_load_n(p, __ATOMIC_SEQ_CST);
  while (x > cur && !__atomic_compare_exchange_n(p, &cur, x, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
  return cur;
}
void eicEnsureSlotsSingle(pcclxGinEicQp*, uint64_t, bool = false) {}
void eicWriteRdmaWqe(pcclxGinEicQp*, uint64_t local, uint32_t lkey,
                     uint64_t remote, uint32_t rkey, uint32_t size, uint64_t index, bool write) {
  std::lock_guard<std::mutex> lk(wqeMu);
  entries.push_back({local, remote, lkey, rkey, size, write, index});
}
void eicSubmitSingle(pcclxGinEicQp* qp, uint64_t base, uint64_t last, bool ring, bool = false) {
  assert(base <= last);
  if (qp && qp->readyHead) __atomic_store_n(qp->readyHead, last + 1, __ATOMIC_SEQ_CST);
  if (ring) {
    std::lock_guard<std::mutex> lk(wqeMu);
    submittedRanges.push_back({base, last});
  }
}
uint32_t __activemask() { return warpSim.activeMask; }
uint32_t __match_any_sync(uint32_t mask, unsigned long long val) { return warpSim.matchAny(mask, val); }
int __ffs(uint32_t mask) { return __builtin_ffs(static_cast<int>(mask)); }
uint32_t __popc(uint32_t mask) { return static_cast<uint32_t>(__builtin_popcount(mask)); }
template<typename T> T __shfl_sync(uint32_t mask, T value, int src) {
  return static_cast<T>(warpSim.shfl(mask, static_cast<uint64_t>(value), src));
}
void __syncwarp(uint32_t mask) { warpSim.barrier(mask); }
int checksUntilAbort = 0;
namespace pccl { namespace utility {
int lane() { return tlsLane; }
bool testAbort(uint32_t* p, uint32_t& steps) {
  assert(++steps < 16);
  return *p != 0 || (checksUntilAbort > 0 && --checksUntilAbort == 0);
}
}}
std::vector<uint64_t> polled;
std::vector<int> pollCallerLanes;
bool interruptRead = false;
[[noreturn]] void eicReportFatalCqe(pcclxGinEicQp*, uint64_t) { throw 1; }
int eicPollCqAtSingle(pcclxGinEicQp*, uint64_t ticket, uint32_t*, bool = false) {
  std::lock_guard<std::mutex> lk(wqeMu);
  polled.push_back(ticket);
  pollCallerLanes.push_back(tlsLane);
  if (interruptRead) { interruptRead = false; return -1; }
  return 0;
}
int eicPollCqAt(pcclxGinEicQp* qp, uint64_t ticket, uint32_t* abortFlag) {
  return eicPollCqAtSingle(qp, ticket, abortFlag, false);
}
template <bool kGetWait = false>
PCCL_DEVICE_INLINE void eicFinishGets(pcclxGinEicQp* qp, uint64_t end, uint32_t* abortFlag);
''' + try_reserve + readback_state + retire_helpers + drain_and_finish + r'''
void retireGets(pcclxGinEicQp* qp, uint64_t retireEnd) {
  const uint64_t begin = atomicRead(qp->consIdx);
  if (retireEnd <= begin) return;
  const uint64_t span = eicScanLocalGetBatchLocked(qp, retireEnd);
  if (span != 0) {
    if (span != UINT64_MAX) {
      eicRememberTargetLocked(qp, begin + (span >> 32), begin + static_cast<uint32_t>(span));
    } else {
      uint64_t cursor = begin;
      uint64_t run = 0;
      while ((run = eicFindNextGetRunLocked(qp, cursor, retireEnd)) != 0) {
        eicRememberTargetLocked(qp, cursor + (run >> 32), cursor + static_cast<uint32_t>(run));
        cursor += static_cast<uint32_t>(run);
      }
    }
    membar();
    atomicMax(reinterpret_cast<unsigned long long*>(qp->consIdx),
              static_cast<unsigned long long>(retireEnd));
  }
}

void testReadback() {
  warpSim.configure(1u);
  tlsLane = 0;
  entries.clear(); polled.clear(); pollCallerLanes.clear(); submittedRanges.clear();
  pcclxGinEicQp qp{}, self{};
  pcclxGinEicReadback rb{};
  pcclxGinEicQpSink sink{};
  pcclxGinEicGetSlot slots[4]{};
  pcclxGinEicReadTarget targets[3]{};
  rb.pending = targets; rb.capacity = 3; rb.home = 1;
  fic2_soe_hw_sqe sq[4]{};
  int lock = 0, selfPollLock = 0;
  uint64_t cons = 65535, reserved = 0, selfReady = 0;
  qp.consIdx = &cons; qp.pollLock = &lock; qp.nwqes = 4; qp.sqWqe = sq;
  qp.sinkAddr = reinterpret_cast<uintptr_t>(&sink);
  self.resvHead = &reserved; self.readyHead = &selfReady; self.pollLock = &selfPollLock;
  self.nwqes = 8; self.ncqes = 16;
  rb.self = &self; rb.slots = slots;
  rb.hostByte = 1000; rb.hostLkey = 12; sink.readback = &rb;
  sink.version = PCCLX_GIN_EIC_VERSION;

  slots[3] = {65532, 99, 1, 0, 0}; // Old generation occupying same physical slot.
  slots[0] = {65537, 17, 1, 0, 0}; sq[0].sge[0].addr = 111;
  slots[2] = {65539, 19, 1, 0, 0}; sq[2].sge[0].addr = 222;
  sink.postedGetEnd = 65539;
  retireGets(&qp, 65539);
  assert(cons == 65539 && rb.count == 1 && targets[0].first == 65537 && rb.last == 65539);
  sq[2].sge[0].addr = 444; // Credits permit SQ reuse before public wait.
  eicFinishGets(&qp, 65536, nullptr);
  assert(entries.empty()); // This request covers only PUT.
  uint32_t abort = 0;
  interruptRead = true;
  eicFinishGets(&qp, 65537, &abort);
  assert(entries.size() == 1 && !entries[0].write && entries[0].bytes == 1);
  assert(entries[0].local == 1000 && entries[0].lkey == 12 && entries[0].remote == 222 && entries[0].rkey == 19);
  assert(!sink.visibleGetEnd && rb.inFlightFirst == 65537);

  // Another waiter owns the READ covering GETs 65537 through 65539.
  rb.lock = 1;
  for (uint64_t end : {65536u, 65537u, 65538u, 65539u}) {
    checksUntilAbort = 4;
    eicFinishGets(&qp, end, &abort);
    assert((checksUntilAbort > 0) == (end == 65536));
    assert(rb.lock == 1 && !sink.visibleGetEnd && rb.inFlightFirst == 65537);
    assert(entries.size() == 1 && polled == std::vector<uint64_t>{0});
  }
  checksUntilAbort = 0;
  rb.lock = 0;

  slots[3] = {65540, 21, 1, 0, 0}; sq[3].sge[0].addr = 333;
  sink.postedGetEnd = 65540; retireGets(&qp, 65540);
  eicFinishGets(&qp, 65536, nullptr);
  assert(polled == std::vector<uint64_t>{0});
  eicFinishGets(&qp, 65540, nullptr); // Resume posted READ, then cover new GET.
  eicFinishGets(&qp, 65537, nullptr);
  eicFinishGets(&qp, 65540, nullptr);
  assert((polled == std::vector<uint64_t>{0, 0, 1}));
  assert(entries.size() == 2 && entries[1].remote == 333 && entries[1].rkey == 21);
  assert(sink.visibleGetEnd == 65540 && !rb.count && rb.inFlightFirst == 0);

  // Reusing a ring slot with an old tag does not make it a GET.
  sink.postedGetEnd = 65547;
  retireGets(&qp, 65544);
  assert(cons == 65544 && !rb.count && rb.last == 65540);
  slots[1] = {65546, 23, 1, 0, 0}; sq[1].sge[0].addr = 555;
  retireGets(&qp, 65547);
  assert(cons == 65547 && rb.count == 1 && targets[0].first == 65546 && rb.last == 65546);
  assert(targets[0].address == 555 && targets[0].rkey == 23);

  // A,B,A,host: A's last MR changes across two retirement batches.
  slots[3] = {65548, 24, 2, 0, 0}; sq[3].sge[0].addr = 666;
  slots[0] = {65549, 25, 1, 0, 0}; sq[0].sge[0].addr = 777;
  slots[1] = {65550, 26, 0, 0, 0}; sq[1].sge[0].addr = 888;
  sink.postedGetEnd = 65550;
  rb.otherGetEnd = 65550;
  retireGets(&qp, 65550);
  assert(cons == 65550 && rb.count == 3);
  memset(sq, 0, sizeof(sq)); // Reuse must not affect pending addresses.
  eicFinishGets(&qp, 65546, nullptr);
  assert(entries.size() == 3 && entries[2].remote == 777 && entries[2].rkey == 25);
  assert(sink.visibleGetEnd == 65547 && rb.count == 2);
  interruptRead = true;
  eicFinishGets(&qp, 65549, &abort);
  assert(entries.size() == 4 && entries[3].remote == 666 && entries[3].rkey == 24);
  assert(sink.visibleGetEnd == 65547 && rb.inFlightFirst == 65548);
  eicFinishGets(&qp, 65549, nullptr);
  assert(entries.size() == 4 && sink.visibleGetEnd == 65549 && rb.count == 1);
  eicFinishGets(&qp, 65550, nullptr);
  assert(entries.size() == 5 && entries[4].remote == 888 && entries[4].rkey == 26);
  assert(sink.visibleGetEnd == 65550 && !rb.count);

  // After other destinations retire, later GETs are local again (also exercise kGetWait=true).
  slots[2] = {65551, 27, 1, 0, 0}; sq[2].sge[0].addr = 999;
  sink.postedGetEnd = 65551;
  retireGets(&qp, 65551);
  assert(cons == 65551 && rb.count == 1 && rb.pending[0].target == 1);
  eicFinishGets<true>(&qp, 65551, nullptr);
  assert(entries.size() == 6 && entries[5].remote == 999 && sink.visibleGetEnd == 65551);
}

void testMultiLaneReadback() {
  // Sparse 3-lane active warp (lanes 1, 2, 4; leader = 1) with separate rb->lock
  // instances sharing one rb->self loopback QP.
  const int lanes[3] = {1, 2, 4};
  const uint32_t mask = (1u << 1) | (1u << 2) | (1u << 4);
  warpSim.configure(mask);

  uint64_t selfResv = 0, selfReady = 0;
  int selfPollLock = 0;
  pcclxGinEicQp self{};
  self.resvHead = &selfResv;
  self.readyHead = &selfReady;
  self.pollLock = &selfPollLock;
  self.nwqes = 8;
  self.ncqes = 16;

  pcclxGinEicReadback rbs[3]{};
  uint64_t addrs[3] = {0x1001, 0x2002, 0x3003};
  uint32_t rkeys[3] = {0x11, 0x22, 0x33};
  for (int i = 0; i < 3; ++i) {
    rbs[i].self = &self;
    rbs[i].hostByte = 5000 + i;
    rbs[i].hostLkey = 90 + i;
  }

  // Case A: Success — distinct tickets, single leader submit [0, 2], single leader
  // poll for maxTicket=2, all lanes get res=0, non-leaders run system fence.
  entries.clear(); polled.clear(); pollCallerLanes.clear(); submittedRanges.clear();
  uint64_t tickets[3]{};
  int pollRes[3]{};
  int laneFences[3]{};
  {
    std::vector<std::thread> th;
    for (int i = 0; i < 3; ++i) {
      th.emplace_back([&, i] {
        tlsLane = lanes[i];
        tlsFences = 0;
        tickets[i] = EicReadbackOps<true>::post(&rbs[i], addrs[i], rkeys[i]);
        pollRes[i] = EicReadbackOps<true>::poll(&self, tickets[i], nullptr);
        laneFences[i] = tlsFences;
      });
    }
    for (auto& t : th) t.join();
  }
  assert(tickets[0] == 0 && tickets[1] == 1 && tickets[2] == 2);
  assert(selfResv == 3 && selfReady == 3);
  assert(entries.size() == 3);
  assert(submittedRanges.size() == 1 && submittedRanges[0].first == 0 && submittedRanges[0].second == 2);
  assert(polled.size() == 1 && polled[0] == 2 && pollCallerLanes[0] == 1);
  assert(pollRes[0] == 0 && pollRes[1] == 0 && pollRes[2] == 0);
  assert(laneFences[0] == 0 && laneFences[1] == 1 && laneFences[2] == 1);

  // Case B: Abort — single leader poll returns -1, broadcast to all 3 lanes,
  // non-leaders must not take the success fence.
  polled.clear(); pollCallerLanes.clear();
  interruptRead = true;
  uint32_t abortFlag = 0;
  {
    std::vector<std::thread> th;
    for (int i = 0; i < 3; ++i) {
      th.emplace_back([&, i] {
        tlsLane = lanes[i];
        tlsFences = 0;
        pollRes[i] = EicReadbackOps<true>::poll(&self, tickets[i] + 3, &abortFlag);
        laneFences[i] = tlsFences;
      });
    }
    for (auto& t : th) t.join();
  }
  assert(polled.size() == 1 && polled[0] == 5 && pollCallerLanes[0] == 1);
  assert(pollRes[0] == -1 && pollRes[1] == -1 && pollRes[2] == -1);
  assert(laneFences[0] == 0 && laneFences[1] == 0 && laneFences[2] == 0);

  // Case C: Minimum queue depth fallback (count=3 > cap=1 with nwqes=2, ncqes=4)
  // serializes safely via EicReadbackOps<false>::post with distinct tickets & no stall.
  selfResv = selfReady = 0;
  self.nwqes = 2; self.ncqes = 4;
  entries.clear(); submittedRanges.clear();
  {
    std::vector<std::thread> th;
    for (int i = 0; i < 3; ++i) {
      th.emplace_back([&, i] {
        tlsLane = lanes[i];
        tickets[i] = EicReadbackOps<true>::post(&rbs[i], addrs[i], rkeys[i]);
      });
    }
    for (auto& t : th) t.join();
  }
  assert(selfResv == 3 && selfReady == 3 && entries.size() == 3 && submittedRanges.size() == 3);
  uint32_t seenTickets = (1u << tickets[0]) | (1u << tickets[1]) | (1u << tickets[2]);
  assert(seenTickets == 0x7u);
}

int main() {
  testReadback();
  testMultiLaneReadback();
  puts("EIC_GET_READBACK_PASS old_request slot_reuse aborted_read_resume per_target_coalescing multi_lane_broadcast");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-readback-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(readback_test)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-pthread', '-Wall', '-Wextra', '-Werror', '-Wno-unknown-pragmas',
                    '-I', str(root / 'src/include'), str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

# ---------------------------------------------------------------------------
# 6. Zero-stack SQE builders: bit-exact layout & DSCP check.
# ---------------------------------------------------------------------------
dscp_test = r'''
#include <cassert>
#include <cstdio>
#include <cstring>
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"
#include "pccl_device/gin/eic/gin_eic_hw.h"
#define PCCL_DEVICE_INLINE inline
#define __device__
#define __noinline__
template <typename T> inline void storeRelaxed(T* ptr, T val) { *(volatile T*)ptr = val; }
''' + wqe_address + wqe_builders + r'''
int main() {
  alignas(64) fic2_soe_hw_sqe rings[2][4];
  static_assert(sizeof(rings[0][0]) == FIC2_SEND_WQE_BB, "SQE stride");
  std::memset(rings, 0xff, sizeof(rings));
  uint64_t value = 0x1122334455667788ULL;
  for (unsigned slot = 0; slot < 2; ++slot) {
    pcclxGinEicQp qp{};
    qp.qpn = 0x123;
    qp.sqWqe = rings[slot];
    qp.nwqes = 4;
    qp.dscpSelect = slot;
    qp.sinkAddr = 0xdeadbeef00ULL;
    qp.sinkLkey = 0x12345u;
    eicWriteRdmaWqe(&qp, 0x1000040ULL, 0x10001u, 0x2000080ULL, 0x20002u, 4096, 0x10000ULL, false);
    eicWriteRdmaWqe(&qp, 0x1000040ULL, 0x10001u, 0x2000080ULL, 0x20002u, 4096, 0x10001ULL, true);
    eicWriteInlineWqe(&qp, &value, sizeof(value), 0x2000080ULL, 0x20002u, 0x10002ULL);
    eicWriteAtomicAddWqe(&qp, value, 0x2000080ULL, 0x20002u, 0x10003ULL);
    for (int i = 0; i < 4; ++i) {
      const auto& sqe = rings[slot][i];
      assert(sqe.dscp_sel == slot);
      assert(sqe.local_cid == qp.qpn + PCCLX_EIC_CID_OFFSET);
      assert(sqe.req_id == uint16_t(i));
      assert(sqe.debug_order_id == uint16_t(i));
      assert(sqe.remote_vir_addr == 0x2000080ULL);
      assert(sqe.remote_mr_key == 0x20002u);
      assert(sqe.se == PCCLX_EIC_HW_ENABLE_SE);
    }
    assert(rings[slot][0].opcode == FIC2_SOE_WR_READ && rings[slot][0].sg_num == 1 && rings[slot][0].ctrl == PCCLX_EIC_SQE_FLAG_SGE);
    assert(rings[slot][0].sge[0].addr == 0x1000040ULL && rings[slot][0].sge[0].key_lo == 1u && rings[slot][0].sge[0].key_hi == 1u && rings[slot][0].sge[0].len == 4096u);
    assert(rings[slot][1].opcode == FIC2_SOE_WR_WRITE && rings[slot][1].sg_num == 1 && rings[slot][1].ctrl == PCCLX_EIC_SQE_FLAG_SGE);
    assert(rings[slot][2].opcode == FIC2_SOE_WR_WRITE && rings[slot][2].inline_len == sizeof(value) && rings[slot][2].ctrl == PCCLX_EIC_SQE_FLAG_INLINE_DATA);
    assert(std::memcmp(rings[slot][2].data, &value, sizeof(value)) == 0);
    assert(rings[slot][3].opcode == FIC2_SOE_WR_NOFETCH_ADD && rings[slot][3].inline_len == PCCLX_EIC_MAX_INLINE_DATA);
    assert(rings[slot][3].atomic.inline_mode.data.atomic_8B.swap_and == value);
    assert(rings[slot][3].atomic.inline_mode.resp.addr == qp.sinkAddr);
    assert(rings[slot][3].atomic.inline_mode.resp.key_lo == 0x2345u && rings[slot][3].atomic.inline_mode.resp.key_hi == 1u);
    assert(rings[slot][3].atomic.inline_mode.resp.len == sizeof(pcclxGinEicQpSink::atomicResponse));
  }
  for (int i = 0; i < 4; ++i) {
    rings[1][i].dscp_sel = 0;
    assert(std::memcmp(&rings[0][i], &rings[1][i], sizeof(rings[0][i])) == 0);
  }
  std::puts("EIC_DSCP_SQE_PASS read write inline atomic bit_exact");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-dscp-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(dscp_test)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-Wno-unknown-pragmas',
                    '-I', str(root / 'src/include'), str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

# ---------------------------------------------------------------------------
# 7. Application macro compatibility (unchanged).
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# 8. eicDiv16383 exactness and production eicPostGet: pre-validation before
#    credit polling, max-transfer splitting, non-home otherGetEnd tagging,
#    readback-ABI rejection, asymmetric segments, and credit reclamation.
# ---------------------------------------------------------------------------
get_leaf_src = source[source.index('// True-leaf (0 sub-calls'):
                      source.index('template <typename Coop, typename T>\nPCCL_DEVICE_INLINE void postPutValue')]
get_leaf_test = r'''
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"
#include "pccl_device/gin/eic/gin_eic_hw.h"
#define __device__
#define __noinline__
#define PCCL_DEVICE_INLINE inline
#define __trap() throw 1
namespace pccl { namespace utility {
template<typename T> T loadConst(const T* p) { return *p; }
}}
template<typename T> void storeRelaxed(T* p, T v) { *p = v; }
template<typename T> T atomicRead(T* p) { return *p; }
unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { auto o = *p; *p += v; return o; }
unsigned long long atomicMax(unsigned long long* p, unsigned long long v) { auto o = *p; if (v > o) *p = v; return o; }
unsigned long long atomicCAS(unsigned long long* p, unsigned long long old, unsigned long long v) {
  auto o = *p; if (o == old) *p = v; return o;
}
void membar() {}
void qpStateFence(bool = false) {}
int dbRings = 0;
void eicRingSqDbSingle(pcclxGinEicQp* qp, uint64_t next, bool = false) {
  *qp->prodIdx = next;
  ++dbRings;
}
std::vector<uint64_t> creditTargets;
[[noreturn]] void eicReportFatalCqe(pcclxGinEicQp*, uint64_t) { throw 1; }
bool eicPollCreditTrueLeaf(pcclxGinEicQp* qp, uint64_t target, bool) {
  creditTargets.push_back(target);
  *qp->consIdx = target + 1;
  *qp->cqTail = (target + 1) * PCCLX_EIC_EP_NUM;
  return false;
}
''' + wqe_address + wqe_builders + try_reserve + source[source.index('PCCL_DEVICE_INLINE void eicSubmitSingleBody'):
                                          source.index('static __device__ __noinline__ void eicSubmitSingle')] + readback_state + routing + get_leaf_src + r'''
int main() {
  // Exactness of eicDiv16383 across boundaries, multiples, and 64-bit offsets.
  for (uint64_t p : {0ULL, 1ULL, 16382ULL, 16383ULL, 16384ULL, 32765ULL, 32766ULL, 32767ULL,
                     16383ULL * 16383ULL - 1, 16383ULL * 16383ULL, 16383ULL * 16383ULL + 1,
                     (1ULL << 32) - 1, (1ULL << 32), (1ULL << 40) + 12345ULL, (1ULL << 52) - 1}) {
    assert(eicDiv16383(p) == p / 16383ULL);
  }
  // Asymmetric multi-segment GET + credit reclamation + bit-exact SQE layout.
  const size_t seg = pcclxGinEicMrSegmentBytes;
  pcclxGinEicMrAddress localSegs[3] = {
    {0x10000000ULL, 0x10001u, 0x30001u},
    {0x20000000ULL, 0x10002u, 0x30002u},
    {0x28000000ULL, 0x10003u, 0x30003u},
  };
  pcclxGinEicMrAddress remoteSegs[3] = {
    {0x30000000ULL, 0x20001u, 0},
    {0x40000000ULL, 0x20002u, 0},
    {0x48000000ULL, 0x20003u, 0},
  };
  pcclxGinEicMemHandle localWin{localSegs, nullptr, seg * 2 + 13, 3, 1};
  pcclxGinEicMemHandle remoteWin{nullptr, remoteSegs, seg * 2 + 13, 3, 2};
  fic2_soe_hw_sqe sq[4]{};
  pcclxGinEicGetSlot slots[4]{};
  pcclxGinEicReadback rb{};
  rb.slots = slots; rb.home = 1;
  pcclxGinEicQpSink sink{};
  sink.version = PCCLX_GIN_EIC_VERSION; sink.readback = &rb;
  uint64_t resv = 0, ready = 0, prod = 0, cons = 0, cqTail = 0;
  pcclxGinEicQp qp{};
  qp.sqWqe = sq; qp.nwqes = 4; qp.ncqes = 8; qp.qpn = 0x11; qp.dscpSelect = 1;
  qp.resvHead = &resv; qp.readyHead = &ready; qp.prodIdx = &prod; qp.consIdx = &cons; qp.cqTail = &cqTail;
  qp.sinkAddr = reinterpret_cast<uintptr_t>(&sink);
  // localOff = seg - 100, remoteOff = seg - 50, bytes = 200 -> 3 chunks (50, 50, 100), capacity=3
  eicPostGet<true>(false, &qp, &remoteWin, seg - 50, &localWin, seg - 100, 200, 0);
  assert(resv == 3 && ready == 3 && dbRings == 1 && creditTargets.empty());
  assert(sq[0].opcode == FIC2_SOE_WR_READ && sq[0].sge[0].len == 50u && sq[0].sge[0].addr == 0x10000000ULL + seg - 100);
  assert(sq[0].remote_vir_addr == 0x30000000ULL + seg - 50 && sq[0].remote_mr_key == 0x20001u && sq[0].dscp_sel == 1u);
  assert(sq[1].opcode == FIC2_SOE_WR_READ && sq[1].sge[0].len == 50u && sq[1].sge[0].addr == 0x10000000ULL + seg - 50);
  assert(sq[1].remote_vir_addr == 0x40000000ULL && sq[1].remote_mr_key == 0x20002u);
  assert(sq[2].opcode == FIC2_SOE_WR_READ && sq[2].sge[0].len == 100u && sq[2].sge[0].addr == 0x20000000ULL);
  assert(sq[2].remote_vir_addr == 0x40000000ULL + 50 && sq[2].remote_mr_key == 0x20002u);
  assert(slots[0].end == 1 && slots[0].rkey == 0x30001u && slots[2].end == 3 && slots[2].rkey == 0x30002u);
  assert(sink.postedGetEnd == 3 && rb.otherGetEnd == 0);

  // Exhausted-credit pre-validation: malformed GETs must trap BEFORE reserving any
  // ticket or entering credit polling (resv == ready == 3, cons == 0, capacity == 3).
  auto expectTrapNoPoll = [&](auto fn) {
    bool trapped = false;
    try { fn(); } catch (int) { trapped = true; }
    assert(trapped && resv == 3 && ready == 3 && creditTargets.empty());
  };
  expectTrapNoPoll([&] { eicPostGet<true>(false, &qp, &remoteWin, 0, &localWin, localWin.bytes - 8, 16, 0); });
  expectTrapNoPoll([&] { eicPostGet<true>(false, &qp, &remoteWin, remoteWin.bytes - 8, &localWin, 0, 16, 0); });
  expectTrapNoPoll([&] { eicPostGet<true>(false, &qp, &remoteWin, SIZE_MAX - 3, &localWin, 0, 8, 0); });
  sink.readback = nullptr; // A v100 plugin cannot service a GET.
  expectTrapNoPoll([&] { eicPostGet<true>(false, &qp, &remoteWin, 0, &localWin, 0, 8, 0); });
  sink.readback = &rb;
  sink.version = 100;
  expectTrapNoPoll([&] { eicPostGet<true>(false, &qp, &remoteWin, 0, &localWin, 0, 8, 0); });
  sink.version = PCCLX_GIN_EIC_VERSION;

  // 4th WQE exceeds capacity=3 -> triggers credit poll for target=0.
  eicPostGet<false>(false, &qp, &remoteWin, 64, &localWin, 64, 128, 0);
  assert(resv == 4 && ready == 4 && dbRings == 1);
  assert(creditTargets.size() == 1 && creditTargets[0] == 0);
  assert(sq[3].sge[0].len == 128u && sq[3].sge[0].addr == 0x10000040ULL && sq[3].remote_vir_addr == 0x30000040ULL);

  // Max-transfer splitting (bytes = seg + 8 -> 32 MiB, seg - 32 MiB, 8) + non-home
  // otherGetEnd tagging directly through production eicPostGet.
  resv = ready = prod = cons = cqTail = 0;
  dbRings = 0;
  creditTargets.clear();
  sink.postedGetEnd = 0;
  rb.otherGetEnd = 0;
  rb.home = 0; // localWin.target=1 != rb.home=0 -> non-home GET.
  std::memset(slots, 0, sizeof(slots));
  std::memset(sq, 0, sizeof(sq));
  eicPostGet<false>(false, &qp, &remoteWin, 0, &localWin, 0, seg + 8, 0);
  assert(resv == 3 && ready == 3 && dbRings == 0 && creditTargets.empty());
  assert(sq[0].sge[0].len == pcclxGinEicMaxTransferBytes);
  assert(sq[1].sge[0].len == seg - pcclxGinEicMaxTransferBytes);
  assert(sq[2].sge[0].len == 8u && sq[2].remote_mr_key == 0x20002u && sq[2].opcode == FIC2_SOE_WR_READ);
  assert(sink.postedGetEnd == 3 && rb.otherGetEnd == 3);
  assert(slots[0].end == 1 && slots[1].end == 2 && slots[2].end == 3);
  assert(slots[0].rkey == 0x30001u && slots[1].rkey == 0x30001u && slots[2].rkey == 0x30002u);
  assert(slots[0].target == 1 && slots[1].target == 1 && slots[2].target == 1);
  std::puts("EIC_GET_TRUE_LEAF_PASS div16383 pre_validate_on_full max_transfer other_get_end credit_reclaim bit_exact_sqe");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-get-leaf-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(get_leaf_test)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-Wno-unknown-pragmas',
                    '-I', str(root / 'src/include'), str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

# ---------------------------------------------------------------------------
# 9. Minimum queue depth (nwqes=4, capacity=3) competing producers with
#    mixed 1-slot/2-slot PUT, PutValue, GET, deferred submissions, and
#    production credit pollers + simulated NIC completions (deadlock-free check).
# ---------------------------------------------------------------------------
contention_test = r'''
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"
#include "pccl_device/gin/eic/gin_eic_hw.h"
#define __device__
#define __noinline__
#define PCCL_DEVICE_INLINE inline
#define __trap() std::abort()
''' + device_atomics + r'''
namespace pccl { namespace utility {
template<typename T> T loadConst(const T* p) { return *p; }
bool testAbort(uint32_t* p, uint32_t&) { return p && *p != 0; }
}}
template<typename T> T atomicRead(T* p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
template<typename T> void storeRelaxed(T* p, T v) { __atomic_store_n(p, v, __ATOMIC_RELAXED); }
void __threadfence_block() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
void __threadfence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
void __threadfence_system() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
template<typename T> void storeRelease(T* p, T v) { __threadfence(); __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
int atomicExch(int* p, int v) { return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST); }
int atomicCAS(int* p, int old, int v) {
  int e = old;
  __atomic_compare_exchange_n(p, &e, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
  return e;
}
unsigned long long atomicCAS(unsigned long long* p, unsigned long long old, unsigned long long v) {
  unsigned long long e = old;
  __atomic_compare_exchange_n(p, &e, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
  return e;
}
unsigned long long atomicMax(unsigned long long* p, unsigned long long v) {
  unsigned long long cur = __atomic_load_n(p, __ATOMIC_SEQ_CST);
  while (v > cur && !__atomic_compare_exchange_n(p, &cur, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
  return cur;
}

static std::atomic<uint64_t> nicRungProd{0};
static std::atomic<uint64_t> nicCompleted{0};
static std::atomic<bool> nicStop{false};
static std::atomic<uint64_t> nicVerifiedWqes{0};

void eicRingDb(pcclxGinEicQp*, uint64_t prod) {
  uint64_t cur = nicRungProd.load(std::memory_order_acquire);
  while (prod > cur && !nicRungProd.compare_exchange_weak(cur, prod, std::memory_order_acq_rel)) {}
}
void eicUpdateCqDb(pcclxGinEicQp*, uint64_t) {}
void membar() { __threadfence(); }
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
enum { pcclGinOptFlagsAggregateRequests = 2 };
struct MinCoop {
  int thread_rank() const { return 0; }
  void sync() const {}
};
''' + state_fence + release_lock + wqe_address + wqe_builders + sq_doorbell + cq_decoder + poll_cq + ensure_slots + source[source.index('template <bool kGetWait>\nstruct EicReadbackOps'):
                                                                                                                           source.index('// Coalesced loopback READ posting')] + routing + context_access + transfer + get_leaf_src + put_value + r'''

int main() {
  constexpr uint32_t kNwqes = 4;  // Minimum queue depth supporting 2-slot ops (capacity = 3).
  constexpr uint32_t kNcqes = 8;
  fic2_soe_hw_sqe sq[kNwqes]{};
  fic2_soe_hw_cqe cq[kNcqes];
  std::memset(cq, 0xff, sizeof(cq));
  pcclxGinEicGetSlot slots[kNwqes]{};
  pcclxGinEicReadTarget pending[4]{};
  pcclxGinEicReadback rb{};
  rb.slots = slots; rb.pending = pending; rb.capacity = 4; rb.home = 1;
  pcclxGinEicQpSink sink{};
  sink.version = PCCLX_GIN_EIC_VERSION; sink.readback = &rb;

  uint64_t resv = 0, ready = 0, prod = 0, cons = 0, cqTail = 0;
  int postLock = 0, pollLock = 0;
  pcclxGinEicQp qp{};
  qp.sqWqe = sq; qp.cqCqe = cq; qp.nwqes = kNwqes; qp.ncqes = kNcqes;
  qp.qpn = 0x42; qp.cqn = 0x84;
  qp.resvHead = &resv; qp.readyHead = &ready; qp.prodIdx = &prod;
  qp.consIdx = &cons; qp.cqTail = &cqTail;
  qp.postLock = &postLock; qp.pollLock = &pollLock;
  qp.sinkAddr = reinterpret_cast<uintptr_t>(&sink);
  rb.self = &qp;
  rb.hostByte = 0x10000000ULL;
  rb.hostLkey = 0x1001u;

  pcclxGinEicMrAddress localSeg{0x10000000ULL, 0x1001u, 0x3001u};
  pcclxGinEicMrAddress remoteSeg{0x20000000ULL, 0x2001u, 0u};
  pcclxGinEicMrAddress sigSeg{0x30000000ULL, 0x4001u, 0u};
  pcclxGinEicMemHandle localWin{&localSeg, nullptr, 4096, 1, 1};
  pcclxGinEicMemHandle remoteWin{nullptr, &remoteSeg, 4096, 1, 2};
  pcclxGinEicGPUContext gpuCtx{};
  gpuCtx.mainQps = &qp;
  gpuCtx.remoteSignals = &sigSeg;

  // Simulated NIC hardware thread: consumes rung SQEs in order, verifies each
  // SQE's req_id matches its sequence number (proving write-before-publish and
  // zero slot overwrite), then posts dual-EP CQEs.
  std::thread nic([&] {
    uint64_t hw = 0;
    while (!nicStop.load(std::memory_order_acquire) || hw < nicRungProd.load(std::memory_order_acquire)) {
      const uint64_t target = nicRungProd.load(std::memory_order_acquire);
      while (hw < target) {
        const auto& wqe = sq[hw & (kNwqes - 1)];
        assert(wqe.req_id == static_cast<uint16_t>(hw));
        assert(wqe.opcode == FIC2_SOE_WR_WRITE || wqe.opcode == FIC2_SOE_WR_READ ||
               wqe.opcode == FIC2_SOE_WR_NOFETCH_ADD);
        nicVerifiedWqes.fetch_add(1, std::memory_order_relaxed);
        for (unsigned ep = 0; ep < PCCLX_EIC_EP_NUM; ++ep) {
          const uint64_t s = hw * PCCLX_EIC_EP_NUM + ep;
          auto& c = cq[s & (kNcqes - 1)];
          c.raw = 0;
          c.req_id = static_cast<uint16_t>(hw);
          c.opcode = (wqe.opcode == FIC2_SOE_WR_READ) ? FIC2_SOE_WC_READ : FIC2_SOE_WC_WRITE;
          __atomic_thread_fence(__ATOMIC_RELEASE);
          const uint8_t owner = static_cast<uint8_t>((s & kNcqes) == 0);
          __atomic_store_n(&c.own, owner, __ATOMIC_RELEASE);
        }
        ++hw;
        nicCompleted.store(hw, std::memory_order_release);
      }
      std::this_thread::yield();
    }
  });

  // 4 competing producer threads hammering the same min-depth QP (capacity=3)
  // directly through production postTransfer, postPutValue, eicPostGet, and
  // EicReadbackOps<false>::post with mixed 1/2-slot and deferred submissions.
  constexpr int kThreads = 4;
  constexpr int kIters = 100;
  std::atomic<uint64_t> expectedWqes{0};
  std::vector<std::thread> producers;
  for (int t = 0; t < kThreads; ++t) {
    producers.emplace_back([&, t] {
      for (int i = 0; i < kIters; ++i) {
        const int kind = (t + i) % 6;
        const bool submit = ((i % 3) != 0); // 1/3 deferred submissions.
        if (kind == 0) {
          (void)postTransfer(false, &qp, &remoteWin, 64, &localWin, 64, 64, 0,
                             false, {}, 0, submit);
          expectedWqes.fetch_add(1, std::memory_order_relaxed);
        } else if (kind == 1) {
          (void)postTransfer(false, &qp, &remoteWin, 128, &localWin, 128, 64, 0,
                             true, {0x30000000ULL, 0x4001u, 8}, 1, submit);
          expectedWqes.fetch_add(2, std::memory_order_relaxed);
        } else if (kind == 2) {
          if (submit) eicPostGet<true>(false, &qp, &remoteWin, 192, &localWin, 192, 64, 0);
          else eicPostGet<false>(false, &qp, &remoteWin, 192, &localWin, 192, 64, 0);
          expectedWqes.fetch_add(1, std::memory_order_relaxed);
        } else if (kind == 3) {
          const bool sig = (i & 1) != 0;
          pcclGinSignalDescriptor desc{};
          desc.type = sig ? PCCL_GIN_SIGNAL_TYPE_INDEXED : PCCL_GIN_SIGNAL_TYPE_NONE;
          pcclGinCtx gctx{&gpuCtx, 0, (i & 2) ? PCCL_GIN_RESOURCE_SHARING_CTA : PCCL_GIN_RESOURCE_SHARING_GPU};
          postPutValue(gctx, MinCoop{}, 0, &remoteWin, 256, uint64_t(0xdeadbeefULL + i),
                       desc, pcclGinSignalInc, 1u, hggc::thread_scope_device, hggc::thread_scope_device,
                       submit ? 0u : static_cast<uint32_t>(pcclGinOptFlagsAggregateRequests));
          expectedWqes.fetch_add(sig ? 2 : 1, std::memory_order_relaxed);
        } else if (kind == 4) {
          (void)EicReadbackOps<false>::post(&rb, 0x20000000ULL, 0x2001u);
          expectedWqes.fetch_add(1, std::memory_order_relaxed);
        } else {
          (void)postTransfer(true, &qp, &remoteWin, 320, &localWin, 320, 64, 0,
                             true, {0x30000000ULL, 0x4001u, 8}, 2, submit);
          expectedWqes.fetch_add(2, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& th : producers) th.join();

  // Flush any trailing deferred WQEs and drain all completions.
  eicRingPendingDb(&qp, false);
  const uint64_t total = expectedWqes.load();
  assert(resv == total && ready == total);
  assert(eicPollCqAtSingle(&qp, total - 1, nullptr, false) == 0);
  nicStop.store(true, std::memory_order_release);
  nic.join();

  assert(nicVerifiedWqes.load() == total);
  assert(prod == total && cons == total && cqTail == total * PCCLX_EIC_EP_NUM);
  assert(postLock == 0 && pollLock == 0);
  std::puts("EIC_MIN_DEPTH_CONTENTION_PASS nwqes4 mixed_1_2_slot put_putvalue_get_readback deferred_progress zero_stall");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-contention-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(contention_test)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-pthread', '-Wall', '-Wextra', '-Werror', '-Wno-unknown-pragmas',
                    '-I', str(root / 'src/include'), str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
