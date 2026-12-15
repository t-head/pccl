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
routing = source[source.index('struct Segment {'):source.index('PCCL_DEVICE_INLINE pcclxGinEicGPUContext* getContext')]
transfer = source[scoped_function('PCCL_DEVICE_INLINE uint64_t postTransfer'):
                  source.index('PCCL_DEVICE_INLINE uint64_t postTransfer(pcclGinCtx')]
context_access = source[source.index('PCCL_DEVICE_INLINE pcclxGinEicGPUContext* getContext'):
                        scoped_function('PCCL_DEVICE_INLINE uint64_t postTransfer')]
put_value = source[scoped_function('PCCL_DEVICE_INLINE void postPutValue'):
                   source.index('\n}\n', source.index('PCCL_DEVICE_INLINE void postPutValue')) + 3]
trait_start = source.rindex('template <>', 0, source.index('struct pcclGinApi_PutValue<'))
put_value_trait = source[trait_start:source.index('\n};', trait_start) + 3]
sq_doorbell = source[source.index('PCCL_DEVICE_INLINE uint64_t eicReadSqFrontier'):
                     source.index('PCCL_DEVICE_INLINE void eicRingCqDbSerialized')]
try_pending_doorbell = source[scoped_function('PCCL_DEVICE_INLINE void eicTryRingPendingDb'):
                              source.index('PCCL_DEVICE_INLINE bool eicCqeSingleEp')]
poll_cq = source[scoped_function('PCCL_DEVICE_INLINE int eicPollCqAt'):
                 source.index('PCCL_DEVICE_INLINE void eicQuiet')]
cq_decoder = source[source.index('PCCL_DEVICE_INLINE bool eicCqeSingleEp'):
                    source.index('// EIC reserves two CQ slots')]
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

uint64_t eicReserveWqeSlots(pcclxGinEicQp* qp, uint32_t count) {
  auto base = *qp->resvHead;
  *qp->resvHead += count;
  return base;
}
template <bool ctaShared>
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
tests = r'''
int main() {
  constexpr size_t span = pcclxGinEicMrSegmentBytes;
  assert((span + 4095 + 4095) / 4096 == 16384); // Safe at the worst initial page offset.
  const pcclxGinEicMrAddress local[] = {{1000, 11, 0}, {2000, 12, 0}, {3000, 13, 0}};
  const pcclxGinEicMrAddress remote[] = {
    {4000, 21, 0}, {5000, 22, 0}, {6000, 23, 0},
    {7000, 31, 0}, {8000, 32, 0}, {9000, 33, 0},
  };
  pcclxGinEicMemHandle handle{local, remote, 2 * span + 13, 3};
  assert(resolveSegment(&handle, 2 * span + 12, 1).remaining == 1);
  assert(resolveSegment(&handle, 2 * span + 12, -1).key == 13);
  uint64_t reservation = 0;
  pcclxGinEicQp qp{};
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
                    + routing + context_access + transfer + put_value + '\n}}}\n'
                    + put_value_trait + put_value_caller + tests)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-I', str(root / 'src/include'),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

host_source = (pathlib.Path(__file__).with_name('gin_host_eic.cc')).read_text()
register_local = host_source[host_source.index('static ncclResult_t eicRegisterLocalMr'):
                             host_source.index('ncclResult_t ncclGinEicRegMrSym')]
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
struct ibv_mr { uint32_t lkey; };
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
  *out = new ibv_mr{static_cast<uint32_t>(lengths.size())};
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
  assert(eicRegisterLocalMr(&comm, handle, memory, 2 * span + 13, 0) == ncclSystemError);
  assert((lengths == std::vector<size_t>{span, span, 13}));
  assert(handle->mrs[0] != nullptr && handle->mrs[1] != nullptr && handle->mrs[2] == nullptr);
  assert(handle->local.host[1].base == reinterpret_cast<uintptr_t>(memory) + span);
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

doorbell_prelude = r'''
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
namespace pccl { namespace utility { int lane() { return 17; } } }
uint32_t __activemask() { return 1u << pccl::utility::lane(); }
uint32_t __ballot_sync(uint32_t mask, bool vote) { assert(mask == __activemask()); return vote ? mask : 0; }
bool __any_sync(uint32_t mask, bool vote) { return __ballot_sync(mask, vote) != 0; }
int __ffs(uint32_t mask) { return __builtin_ffs(static_cast<int>(mask)); }
namespace hggc {
enum thread_scope { thread_scope_device };
enum memory_order { memory_order_relaxed };
template<typename T, thread_scope> struct atomic_ref {
  T& word;
  explicit atomic_ref(T& w) : word(w) {}
  T load(memory_order) const { return word; }
};
}
template <typename T> T atomicRead(T* ptr) { return *ptr; }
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
int main() {
  uint64_t ready = 0, producer = 0;
  int lock = 0;
  pcclxGinEicQp qp{};
  pcclxGinEicQpSink sink{};
  qp.readyHead = &ready;
  qp.prodIdx = &producer;
  qp.postLock = &lock;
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
  eicRingSharedSqDb(&qp, 6);
  assert(attempts == 2 && lock == 1 && rings.back() == 12);
  onBusy = nullptr;
  atomicExch(&lock, 0);
  sink.requested = 32;
  eicRingSharedSqDb(&qp, 24);
  assert(producer == 32 && sink.acknowledged == 32 && rings.back() == 32);
  const size_t count = rings.size();
  eicRingSharedSqDb(&qp, 20);
  assert(rings.size() == count && sink.acknowledged == 32);
  eicRingSqDbSerialized<true>(&qp, 40);
  assert(producer == 40 && sink.acknowledged == 32);
  eicTryRingPendingDb(&qp);
  assert(producer == 48 && rings.back() == 48 && lock == 0);
  puts("EIC_CREDIT_DOORBELL_PASS retry_only_new_frontier acknowledged_mmio deferred_suffix");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-credit-doorbell-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(doorbell_prelude + state_fence + release_lock + sq_doorbell +
                    try_pending_doorbell + doorbell_tests)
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
struct pcclxGinEicQp {
  int* pollLock;
  uint64_t* consIdx;
  uint64_t* cqTail;
  void* cqCqe;
  uint32_t ncqes;
  int* postLock;
  uint64_t* prodIdx;
  uint32_t qpn = 0x123;
  uint32_t cqn = 0x456;
};
uint64_t pollCycle = 0;
uint64_t clock64() { return pollCycle++; }
uint32_t __activemask() { return 1; }
uint32_t __match_any_sync(uint32_t mask, unsigned long long) { return mask; }
int __ffs(uint32_t value) { return value ? 1 : 0; }
bool __any_sync(uint32_t, bool value) { return value; }
uint32_t __ballot_sync(uint32_t, bool value) { return value ? 1u : 0u; }
template <typename T> T __shfl_sync(uint32_t, T value, int) { return value; }
namespace pccl { namespace utility {
int lane() { return 0; }
bool testAbort(uint32_t* abortFlag, uint32_t& steps) {
  assert(++steps < 64);  // A missed trap must not leave the host test spinning.
  return abortFlag && *abortFlag;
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
int eicNextWarpIssuer(uint32_t mask, bool candidate, unsigned&) {
  return candidate ? __ffs(mask) - 1 : -1;
}
int refreshes = 0, notifications = 0, delayedScans = 0;
uint64_t deferredReady = 0;
bool delayedCredit = false;
template <bool ctaShared> void eicTryRingPendingDb(pcclxGinEicQp* qp) {
  refreshes++;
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
bool eicCqeReady(pcclxGinEicQp* qp, uint64_t index, fic2_soe_hw_cqe** out) {
  if (qp->cqCqe) return decodeRingCqe(qp, index, out);
  if (delayedCredit && *qp->prodIdx == 0) {
    assert(++delayedScans <= 2);
    if (delayedScans == 2) deferredReady = 1;
    return false;
  }
  if (!readyCqe) return false;
  static fic2_soe_hw_cqe good{};
  *out = &good;
  assert(++readyReads <= 4);
  if (readyReads == 4) *qp->postLock = 0;
  return true;
}
void eicUpdateCqDb(pcclxGinEicQp*, uint64_t) {}
'''
poll_tests = r'''
template <bool ctaShared>
void testCreditBatch() {
  constexpr uint64_t first = 65534; // Cross both the physical ring and 16-bit request ID wrap.
  constexpr unsigned batchLimit = ctaShared ? 8 : 16;
  constexpr unsigned cqSlots = 128;
  fic2_soe_hw_cqe cq[cqSlots];
  uint64_t completed, tail, submitted;
  int pollLock = 0, postLock = 0;
  pcclxGinEicQp qp{&pollLock, &completed, &tail, cq, cqSlots, &postLock, &submitted};
  auto reset = [&]() {
    pollLock = postLock = 0;
    fatalDiagnostic[0] = '\0';
    memset(cq, 0xff, sizeof(cq));
    completed = first;
    tail = first * PCCLX_EIC_EP_NUM;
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
      cq[(pos + 1) % qp.ncqes].own = c.own;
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
                         uint32_t* abortFlag, bool credit) {
    const auto cqIndex = badTicket * PCCLX_EIC_EP_NUM;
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
  reinterpret_cast<uint8_t*>(&third)[4] ^= 1;
  expect(2, true);
  reset();
  cq[((first + 1) * PCCLX_EIC_EP_NUM) % qp.ncqes].raw = 0x40;
  cq[((first + 1) * PCCLX_EIC_EP_NUM + 1) % qp.ncqes].own = 0xff;
  expect(1, true);
}
int main() {
  int pollLock = 0;
  uint64_t completed = 1, cqTail = 0, producer = 1;
  int sharedPostLock = 0;
  pcclxGinEicQp qp{&pollLock, &completed, &cqTail, nullptr, 2, &sharedPostLock, &producer};
  assert(eicPollCqAt(&qp, 0, nullptr, true) == 0 && refreshes == 0);
  assert(systemFences == 1 && pollLock == 0);
  completed = 0;
  // While another poller holds the lock, a timeout must not release it or
  // report completion. The ordinary abort and retry paths must still work.
  uint32_t noAbort = 0;
  pollLock = 1;
  assert(eicPollCqAt(&qp, 0, &noAbort, false, 0, 2) == -2);
  assert(pollCycle == 3 && pollLock == 1 && completed == 0 && systemFences == 1);
  pollLock = 0;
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
  puts("EIC_POLL_ABORT_ACQUIRE_PASS abort_and_cached_completion");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-poll-abort-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(poll_prelude + poll_cq + poll_tests)
    binary = path.with_suffix('')
    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-Werror', '-Wno-unknown-pragmas',
                    '-I', str(root / 'src/include'),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

wqe_address = source[source.index('PCCL_DEVICE_INLINE void* eicGetWqePtr'):
                     source.index('PCCL_DEVICE_INLINE void eicStoreSqe')]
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
