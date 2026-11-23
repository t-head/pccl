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
routing = source[source.index('struct Segment {'):source.index('PCCL_DEVICE_INLINE pcclxGinEicGPUContext* getContext')]
transfer = source[source.index('PCCL_DEVICE_INLINE uint64_t postTransfer'):source.index('struct Request {')]
put_value_start = source.index('struct pcclGinApi_PutValue<')
put_value_start = source.index('      checkRange(static_cast<pcclxGinEicMemHandle*>(dstWin)', put_value_start)
put_value_end = source.index('\n    }\n    coop.sync();', put_value_start)
put_value = source[put_value_start:put_value_end]
prelude = r'''
#include <cassert>
#include <cstdlib>
#include <vector>
#include <cstdio>
#include "pccl_device/gin/eic/gin_eic_device_host_common.h"

#define PCCL_DEVICE_INLINE inline
#define __trap() throw 1

namespace pccl { namespace utility {
template <typename T> T loadConst(const T* value) { return *value; }
}}

struct Wqe {
  uint64_t local, remote;
  uint32_t lkey, rkey, bytes;
  bool write, signal;
};
static std::vector<Wqe> entries;
static std::vector<uint64_t> submitted;
static std::vector<uint64_t> published;
static uint64_t capacity;

uint64_t eicReserveWqeSlots(pcclxGinEicQp* qp, uint32_t count) {
  auto base = *qp->resvHead;
  *qp->resvHead += count;
  return base;
}
bool eicEnsureSlots(pcclxGinEicQp*, uint64_t end) { return end <= capacity; }
void eicWriteRdmaWqe(pcclxGinEicQp*, uint64_t local, uint32_t lkey,
                    uint64_t remote, uint32_t rkey, uint32_t size, uint64_t index, bool write) {
  assert(index == entries.size());
  entries.push_back({local, remote, lkey, rkey, size, write, false});
}
void eicWriteInlineWqe(pcclxGinEicQp*, const void*, uint32_t size,
                       uint64_t remote, uint32_t rkey, uint64_t index) {
  assert(index == entries.size());
  entries.push_back({0, remote, 0, rkey, size, true, false});
}
void eicWriteAtomicAddWqe(pcclxGinEicQp*, uint64_t value, uint64_t remote, uint32_t rkey, uint64_t index) {
  assert(index == entries.size() && value == 5);
  entries.push_back({0, remote, 0, rkey, 8, false, true});
}
void eicSubmit(pcclxGinEicQp*, uint64_t base, uint64_t last, bool ring) {
  assert(base <= last && last + 1 == entries.size());
  published.push_back(last);
  if (ring) submitted.push_back(last);
}
'''
put_value_prefix = r'''
template <typename T>
void runPutValue(pcclxGinEicQp* qp, pcclxGinEicMemHandle* dstWin,
                 size_t dstOff, int peer, T data, bool hasSignal) {
  Segment remoteSignal{};
  enum pcclGinSignalOp_t { pcclGinSignalInc };
  auto op = pcclGinSignalInc;
  uint64_t value = 0;
  constexpr uint32_t pcclGinOptFlagsAggregateRequests = 2;
  uint32_t flags = 0;
'''
put_value_suffix = r'''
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
  assert(entries[3].signal && entries[3].remote == 12345 && entries[3].rkey == 44);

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

  puts("EIC_VA_SEGMENTS_PASS asymmetric_boundaries local_and_peer_keys get_max_transfer tail signal_once credits range_preflight exact_window_end put_value");
}
'''
with tempfile.TemporaryDirectory(prefix='eic-va-test-') as tmp:
    path = pathlib.Path(tmp) / 'test.cc'
    path.write_text(prelude + routing + transfer + put_value_prefix + put_value +
                    put_value_suffix + tests)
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
