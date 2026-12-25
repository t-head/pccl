<!--
  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

  See LICENSE.txt for more license information
-->

# PCCL Device API Examples

## Overview
This directory contains minimal examples that demonstrate PCCL's device API,
enabling users to perform inter-GPU communication within their own kernels.

## Examples

### [01_allreduce_lsa](01_allreduce_lsa/)
**AllReduce with Device Kernel Implementation**
- **Pattern**: GPU kernel performs collectives using device communicators
- **API**: `pcclDevCommCreate`, `pcclCommWindowRegister`, device-side LSA
  barriers, `pcclGetLsaPointer` (manual reduction in-kernel)
- **Use case**: Allreduce operations with custom operations, fusing allreduce
  operation with previous/next compute operation.
- **Key features**:
  - Device communicator creation with LSA barrier support
  - Symmetric memory windows for peer memory access
  - Device kernels coordinating via LSA barriers
  - Host launches kernel; kernel performs AllReduce on-device

### [02_alltoall_gin](02_alltoall_gin/)
**Pure GIN AlltoAll - Network-Only Communication**
- **Pattern**: GPU kernel performs AlltoAll using only GIN for all peers
- **API**: `pcclDevCommCreate` with GIN support, `pcclGin`, GIN barriers and signals
- **Use case**: Multi-node AlltoAll with consistent network-based communication
- **Key features**:
  - Pure GIN implementation (no LSA optimizations)
  - Network barriers for cross-node synchronization (acquire before puts, release after flush)
  - Signal-based completion detection
  - Baseline network performance measurements

### [03_alltoall_hybrid](03_alltoall_hybrid/)
**Hybrid AlltoAll - Optimized Communication**
- **Pattern**: GPU kernel performs AlltoAll using LSA for local peers, GIN for remote
- **API**: `pcclDevCommCreate` with both LSA and GIN support, peer classification
- **Use case**: Multi-node AlltoAll with optimal performance across topologies
- **Key features**:
  - Hybrid implementation for optimal performance
  - Intelligent peer classification (local vs remote)
  - Combined LSA and GIN synchronization
  - Production-ready optimized communication patterns

### [04_lsa_peer_read](04_lsa_peer_read/)

Start here for a minimal host and device call. Each rank registers one window,
passes its handle and a device communicator to a single CTA, and checks one integer read from its peer.

## Does a PPU kernel need PCCL bitcode?

The PCCL callers below can compile the installed C++ device headers with `hgcc`.
The reviewed PPU paths establish no requirement to ship a separate `libpccl_device.bc`.

- **PCCL examples and pccl-tests.** `hgcc` compiles kernel source ahead of time.
  LSA AllReduce uses team barriers and peer window pointers. GIN AllToAll uses puts, signals and flushes.
  [LSA example](01_allreduce_lsa/main.cu) · [GIN example](02_alltoall_gin/main.cu)
  · [pccl-tests kernel](https://github.com/t-head/pccl-tests/blob/71828e2dbb691222c317eb6a437591c818a58ce4/src/all_reduce.cu#L87-L102)
- **DeepEP-for-sail.** Its JIT supplies the PCCL include directory to `hgcc` and generates a PPU kernel image.
  The host creates a DevComm and registers a window. Device code uses teams, GIN signals and flushes through C++ headers.
  [JIT include path](https://github.com/t-head/DeepEP-for-sail/blob/f17b9b0a073cbc540c00648c6c1a536bda3efb39/csrc/jit/compiler.hpp#L78-L83)
  · [Kernel compilation](https://github.com/t-head/DeepEP-for-sail/blob/f17b9b0a073cbc540c00648c6c1a536bda3efb39/csrc/jit/compiler.hpp#L385-L431)
  · [Host setup](https://github.com/t-head/DeepEP-for-sail/blob/f17b9b0a073cbc540c00648c6c1a536bda3efb39/csrc/kernels/backend/pccl.cu#L95-L134)
  · [Device calls](https://github.com/t-head/DeepEP-for-sail/blob/f17b9b0a073cbc540c00648c6c1a536bda3efb39/deep_ep/include/deep_ep/common/comm.cuh#L140-L162)

Triton-for-sail can link caller-supplied device libraries through `extern_libs`.
Its PPU backend configures `libdevice.ppu.bc` by default. A separate example of
PPU bitcode consumption is sailSHMEM's perftest, which links its own per-architecture
SHMEM library. Neither path identifies a PCCL operation that needs an external definition.
[Triton defaults](https://github.com/t-head/triton-for-sail/blob/a8861d6b3fb073168478dd352c61e8c96fd95d13/third_party/ppu/backend/compiler.py#L177-L192)
· [Triton link step](https://github.com/t-head/triton-for-sail/blob/a8861d6b3fb073168478dd352c61e8c96fd95d13/third_party/ppu/backend/compiler.py#L452-L457)
· [sailSHMEM link step](https://github.com/t-head/sailshmem/blob/b74e170ade2046cd64b0627d5211d5f8afb562a8/perftest/CMakeLists.txt#L216-L232)

NCCL **v2.30.7-1** has a consumer with that requirement. Its CuTe DSL FFI attaches
`libnccl_device.bc` to device calls. The two-rank example issues a GIN put on one
rank and waits for a signal on the other. The optional upstream build
(`make ir.build` or `make EMIT_LLVM_IR=1`) compiles the wrapper implementation
with Clang in CUDA device-only mode for a selected SM. It produces the bitcode in
`build/lib/` and the declaration header `nccl_device_wrapper.h` in `build/include/`.
[Build rules](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/Makefile)
· [IR recipe](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/bindings/ir/Makefile)
· [Wrapper declarations](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/bindings/ir/nccl_device_wrapper.h)
· [FFI link](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/bindings/nccl4py/nccl/core/device/cute/_helpers.py)
· [Put and wait example](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/bindings/nccl4py/examples/cute/main.py)

PCCL headers contain conditional C-linkage declarations such as `pcclGetLsaPointer`.
A PPU front end that emits an unresolved call would also need a definition built for
its PPU architecture and LLVM version. To scope such a port, identify the caller,
the unresolved device symbols and their argument layouts, then link and run that kernel
with DevComm and window handles from the matching host library.
[PCCL declarations](../../../src/include/pccl_device/core.h) · [Linkage macros](../../../src/include/pccl_device/utility.h)

## Choosing the Right Pattern

*Scenario* : Custom kernels fusing computation and communication.
*Addresses* : Schedule communication from inside a PPU kernel.
*Dependencies* : pthread or MPI

### Why the Device API?
The device API allows PCCL communication within PPU kernels, fusing communication and computation steps:
```cpp
// Host:
// 1) Create device communicator + requirements
// 2) Register symmetric memory windows for peer access (send + recv)
pcclDevComm devComm;
pcclDevCommRequirements reqs = PCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
reqs.lsaBarrierCount = PCCL_DEVICE_CTA_COUNT;
PCCLCHECK(pcclDevCommCreate(comm, &reqs, &devComm));
PCCLCHECK(pcclCommWindowRegister(comm, d_sendbuff, size_bytes, &send_win, PCCL_WIN_COLL_SYMMETRIC));
PCCLCHECK(pcclCommWindowRegister(comm, d_recvbuff, size_bytes, &recv_win, PCCL_WIN_COLL_SYMMETRIC));

// Device:
// - Use LSA barriers for cross-GPU synchronization
// - Access peers via symmetric windows (pcclGetLsaPointer); reduce in-kernel
simpleAllReduceKernel<<<PCCL_DEVICE_CTA_COUNT, PCCL_DEVICE_THREADS_PER_CTA, 0, stream>>>(
    send_win, 0, recv_win, 0, count, devComm);
```

### Checking for Device API and GIN Support

To check for the required Device API and GIN support, the communicator properties are queried via `pcclCommQueryProperties`:

```cpp
pcclCommProperties_t props = PCCL_COMM_PROPERTIES_INITIALIZER;
PCCLCHECK(pcclCommQueryProperties(comm, &props));

// Check for Device API support
if (!props.deviceApiSupport) {
    printf("ERROR: communicator does not support Device API!\n");
    // Exit gracefully...
}

// Check for GIN support (ginType should not be PCCL_GIN_TYPE_NONE)
if (props.ginType == PCCL_GIN_TYPE_NONE) {
    printf("ERROR: communicator does not support GIN!\n");
    // Exit gracefully...
}

// For pure LSA examples, ensure a single team where all ranks can access each other
if (props.nLsaTeams != 1) {
    printf("ERROR: expected 1 LSA team for pure LSA example!\n");
    // Exit gracefully...
}
```

## Building

### **Quick Start**
```shell
# Build example by directory name
make 01_allreduce_lsa
make 02_alltoall_gin
make 03_alltoall_hybrid
```

### **Individual Examples**
```shell
# Build and run the device API AllReduce
cd 01_allreduce_lsa && make
./allreduce_lsa

# Build and run the Pure GIN AlltoAll example
cd 02_alltoall_gin && make
./alltoall_gin

# Build and run the Hybrid AlltoAll example
cd 03_alltoall_hybrid && make
./alltoall_hybrid
```
