# PCCL

PCCL (pronounced "Pickle") is the PPU Collective Communication Library, providing high-performance collective and point-to-point communication for PPU accelerators. It supports Zhenwu PPU hardware through the T-Head SAIL SDK and HGGC runtime. The library supports all-reduce, all-gather, reduce-scatter, reduce, broadcast, all-to-all, gather, scatter, and send/receive operations for distributed deep learning and HPC workloads.

PCCL supports PCIe, ICNLink, and ICNSwitch for PPU interconnects, and RDMA networks or TCP/IP sockets for network communication. It works with single-process and multi-process applications, including those using MPI.

Additionally, PCCL provides PPU-specific optimizations. The optional ext-kernel plugin offers low-latency implementations for small messages. With LTOKI, PPU kernels can directly initiate DMA transfers for selected operations. PCCL also provides platform-specific features, such as communication algorithms, protocols, and enhanced debugging support.

For more information, see the [PCCL Documentation](https://developer.t-head.cn/docs_center/doc_detail/index.html?projectId=35).

## Build

### Requirements

- T-Head SAIL SDK installed on Linux (x86_64 or aarch64), including the HGGC compiler and runtime.

### Quick Start

Build PCCL with T-Head SAIL SDK installed. Run these commands from the repository root:

```shell
export PPU_SDK=/usr/local/PPU_SDK     # or your SDK path
source "$PPU_SDK/envsetup.sh"
./build.sh
```

If your SDK is installed at a non-default path, replace `/usr/local/PPU_SDK` with the actual path before sourcing `envsetup.sh`.

### Build Options

For the full list of build options, run:

```shell
./build.sh --help
```

Common options:

```text
--rebuild          Clean and rebuild from scratch
--verbose          Show detailed compilation output
--build_type TYPE  Build mode: rel_sym (default), rel, or dbg
--ppu_archs ARCHS  Target PPU architectures (default: all-ppu)
--cpu_num N        Number of parallel build jobs (default: auto)
--examples         Also build examples after building the library
--enable_tests     Also build test suites (graph_search_test, unit_test)
```

The build places `libpccl.so` in `build/lib/` and public headers in `build/include/`.

## Compatibility after CollNet removal

CollNet is no longer supported. `PCCL_COLLNET_ENABLE` / `NCCL_COLLNET_ENABLE` no longer enable it,
and `CollNet` is disabled even when included in `PCCL_ALGO` / `NCCL_ALGO`.
Remove these obsolete settings and use the default algorithm selection or a supported algorithm.

`pcclConfig_t.collnetEnable` retains its original name, type, position, and initializer value.
It remains ignored, matching its behavior before this removal. Existing assignments still compile.

The `pcclTunerPlugin_v1` callback layout and the bundled tuner's configuration format are unchanged.
The core library preserves algorithm IDs: Tree=0, Ring=1, CollNet=2 (reserved and unsupported),
FC=3, PAT=4. No algorithm ID remapping is required. When a tuner callback succeeds but selects
CollNet or an out-of-range algorithm/protocol ID, PCCL falls back to internal tuning.
Preserving these IDs does not make every algorithm/protocol combination valid for every collective
or topology.

Net plugins use `pcclNetPlugin_v12`, with adapters for v11 through v6; v5/v4 are no longer loaded.

All ranks in a communicator must use the same PCCL build. Rebuild components that depend on
internal headers, as internal channel layouts have changed.

Topology XML graph IDs remain Ring=0, Tree=1, and FC=3; ID 2 is reserved for the removed CollNet
graph. These are separate from algorithm IDs.

## Ordering operations across communicators

Set `NCCL_LAUNCH_ORDER_IMPLICIT=1` before initializing PCCL to order independent
communicators in the same process and HGGC context. The default is 0.
`PCCL_LAUNCH_ORDER_IMPLICIT` takes precedence if both variables are present.

All ranks must submit compatible operations in the same order. Use one
submitting thread per device. Finish a nonblocking submission before starting
another one on the same context.

`NCCL_LAUNCH_RACE_FATAL` defaults to 1. With graph mixing enabled (the
default), PCCL checks which host thread last acquired a strong stream when
releasing it. Ordinary launches and each graph capture have separate owners.
If a different thread acquired the same stream during this interval, release
returns `pcclInvalidUsage`. Implicit ordering extends this check across
independent communicators in one context. Set the parameter to 0 to suppress
the diagnostic. Racing submissions are still unsafe and are not queued.
`PCCL_LAUNCH_RACE_FATAL` takes precedence over the NCCL spelling.

Within a group, operations are batched by communicator.
The first appearance of each communicator determines the batch order.
Local ranks of one communicator must agree on whether they are capturing.
PCCL checks this before collective buffer registration in both modes.

This implementation uses stream dependencies on execution completion and
can reduce overlap. It adds no device-wide synchronization. Maintain the
same order at capture and replay and keep the default graph mixing support
when alternating graphs and ordinary launches. The single-rank local copy
shortcut does not go through the grouped launcher.

The host regression extracts the ordering code and parameter reader, using
test doubles for HGGC. Run `python3 tests/launch_race_test.py` or add
`--sanitize thread` to check concurrent submissions under ThreadSanitizer.
It requires a C++17 compiler and no accelerator.

To run the two-device regression after building the library and sourcing
the SDK environment, start each mode in a new process on idle devices 0 and 1.

```shell
g++ -O2 -std=c++17 -pthread tests/launch_order_test.cc -Ibuild/include \
  -I"$PPU_SDK/include" -Lbuild/lib -L"$PPU_SDK/lib" -lpccl -lhggc_wrapper -lhg_wrapper \
  -o build/launch_order_test
export LD_LIBRARY_PATH="$PWD/build/lib:$LD_LIBRARY_PATH"
unset PCCL_LAUNCH_ORDER_IMPLICIT
NCCL_LAUNCH_ORDER_IMPLICIT=0 timeout 40 build/launch_order_test 0 graph
NCCL_LAUNCH_ORDER_IMPLICIT=1 timeout 40 build/launch_order_test 1 graph
NCCL_LAUNCH_ORDER_IMPLICIT=1 timeout 40 build/launch_order_test 1 mixed
```

The test holds the first stream on device 0 and observes the second stream
for 250 ms. The off control needs a machine that can advance the second
stream independently. Check that control before interpreting an on result.

## Testing

For performance benchmarking and functional validation, use [pccl-tests](https://github.com/t-head/pccl-tests). With the T-Head SAIL SDK and PCCL environments configured, run:

```shell
git clone https://github.com/t-head/pccl-tests.git
cd pccl-tests
export PCCL_HOME=/path/to/pccl/build  # or your PCCL installation directory
./build.sh
./build/all_reduce_perf -b 8 -e 256M -f 2 -g <ngpus>
```

## Copyright

PCCL is derived from NVIDIA NCCL.

Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.

See [LICENSE.txt](LICENSE.txt) and [ThirdPartyNotices.txt](ThirdPartyNotices.txt) for license details.
