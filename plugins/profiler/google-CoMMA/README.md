# PCCL Google CoMMA Profiler Plugin

This directory integrates [Google CoMMA (Collective coMMunication Analyzer)](https://github.com/google/CoMMA)
with PCCL's profiler plugin interface (`pcclProfiler_v5`).

Upstream `google/CoMMA` is **not** vendored in this repository; like upstream NCCL's
`plugins/profiler/google-CoMMA/Makefile`, the `Makefile` clones CoMMA on demand during build
and compiles a thin C++ adapter (`libpccl-profiler-comma.so`) alongside CoMMA's Rust library
(`libnccl_profiler.so`). Because building CoMMA requires a Rust toolchain and optional
build-time dependencies, it is not part of the default `./build.sh` target.

## Prerequisites

- PCCL built first (so `build/include/pccl.h` exists) and `PPU_SDK` configured
- Rust toolchain (`rustc` and `cargo`)
- `libclang` (required by `bindgen`; set `LIBCLANG_PATH` if installed in a non-standard directory)
- `cmake` and a C compiler (for CoMMA's `c-helpers`)
- `protoc` (Protocol Buffers compiler, required by `tonic-build`)
- Network access to clone `google/CoMMA` (plus its `third_party/nccl` submodule) and fetch crates,
  unless `COMMA_DIR` and `CARGO_FLAGS="--offline"` are provided for an offline checkout

## Building

From the PCCL repository root (installs into `build/lib/`):

```shell
export PPU_SDK=/usr/local/PPU_SDK  # or your SDK path
source "$PPU_SDK/envsetup.sh"
./build.sh
make plugins.profiler.comma.build
```

Or build directly inside this directory (outputs into `plugins/profiler/google-CoMMA/`):

```shell
make -C plugins/profiler/google-CoMMA
```

### Build Options

- `DEBUG=1`: Build CoMMA and the adapter in debug mode (default: release build with `cargo build --release`).
- `BUILDDIR=<dir>`: Destination directory for `libpccl-profiler-comma.so` and `libnccl_profiler.so`.
- `COMMA_DIR=<path>`: Use an existing local checkout of `google/CoMMA` instead of cloning into `./CoMMA`.
- `COMMA_REPO=<url>`: Override the upstream repository URL (default: `https://github.com/google/CoMMA.git`).
- `COMMA_REF=<ref>`: Override the checked-out commit/tag/branch (default: pinned tested commit `64a16c33208e5872e67fcd03b8575542e6136574`).
- `CARGO_FLAGS="<flags>"`: Pass extra flags to `cargo build` (for example, `--offline` or `--features explicit-optin`).

## Running with `pccl-tests`

After building PCCL and CoMMA into `build/lib/`:

```shell
source "$PPU_SDK/envsetup.sh"
source /path/to/pccl/envsetup.sh dev

export PCCL_PROFILER_PLUGIN=comma
# Or specify the absolute path directly:
# export PCCL_PROFILER_PLUGIN=/path/to/pccl/build/lib/libpccl-profiler-comma.so

# Disable GCP-specific GPUViz integration when running outside GCP
export NCCL_PROFILER_USE_GPUVIZ=false

# Export raw per-event JSON lines (%p expands to PID)
export NCCL_PROFILER_LATENCY_FILE=/tmp/comma-latency-%p.json

# Optional: export periodic 1D/2D histogram summary JSON
export NCCL_PROFILER_SUMMARY_FILE=/tmp/comma-summary-%p.json
export NCCL_PROFILER_SUMMARY_INTERVAL=1s

# Optional: track PPU kernel channel timestamps (required for intra-node execution duration)
export NCCL_PROFILER_TRACK_KERNEL_CH=true

# Optional: disable small-message skipping for non-AllReduce collectives (default threshold: 65536 bytes)
export NCCL_PROFILER_SKIP_SMALL_COLLECTIVE=false

/path/to/pccl-tests/build/all_reduce_perf -b 8 -e 64M -f 2 -g 8
```

For the full list of CoMMA configuration variables (`NCCL_PROFILER_*` and `NCCL_TELEMETRY_MODE`),
JSON export fields, and OpenTelemetry support, see CoMMA's upstream documentation in `docs/`
after cloning (`CoMMA/docs/configuration.md`, `CoMMA/docs/json-format.md`, and `CoMMA/docs/otel-support.md`).

> [!NOTE]
> CoMMA uses an asynchronous background daemon and flushes buffered events when communicators
> are finalized (with `NCCL_PROFILER_NCCLOP_COMPLETION_DELAY`, default `2s`). For short-lived
> test runs, ensure the application calls `pcclCommDestroy` (which `pccl-tests` does automatically).
> Also note that `libpccl-profiler-comma.so` resolves `libnccl_profiler.so` via `$ORIGIN`, so keep
> both `.so` files in the same directory.

## PCCL Adapter Details

`plugin.cc` adapts PCCL's `pcclProfiler_v5` plugin contract to CoMMA's `ncclProfiler_v4` symbol:

1. **ABI bridging**: Maps `pcclProfiler_v5` `init` parameter order (`commId` before `eActivationMask`),
   `ncclProfilerEventDescr_v5_t` (using `parentGroup` as the v4 `parentObj`), and `recordEventState`
   to `ncclProfiler_v4`, while ignoring v5 API-only events (`GroupApi`, `CollApi`, `P2pApi`,
   `KernelLaunch`) and masking out unsupported event bits above profiler v4 (such as v7 `KernelPhase`).
2. **Datatype normalization**: Translates PCCL's `pccl*` datatype names (e.g., `pcclFloat32`) to
   static `nccl*` string literals (e.g., `ncclFloat32`) so CoMMA computes accurate byte counts
   and message-size thresholds.
3. **Logger level and subsystem bridging**: Translates upstream NCCL `ncclDebugLogLevel` and
   `ncclDebugLogSubSys` values into PCCL's enums (for example, upstream `NCCL_LOG_TRACE=5`
   maps to `PCCL_LOG_TRACE=6` instead of colliding with `PCCL_LOG_ABORT=5`), and forwards CoMMA's
   pre-formatted log strings via `"%s"`.
4. **Safe unloading**: Links with `-Wl,-z,nodelete` so `dlclose()` during communicator teardown
   does not unmap the Rust `cdylib` while process-wide `OnceLock`/logger state or TLS destructors exist.

## Known Limitations

- **Collective/algorithm/protocol names**: Unmodified upstream CoMMA maps only standard NCCL
  names (`Broadcast`, `Reduce`, `AllGather`, `ReduceScatter`, `AllReduce`, `Send`, `Recv`;
  `TREE`, `RING`, `PAT`; `LL`, `LL128`, `SIMPLE`). PCCL-specific or newer names (such as `FC`,
  `SIGNAL`, `SIMPLE_BULK`, `SIMPLE_BULK_AR`, `AlltoAll`, `Gather`, `Scatter`) are reported as
  `"unknown"`.
- **Custom `ext-kernel` collectives**: When PCCL's optional `ext-kernel` plugin handles a
  collective (e.g., certain intra-node `AllReduce`/`AllGather` sizes), `kernel_chs` events are
  not emitted for those operations; set `PCCL_EXT_KERNEL_PLUGIN=none` to observe `kernel_chs`
  across all standard PCCL kernels.
- **`ProxyStep` `size` field**: PCCL core currently leaves `ncclProxySubArgs::transSize`
  unset (`0`) when invoking `ncclProfilerRecordProxyStepEventState`, so exported `steps[].size`
  values are `0` until `src/transport/net.cc` populates `transSize`.
- **Repeated full-teardown init/destroy cycles**: If all communicators in a process are destroyed
  and recreated on existing threads, upstream CoMMA restarts its background daemon and opens
  `NCCL_PROFILER_LATENCY_FILE` with truncation while existing thread-local SPSC queues remain
  attached to the previous daemon instance (no crash occurs, thanks to `-Wl,-z,nodelete`, but
  re-opened latency files may lose prior-cycle records).
- **Kernel channel timestamps (`pTimer`)**: CoMMA divides kernel `pTimer` values by `1000` assuming
  a 1 GHz (nanosecond) `%globaltimer` (matches ZW-M890P microsecond durations; verify timer units
  on other PPU generations).
- **Environment variable prefix**: CoMMA reads its own `NCCL_PROFILER_*` and `NCCL_TELEMETRY_MODE`
  variables directly (PCCL's plugin loader accepts both `PCCL_PROFILER_PLUGIN` and `NCCL_PROFILER_PLUGIN`).
- **Profiler v7 `KernelPhase`**: PCCL currently exposes profiler v5/v6 and does not emit v7
  `KernelPhase` events.

## License

- `Makefile` and `plugin.cc` are licensed under the Apache License 2.0 (T-Head Semiconductor Co., Ltd.).
- `pccl/profiler_v4.h` is copied from NVIDIA NCCL v2.29.7-1 under the Apache License 2.0.
- [Google CoMMA](https://github.com/google/CoMMA), fetched at build time, is licensed under the Apache License 2.0.
