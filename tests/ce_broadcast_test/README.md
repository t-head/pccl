# CE Broadcast

For workloads with tight SM resources, CE Broadcast can reduce the SM usage of
Broadcast communication by moving data through Copy Engines (CEs) instead of the
ordinary Broadcast communication kernel. Only the `gpuBarrier` kernels used for
synchronization before and after the copies consume a small amount of SM
resources.

## Enable CE Broadcast

CE Broadcast requires a single-node communicator with symmetric-memory support
and all ranks reachable through the local symmetric-access (LSA) team. Use device
memory for the send and receive buffers. Each rank must register its receive
buffer with `PCCL_WIN_COLL_SYMMETRIC` before calling `pcclBroadcast`:

```cpp
pcclWindow_t window;
pcclCommWindowRegister(comm, recv, bytes, &window, PCCL_WIN_COLL_SYMMETRIC);
```

`PCCL_WIN_COLL_SYMMETRIC` is a window-registration flag, not an environment
variable. Register the full receive range, and pass the same offset within each
rank's corresponding window. The root can use its receive buffer in place or
provide a separate source. Non-root ranks may pass a null send pointer. Keep the
buffers and window valid until the collective completes.

With these requirements met, either of the following selects CE Broadcast.

### 1. Enable Broadcast independently

When `PCCL_CTA_POLICY` is unset and the application uses the default CTA policy,
enable CE Broadcast by setting:

```sh
export PCCL_CE_ENABLE_BROADCAST=1
```

Symmetric receive-window registration with `PCCL_WIN_COLL_SYMMETRIC` is still
required; the environment variable does not register buffers automatically.

### 2. Use the ZERO CTA policy

Set `pcclConfig_t.CTAPolicy` to `PCCL_CTA_POLICY_ZERO` before initializing the
communicator:

```cpp
pcclConfig_t config = PCCL_CONFIG_INITIALIZER;
config.CTAPolicy = PCCL_CTA_POLICY_ZERO;
pcclCommInitRankConfig(&comm, nranks, id, rank, &config);
```

With symmetric receive windows and the CE requirements satisfied, the ZERO policy
selects CE Broadcast whether `PCCL_CE_ENABLE_BROADCAST` is `1` or `0`. Setting the
Broadcast switch to `0` does not disable CE selected by the ZERO policy.

The equivalent environment setting is `PCCL_CTA_POLICY=2`. An explicit
`PCCL_CTA_POLICY` environment setting takes precedence over `config.CTAPolicy`.
If neither selection method applies, or the CE requirements are not met,
Broadcast uses the ordinary path.

## PPU SDK and MPI environment

Use a compatible PPU SDK, a PCCL library built with CE Broadcast support, and
Open MPI. The test Makefile uses Open MPI's `mpicxx --showme:incdirs` option.
Run on one node with two MPI processes; both processes must see the same two
selected PPUs. Rank 0 uses visible device 0, and rank 1 uses visible device 1.

Load the installed PPU SDK environment first. Then, from the PCCL repository
root, replace the SDK and MPI paths below with the actual installation paths:

```sh
export PPU_SDK=/path/to/PPU_SDK
export MPI_HOME=/path/to/openmpi
export PATH="$PPU_SDK/bin:$MPI_HOME/bin:$PATH"
export PCCL_HOME="$PWD/build"
export LD_LIBRARY_PATH="$PCCL_HOME/lib:$PPU_SDK/lib:$MPI_HOME/lib:${LD_LIBRARY_PATH:-}"
```

`PCCL_HOME` must contain the built PCCL `include/` and `lib/` directories. Keep its
library directory ahead of any PCCL library bundled with the SDK.

## Build and run

Build `ce_broadcast_stress_test.cu` from the repository root, adjusting
`PPU_ARCHS` for the target PPUs if needed. The executable is generated at
`tests/ce_broadcast_test/build/ce_broadcast_stress_test`:

```sh
make -C tests/ce_broadcast_test PCCL_HOME="$PCCL_HOME" PPU_ARCHS=ppu_15
```

The test sets `config.CTAPolicy = PCCL_CTA_POLICY_ZERO` internally. Define shell
variables matching the public CTA policy constants to use their names in the
commands below:

```sh
PCCL_CTA_POLICY_DEFAULT=0
PCCL_CTA_POLICY_ZERO=2
```

The test disables pointer checking internally: its registration check performs
a host-side collective that would conflict with the staggered-submission test's
MPI rendezvous before the root submits Broadcast. The commands below also set it
explicitly:

```sh
export PCCL_CHECK_POINTERS=0
```

Run with `PCCL_CTA_POLICY_ZERO`; the independent Broadcast switch is not needed:

```sh
timeout 120s mpirun -np 2 -x LD_LIBRARY_PATH -x PCCL_CHECK_POINTERS \
  -x PCCL_CTA_POLICY="$PCCL_CTA_POLICY_ZERO" \
  tests/ce_broadcast_test/build/ce_broadcast_stress_test 64
```

Run with the independent Broadcast switch and `PCCL_CTA_POLICY_DEFAULT`:

```sh
timeout 120s mpirun -np 2 -x LD_LIBRARY_PATH -x PCCL_CHECK_POINTERS \
  -x PCCL_CTA_POLICY="$PCCL_CTA_POLICY_DEFAULT" -x PCCL_CE_ENABLE_BROADCAST=1 \
  tests/ce_broadcast_test/build/ce_broadcast_stress_test 64
```

## Test coverage

The executable runs two phases on the same communicator and registered buffers:

- **Eager stress:** the receiver submits Broadcast before launching compute. The
  root submits Broadcast after both compute grids report that every block has
  started. Each compute grid launches `sms - 1` blocks of 512 threads, where
  `sms` is the device's SM count, leaving at least one SM available for
  `gpuBarrier` without pinning blocks to specific SMs. Each rank verifies the
  received bytes before releasing compute. The default 64 rounds cover both
  roots, in-place and out-of-place buffers, and lengths of 1 MiB + 3 bytes and
  31 bytes. Use at least 8 rounds to cover all combinations in this phase.
- **Graph replay:** each of the same 8 root/layout/length combinations is captured
  and instantiated once, then replayed 3 times. Every replay is followed by an
  eager Broadcast, giving 24 graph replays and 24 interleaved eager broadcasts.
  Every execution uses a new payload and verifies every received byte on both
  ranks, exercising copy dependencies and synchronization reuse across graph and
  eager execution.

The Graph phase runs without `holdCompute`. Only Broadcast is captured; data
preparation and verification stay outside capture. Both ranks finish preparing
inputs before execution and finish verification before the next payload is
prepared. Graphs are destroyed before the buffers, windows, and communicator.
The optional `rounds` argument controls only the eager stress phase.

A successful run ends with:

```text
PASS: 64 stress rounds, 24 graph replays, 24 interleaved eager broadcasts, both roots, in-place and out-of-place
```

## Verify the CE path

A passing stress test confirms data correctness and compute overlap, but does
not by itself prove CE selection. With Asight Systems available, collect a trace
for each MPI rank using the same environment:

```sh
timeout 120s mpirun -np 2 -x LD_LIBRARY_PATH -x PCCL_CHECK_POINTERS \
  -x PCCL_CTA_POLICY="$PCCL_CTA_POLICY_ZERO" \
  asys profile -t hggc \
  -o 'tests/ce_broadcast_test/build/ce-broadcast-rank%q{OMPI_COMM_WORLD_RANK}' \
  tests/ce_broadcast_test/build/ce_broadcast_stress_test 8
```

Inspect the device timeline for peer DMA during `holdCompute`, with a
`gpuBarrier` before and after the CE transfer on each rank and no ordinary
Broadcast communication kernel.
