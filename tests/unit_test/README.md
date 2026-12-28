# Unit Test

## Overview

This directory contains unit tests for PCCL (PPU Collective Communication Library). The test suite includes:

- **Collective Operations Tests** (`collPcclUnitTest`): Verify PCCL collective primitives with various test modes.
- **Send/Recv Tests** (`sendRecvPcclUnitTest`): Test point-to-point communication with pcclSend/pcclRecv, supporting both single-thread and multi-threaded execution modes.
- **HGGC Graph Tests** (`hggcGraphUnitTest`): Validate HGGC graph integration with PCCL collective operations, including graph capture, task composition, and event-based synchronization.
- **Communicator Abort Tests** (`pcclCommAbortTest`): Test communicator lifecycle with abort functionality at different execution stages and memory leak detection.
- **Communicator Shrink Tests** (`pcclCommShrinkTest`): Test selective rank exclusion and communicator resizing with configurable resource sharing.
- **Communicator Grow Tests** (`pcclCommGrowTest`): Verify `pcclCommGetUniqueId()`, communicator growth, and communication after parent destruction.
- **Communicator Revoke Tests** (`pcclCommRevokeTest`): Verify revocation of idle or active communicators and recovery through shrink.
- **Grouped symmetric collectives** (`pcclSymkGroupTest`) verify multi-rank dispatch, results and graph replay.
- **Group Simulation Tests** (`pcclGroupSimulateEndTest`): Estimate collective operation performance without actual execution across multiple processes.
- **Memory Management Tests** (`pcclCommMemManagerTest`): Verify communicator memory suspension/resumption with `pcclCommSuspend()`, `pcclCommResume()`, and `pcclCommMemStats()`.

## Build

```shell
source /usr/local/PPU_SDK/envsetup.sh     # or your SDK path

# Option 1: Compile pccl and all unit tests
cd pccl && ./build.sh --use_sdk --enable_tests

# Option 2: Use pccl release artifact to build unit_test standalone
source your_path_to_pccl/envsetup.sh
cd pccl/tests/unit_test && ./build.sh
```

### Build Options

- `--use_mpi` Enable multi-process MPI support for distributed testing (optional)
- `--build_type dbg` Compile debug version with detailed logging (optional)

## Usage

### Grouped symmetric collectives

Build with `--use_mpi`. Run on one host with symmetric window support and one
device per MPI rank. The default test accepts 2 to 8 ranks.

```sh
mpirun -np 4 ./build/pcclSymkGroupTest
```

The test selects the bulk AllGather, AllReduce and ReduceScatter kernels,
requests four CTAs by default (override with `PCCL_SYM_CTAS`) and sets a 1 KiB work budget. Rank zero verifies the
selected kernel and work counts for each eager and captured submission.
Run with the same driver capability on all ranks. Rank zero expects HGGC
driver 7.1 or later to batch three works and split nine into seven and two.
Earlier or unknown versions must schedule one work per launch.
Every rank checks the results and guards for independent in-place and
out-of-place buffers, an empty call and two replays with different inputs.
A missing or unexpected launch or a numerical mismatch returns a nonzero
exit status. No manual log check is needed.

On four ranks with switched ICN, leave kernel overrides unset and run the
automatic selection case. Each of two independent 32 KiB FP32 Sum AllReduces
must produce its own LL plan, including when batching is available.

```sh
mpirun -np 4 ./build/pcclSymkGroupTest --auto-ll
```

Run the mixed-alignment hierarchical AllGather case with 8 or 16 ranks.
Sixteen ranks also exercise forwarding between groups. The existing
`PCCL_SYM_KERNEL=AllGather_ST_2D` selector also works.

```sh
mpirun -np 8 ./build/pcclSymkGroupTest --st-2d
```

### Single Process PCCL Collective Kernel Test

#### Examples

Run on 2 devices (num_gpus=2), launch `AllReduce` kernel on these devices to calculate all reduce result of 32 (num_elems=32) float (dtype=float) numbers.

```Shell
./build/collPcclUnitTest --coll_type=AllReduce --num_gpus=2 --num_elems=32 --dtype=float
```

#### Arguments

Type `./build/collPcclUnitTest --help` to query all help information.

- kernel type
  - `coll_type=AllReduce`
  - `coll_type=BroadCast`
  - `coll_type=AllGather`
  - `coll_type=Reduce`
  - `coll_type=ReduceScatter`
  - `coll_type=AlltoAll`
  - `coll_type=AlltoAllArray`
- data type
  - `dtype=float`
  - `dtype=half`
  - `dtype=int8`
  - `dtype=double`
- number of devices
  - `num_gpus=<INTEGER>`
### Single Process PCCL SendRecv Kernel Test

#### Examples

Device 0 send 32 (num_elems=32) float numbers to device 1 by `pcclSend`, device 1 receive 32 float numbers from device 0 by `pcclRecv`. `pcclSend` and `pcclRecv` are wrapped in PCCL group.

```Shell
./build/sendRecvPcclUnitTest --num_elems=32
```

#### Arguments

Type `./build/sendRecvPcclUnitTest --help` to query all help information.

- execution mode
  - `mode=single` single-thread Group API mode (default)
  - `mode=thread` multi-threaded mode with barrier synchronization
- number of float elements
  - `num_elems=32` fixed element count (default)
  - `min_num_elems=<INT>` minimum for random range testing
  - `max_num_elems=<INT>` maximum for random range testing
- iteration count for stress testing
  - `num_iterations=<INT>`
- starting device ID
  - `start_dev_id=<INT>` (default 0)

### GIN-only Window Test

Build with `--use_mpi` and run two ranks. Each rank uses its node-local MPI rank as the device index.
The test skips communicators without full GIN connectivity. It checks registration before and
after GIN activation, shared subwindow mappings, same-address lookup, partial cache hits and a
bidirectional transfer. It also creates an LSA-only device communicator after GIN activation.
On systems with host RMA, it checks a successful put to a symmetric window and rejection of
the same put to a GIN-only window. With host memory import, elastic registration and DMA-BUF
support, use `--host` to check a transfer across a segment boundary into an imported host
subwindow and lookup page reuse after freeing a segment table.

```shell
mpirun -np 2 ./build/pcclGinWindowTest
PCCL_DMABUF_ENABLE=1 PCCL_ELASTIC_BUFFER_REGISTER=1 mpirun -np 2 ./build/pcclGinWindowTest --host
```

### PCCL Group Simulation Test

Estimate the time a group of collectives would take by `pcclGroupSimulateEnd()`
instead of really running them. All ops given by `--op_list` are enqueued into a
single `pcclGroupStart()`/`pcclGroupSimulateEnd()` scope. Note that the current
implementation only returns the estimated time of the **last** collective op in
the group.

#### Examples

Simulate a single `AllReduce` on 4 devices (num_gpus=4) for 32B ~ 1KB, growing by
a factor of 4 each step.

```Shell
./build/pcclGroupSimulateEndTest -g 4 --op_list all_reduce -b 32 -e 1024 -f 4
```

Simulate three collectives sharing one group scope. Only the estimated time of
the last op (`reduce_scatter`) in the group is returned per size.

```Shell
./build/pcclGroupSimulateEndTest -g 4 --op_list all_reduce,all_gather,reduce_scatter -b 32 -e 1024 -f 4
```

Launch 2 processes, each managing 4 devices (8 ranks in total), to simulate the
same group across processes/nodes. Requires building with `--use_mpi`.

```Shell
mpirun -np 2 ./build/pcclGroupSimulateEndTest -g 4 --op_list all_reduce,all_gather -b 32 -e 1024 -f 4
```

Launch one process on each of 2 hosts, each managing 8 devices (16 ranks in
total), to simulate the group across nodes. Before executing this command, you
need to modify `hosts.cfg` to add hosts' ip addresses and slots of each host,
and make sure the binary and libraries are visible at the same path on every
host (or exported to remote processes via `-x LD_LIBRARY_PATH`).

```Shell
mpirun -np 2 -npernode 1 --hostfile ./hosts.cfg -x LD_LIBRARY_PATH ./build/pcclGroupSimulateEndTest -g 8 --op_list all_reduce,all_gather -b 32 -e 1024 -f 4
```

Alternatively launch one process per device (2 hosts * 8 processes * 1 device,
also 16 ranks in total).

```Shell
mpirun -np 16 -npernode 8 --hostfile ./hosts.cfg -x LD_LIBRARY_PATH ./build/pcclGroupSimulateEndTest -g 1 --op_list all_reduce,all_gather -b 32 -e 1024 -f 4
```

In both cases nRanks equals `np * num_gpus`. Processes on the same host select
disjoint devices based on a host hash, so `npernode * num_gpus` must not exceed
the number of devices visible on each host.

#### Arguments

Type `./build/pcclGroupSimulateEndTest --help` to query all help information.

- collective ops placed into one group scope, comma separated
  - `--op_list all_reduce,all_gather,reduce_scatter,broadcast,reduce`
- number of local devices per process
  - `-g,--num_gpus=<INTEGER>`
- data type
  - `-d,--data_type=float` also accepts int8/uint8/int32/uint32/int64/uint64/half/double/bfloat16/fp8_e4m3/fp8_e5m2
- data size range in bytes and the multiplication factor between sizes.
  `-b` and `-e` accept optional K/M/G suffixes (powers of 1024), e.g. `128K`
  means 128*1024 bytes
  - `-b,--begin_size=<SIZE>` `-e,--end_size=<SIZE>` `-f,--step_factor=<INTEGER>`
- root rank used by `broadcast`/`reduce`
  - `-r,--root=<INTEGER>`

### PCCL Communicator Memory Manager Test

Verify `pcclCommSuspend()` / `pcclCommResume()` / `pcclCommMemStats()` with
one process and one thread per device; thread `i` owns rank `i` on device `i`.
Each rank runs a warm-up `AllReduce`, then repeats a suspend/resume cycle
`--iters` times. Every cycle suspends the communicator with `PCCL_SUSPEND_MEM`,
checks that free device memory grows by about the suspendable bytes, checks
that a duplicate suspend and a resume on an active communicator both return
`pcclInvalidUsage`, resumes, and runs an `AllReduce` with new input to prove
the communicator still works. The tracked byte counters must stay unchanged
across all cycles.

#### Examples

Run on 2 devices (ngpus=2), 10 suspend/resume cycles (iters=10), each
`AllReduce` operates on 1 GiB of floats (count=268435456).

```Shell
./build/pcclCommMemManagerTest --ngpus=2 --iters=10 --count=268435456
```

Run on 4 devices, 5 cycles, 4 GiB buffers, and print detailed memory tables for
the first 2 cycles.

```Shell
./build/pcclCommMemManagerTest -g 4 -i 5 -n 1073741824 -p 2
```

#### Output

The test prints two tables per cycle, with cycle numbers starting at 1. Each table has one row per rank.

**Tracked memory table** shows the byte counters returned by `pcclCommMemStats()` (sampled before suspend):

```
Cycle 1/2: tracked memory per rank (KiB, sampled before suspend):
----------------------------------------------------------------------------
| rank # |     total KiB | suspendable KiB (offload+scr) |     persist KiB |
----------------------------------------------------------------------------
|      0 |        413718 |                        344064 |           69654 |
|      1 |        413718 |                        344064 |           69654 |
----------------------------------------------------------------------------
```

**Suspend/resume table** compares manager-reported suspendable bytes to the runtime free-memory changes:

```
Cycle 1/2: suspendable memory, manager (pcclCommMemStats) vs runtime (hggcMemGetInfo) (KiB):
  freed = free after suspend - free before suspend, used = free while suspended - free after resume,
  diff = runtime - manager
---------------------------------------------------------------------------------------------------
| rank # | manager KiB | suspend freed KiB | suspend diff KiB | resume used KiB | resume diff KiB |
---------------------------------------------------------------------------------------------------
|      0 |      344064 |            342608 |            -1456 |          342720 |           -1344 |
|      1 |      344064 |            342604 |            -1460 |          342720 |           -1344 |
---------------------------------------------------------------------------------------------------
```

Where:
- `manager KiB` suspendable bytes reported by `pcclCommMemStats()`
- `suspend freed KiB` free memory after suspend - free memory before suspend
- `suspend diff KiB` `suspend freed KiB` - `manager KiB`
- `resume used KiB` free memory while suspended - free memory after resume
- `resume diff KiB` `resume used KiB` - `manager KiB`

A diff close to `0` means the runtime released and mapped again what the
manager reports; it is usually slightly negative because of allocator
granularity. The test requires `suspend freed KiB` to be at least half of
`manager KiB`.

#### Arguments

Type `./build/pcclCommMemManagerTest --help` to query all help information.

- number of float elements per `AllReduce` buffer
  - `-n,--count=<INTEGER>` default `1073741824` (4 GiB per buffer)
- number of devices, one thread and one rank per device
  - `-g,--ngpus=<INTEGER>` default `2`
- number of suspend/resume cycles
  - `-i,--iters=<INTEGER>` default `10`
- number of leading cycles whose tables are printed; `0` disables them, values above `--iters` are capped
  - `-p,--print-cycles=<INTEGER>` default `1`

### PCCL Communicator Grow Test

Requires building with `--use_mpi`. Each MPI process owns one device. The first
`old_ranks` processes create a parent communicator and verify an `AllReduce`.
One parent rank generates the grow ID with `pcclCommGetUniqueId()`; MPI distributes
it to the new ranks. After Grow completes, the test checks the new rank, size, and
device, destroys the parent, and verifies another `AllReduce` on the new group.

#### Examples

Grow a single-rank communicator to 2 ranks:

```Shell
mpirun -np 2 ./build/pcclCommGrowTest --old_ranks=1
```

Grow from 2 to 4 ranks with rank 1 generating the ID, using nonblocking
communicators for 5 cycles:

```Shell
mpirun -np 4 ./build/pcclCommGrowTest --old_ranks=2 --root=1 --blocking=0 --iters=5
```

#### Arguments

- `-n,--old_ranks=<INTEGER>` Parent size, default `1`; must be smaller than the MPI size.
- `-r,--root=<INTEGER>` Parent rank generating the grow ID, default `0`.
- `-b,--blocking=<0|1>` Communicator blocking mode, default `1`.
- `-s,--split_share=<0|1>` Parent `splitShare` setting, default `0`.
- `-i,--iters=<INTEGER>` Number of init/grow/destroy cycles, default `1`.
- `-t,--timeout=<SECONDS>` Timeout for the whole test, default `120`.

### PCCL Communicator Revoke Test

Requires building with `--use_mpi` and at least 2 processes, one device per process.
After a warm-up `AllReduce`, one rank skips the next collective while the remaining
ranks launch it. The test checks that their streams are not ready, calls Revoke,
waits for completion, and checks that a new `AllReduce` returns `pcclInvalidUsage`
and a second Revoke returns `pcclInvalidArgument`.
The surviving ranks then Shrink out the absent rank, destroy the parent, and verify
an `AllReduce` on the reduced group. The absent rank stays available for MPI
coordination and releases its communicator with Abort after Shrink completes.

`--in_flight=0` skips the pending collective and tests Revoke on idle communicators.
`shrink_share` is set on the parent before initialization. Nonblocking Revoke and
Shrink are polled on the parent before using the new communicator.

#### Examples

Revoke on 3 of 4 ranks and recover with Shrink:

```Shell
mpirun -np 4 ./build/pcclCommRevokeTest
```

Exclude rank 1, use nonblocking communicators with parent `shrinkShare=1`, and
repeat 5 times:

```Shell
mpirun -np 4 ./build/pcclCommRevokeTest --exclude_rank=1 --blocking=0 --shrink_share=1 --iters=5
```

#### Arguments

- `-r,--exclude_rank=<INTEGER>` Rank skipping Revoke and Shrink, default: last rank.
- `-b,--blocking=<0|1>` Communicator blocking mode, default `1`.
- `-s,--shrink_share=<0|1>` Parent `shrinkShare` setting, default `0`.
- `-f,--in_flight=<0|1>` Leave an `AllReduce` pending before Revoke, default `1`.
- `-i,--iters=<INTEGER>` Number of init/revoke/shrink/destroy cycles, default `1`.
- `-t,--timeout=<SECONDS>` Timeout for the whole test, default `120`.

Both tests exit with a nonzero status on a timeout, API error, or incorrect result.
They use `int32` sums over 1024 elements and check every output element.
Run with external kernels disabled (`PCCL_ENABLE_EXT_KERNEL=0`).

## bench_oki ICN benchmark

See [bench_oki documentation](docs/bench_oki.md) for build instructions,
parameters, timing modes, validation, and automated bandwidth comparisons.

## Unified GTest Entry (`pcclUnitTest`)

Single-node Smoke, PR Checkin, and Daily unit tests are driven by the unified
GTest entry `build/pcclUnitTest` under `src/gtest/` (`runner.{h,cc}`,
`checkin_tests.cc`, `daily_tests.cc`). To add a new single-node CI test,
register it in `checkin_tests.cc` or `daily_tests.cc` using the
`<Stage>_<Category>_<Cards>Card` suite naming convention (e.g.,
`Checkin_Coll_4Card`, `Daily_Graph_8Card`); CI picks it up automatically via
fixed `--gtest_filter` entries without editing `.github/` test lists.
Multi-node tests remain standalone.

### Launch ordering tests

Run the following commands from the repository root after building with
`./build.sh --enable_tests`. The host test uses HGGC doubles and runs the
70 combinations of ordering, launch mode and race diagnostics in separate
processes so that cached parameters do not leak between cases.

```sh
build/pcclUnitTest --gtest_filter='LaunchRace_Host.*' --verbose
```

The GTest runner uses the prebuilt `pcclLaunchRaceTest` and its Python 3
driver in the same directory. For a standalone host run, only Python 3,
the source tree and a C++17 compiler are required.

```sh
python3 tests/launch_race_test.py
python3 tests/launch_race_test.py --sanitize address,undefined
python3 tests/launch_race_test.py --sanitize thread
```

For the two-device tests, source the SDK environment and select two idle
devices. The runner maps logical devices 0 and 1 to the first two entries
of `HGGC_VISIBLE_DEVICES` and runs each case in a new process.

```sh
export LD_LIBRARY_PATH="$PWD/build/lib:$LD_LIBRARY_PATH"
HGGC_VISIBLE_DEVICES=0,1 build/pcclUnitTest --cards=2 --gtest_filter='LaunchOrder_2Card.*'
```

`GraphOff` holds the first stream and checks that the second can finish
independently within 250 ms. Verify that this control passes on the same
devices before interpreting `GraphOn` (ordered graph replay and ordinary
launches) and `MixedOn` (ordered AllReduce and Send/Recv). Run both the
host and device suites with `--gtest_filter='Launch*'`.
