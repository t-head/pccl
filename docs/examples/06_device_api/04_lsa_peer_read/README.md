<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Read one integer from a peer

This example runs on two PPUs in one load/store accessible (LSA) team. Each rank
publishes its LSA rank in one word and reads its neighbor's word into a second one.
The kernel uses the installed `pccl_device.h` C++ interface. [Source](main.cu)

1. Each host rank allocates two integers with `pcclMemAlloc`, registers the allocation with
   `pcclCommWindowRegister`, and initializes it to `{lsaRank, -1}`. All ranks register in the same order.
2. Each rank requests one LSA barrier with `pcclDevCommCreate` and launches one CTA.
   The kernel takes `pcclDevComm` and `pcclWindow_t` by value. The host launch argument array holds their addresses.
3. All threads enter the first barrier. One thread reads byte offset zero on the next LSA rank with
   `pcclGetLsaPointer` and writes to byte offset `sizeof(int)` locally with `pcclGetLocalPointer`.
   The second barrier completes the peer reads before any rank can free its registered memory.
4. Each host waits for its stream, copies back the result, destroys the DevComm,
   deregisters the window and frees the allocation. A mismatched value exits with an error.

From the repository root in a configured SAIL SDK environment with PCCL built in `build/`:

```sh
./docs/build_examples.sh --example lsa_peer_read
NTHREADS=2 ./docs/examples/06_device_api/04_lsa_peer_read/lsa_peer_read
```

For one MPI process per device, rebuild the executable when switching launchers.

```sh
./docs/build_examples.sh --example lsa_peer_read --use_mpi --rebuild
mpirun -np 2 ./docs/examples/06_device_api/04_lsa_peer_read/lsa_peer_read
```

The expected lines can appear in either order.

```text
LSA rank 0 read 1
LSA rank 1 read 0
```
