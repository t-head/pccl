<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Read one integer from a peer

This example runs on two PPUs in one load/store accessible (LSA) team. Each rank
publishes its LSA rank in one word and reads its neighbor's word into a second one.
The [host launcher and C++ kernel](main.cu) and the [IR caller](peer_ir.cu) use the same
memory layout and result check.

1. Each host rank allocates two integers with `pcclMemAlloc`, registers the allocation with
   `pcclCommWindowRegister`, and initializes it to `{lsaRank, -1}`. All ranks register in the same order.
2. Each rank requests one LSA barrier with `pcclDevCommCreate` and launches one CTA.
   The kernel takes `pcclDevComm` and `pcclWindow_t` by value. The host launch argument array holds their addresses.
3. All threads enter the first barrier. One thread reads byte offset zero on the next LSA rank with
   `pcclGetLsaPointer` and writes to byte offset `sizeof(int)` locally with `pcclGetLocalPointer`.
   The second barrier completes the peer reads before any rank can free its registered memory.
4. Each host waits for its stream, copies back the result, destroys the DevComm,
   deregisters the window and frees the allocation. A mismatched value exits with an error.

## Build and run

Run these commands from the repository root with the SAIL SDK environment loaded.
Choose one target for the device bitcode and the caller. The default is `ppu_15` (M890P).
For V900P use `ppu_17` with an SDK that supports it. Use separate output directories
when keeping multiple architectures, since the output filenames are fixed.

```sh
arch=ppu_15
example=docs/examples/06_device_api/04_lsa_peer_read
make -j8 ir.build PPU_ARCHS="$arch" BITCODE_LIB_ARCH="$arch"
export LD_LIBRARY_PATH="$PWD/build/lib:$PPU_SDK/lib:${LD_LIBRARY_PATH:-}"
make -C "$example" test PPU_ARCHS="$arch"
make -C "$example" test-ir BITCODE_LIB_ARCH="$arch"
```

The default launcher uses two pthreads. For two processes use `MPI=1` and, if needed,
`MPI_HOME=/path/to/mpi` on the example make command. The launcher is relinked when
switching modes. For a C++-only build, use the regular PCCL build followed by
`./docs/build_examples.sh --example lsa_peer_read`.

The expected lines can appear in either order.

```text
LSA rank 0 read 1
LSA rank 1 read 0
```

## What the IR target links

`make ir.build` builds PCCL from source first. Alternatively, add `EMIT_LLVM_IR=1` to the
default make or install command. With `BUILDDIR=/path/to/out`, set `PCCL_HOME=/path/to/out`
on the example make command and put that directory's `lib` first in `LD_LIBRARY_PATH`.
`make ir.clean` removes only the IR outputs from the selected build directory.

| Device frontend | Declaration header | Library | C symbols |
| --- | --- | --- | --- |
| SAIL C++ | `pccl_device_wrapper.h` | `libpccl_device.bc` | `pccl*` |
| SAIL CUDA compatibility | `nccl_device_wrapper.h` | `libnccl_device.bc` | `nccl*` |

Both variants use the PPU calling convention. The compatibility header expects the
corresponding `nccl.h` and `nccl_device/` declaration tree on the frontend's include path.
Use a matching PCCL host library to create the handles. Device symbol compatibility does
not extend the host runtime's accepted NCCL versions. Treat DevComm, window and session
internals as opaque. PPU restrictions such as lack of multimem still apply.

1. `make -C "$example" ir BITCODE_LIB_ARCH="$arch"` builds the host launcher and a separate
   kernel image. The kernel includes only the wrapper declaration view. Compile with
   `-D__clang_llvm_bitcode_lib__` to enable the C names. Keep the implementation headers
   out of this translation unit.
2. `llvm-link --only-needed` imports the referenced definitions into `linked.bc`.
   `hgcc --hgbin` generates `peer.hgbin`. Use the SDK LLVM major selected by `hgcc`
   for the target. Multi-version SDKs may select different tools for different architectures.
3. The host loads the image and launches `readNextRank`. The kernel takes the address of
   its own DevComm argument for pointer-based accessors. Each thread allocates aligned
   session storage. This one-shot example uses a fresh barrier for each launch because the
   upstream IR interface has no session destructor to persist the LSA epoch.

To inspect the link, use the matching SDK's `llvm-dis` on `peer.bc` and `linked.bc`.
For example, `pcclTeamLsa` and `pcclLsaBarrierSessionSync` should change from declarations
to definitions. Generating the image directly from `peer.bc` should fail on unresolved
device calls. The library's intermediate IR and export list are in `build/obj/llvm_ir/`.

## Check the CUDA compatibility spelling

For an independent device-side check, point `NCCL_INCLUDE` at a compatible declaration
tree (for example the generated headers for NCCL v2.30.7-1). On M890P with SAIL SDK
2.2.2 the SDK compatibility compiler maps `sm_89` to `ppu_15`. Run this from the
repository root after the native IR build. The same PCCL launcher loads both images.

```sh
tmp=$(mktemp -d)
sed -e 's/pccl/nccl/g' -e 's/hggc::/cuda::/g' "$example/peer_ir.cu" > "$tmp/caller.cu"
"$PPU_SDK/CUDA_SDK/bin/nvcc" -arch=sm_89 --bc -std=c++17 -DNCCL_OS_LINUX \
  -D__clang_llvm_bitcode_lib__ -Ibuild/include -I"$NCCL_INCLUDE" "$tmp/caller.cu" -o "$tmp/caller.bc"
"$PPU_SDK/bin/llvm-link" --only-needed "$tmp/caller.bc" build/lib/libnccl_device.bc -o "$tmp/linked.bc"
"$PPU_SDK/bin/hgcc" -arch=ppu_15 --hgbin "$tmp/linked.bc" -o "$tmp/peer.hgbin"
NTHREADS=2 "$example/lsa_peer_read_ir" "$tmp/peer.hgbin"
```
