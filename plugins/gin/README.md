# Bundled GIN plugins

GIN host plugins are built with PCCL and placed in `build/lib/`.
`troce/` and `eic/` export `pcclGinPlugin_v13` from
`libpccl-gin-troce.so` and `libpccl-gin-eic.so`, respectively.

These plugins reuse PCCL internal IB helpers and must be built and shipped with
that PCCL version. They do not provide an independent cross-version ABI for
those internal dependencies. Shared IB device state remains owned by `libpccl`.
Device implementations remain in the installed PCCL device headers.

The default search order is `libpccl-gin.so`, `libpccl-gin-troce.so`,
`libpccl-gin-eic.so`, GIN support from the NET plugin, then internal IB. An explicit `PCCL_GIN_PLUGIN`
list replaces the default library candidates; the existing NET discovery
remains active. `PCCL_GIN_PLUGIN=troce` selects the TROCE library explicitly.
The library must be on the dynamic loader search path, as with other plugins.

## EIC GPU windows

Select the backend with `PCCL_GIN_PLUGIN=eic` and EIC HCAs with `PCCL_IB_HCA`.
The plugin requires the GPU peer-memory module (`alixpu_peermem`) and uses
virtual-address registration through libfic2. A single GPU allocation can
have a contiguous virtual address range backed by discontiguous physical
pages. On the stock EIC SOE path, one MR can map up to 16,384 such 4 KiB
pages (64 MiB for a page-aligned range). The plugin registers successive
slices of up to 64 MiB minus 4 KiB so even an unaligned slice fits in one
MR. A transfer crossing a source or destination MR boundary uses separate
WQEs with the corresponding local and remote keys.

Each rank's public GIN window must fit within one underlying GPU allocation.
If any rank spans several allocations, registration returns
`ncclInvalidArgument` on all ranks. EIC does not advertise DMA-BUF registration.

A positive `ginQueueDepth` overrides the environment. Zero selects
`PCCL_GIN_EIC_QP_DEPTH`, then `NCCL_GIN_EIC_QP_DEPTH` if unset, then the
default of 1024. Valid requested depths are 1 through 32768. The allocated
send queue has at least 128 slots and rounds up to a power of two.

## EIC doorbell ordering

Within a warp, lanes reserving slots together on one QP for PUT, PutValue
or signal fill their WQEs in parallel. After each writer fences its stores,
the group synchronizes and one lane publishes the contiguous batch. It rings
only through the last explicitly requested position. The group synchronizes
again before continuing to the next segment. GET retains per-lane publication.

Other QPs can ring their doorbells concurrently. A QP's posting lock orders its SQ
and CQ writes across warps. A submitter can cover a newer published request
from another warp, but aggregate-only WQEs remain deferred until a submit,
flush or credit wait covers them. Acknowledgement follows the MMIO store.

CQ waiters on the same QP share the furthest wait target. Each QP's leader
can poll and return its own CQ credits independently.

## EIC traffic class and service level

When `PCCL_IB_TC` is unset or `-1`, EIC uses
`pcclDevCommRequirements_t::ginTrafficClass`, then the communicator's
`trafficClass`, then 0. When `PCCL_IB_SL` is unset or `-1`, EIC uses the
same fallback on InfiniBand and 0 on RoCE. An explicit value, including
0, overrides the fallback for that setting.

On EIC SOE 1.3.9, GPU sends select one of two NIC-configured DSCP slots.
An effective GRH traffic class of 136 through 139 selects slot 1. All other
values select slot 0. The packet marking depends on the NIC's slot values.
Service level is passed to verbs as `ah_attr.sl`. GPU slot selection uses
the traffic class and requires the updated plugin and rebuilt device code.

## EIC completions

EIC uses the default hardware path selection. Each WQE produces a completion
on each endpoint. The device matches each endpoint's CQEs to SQ tickets by
request ID, even when the endpoints report requests in different orders.
Only a continuous prefix of fully completed WQEs can retire. The CQ doorbell
advances over consecutive consumed physical slots. New submissions need
space in both rings.

For GETs, `wait` and synchronous `flush` also wait for a one-byte loopback
RDMA READ per pending local destination. GETs to the same PPU can share one
READ across windows and MRs. Host memory is tracked separately. Each READ
uses the context's self QP to copy one byte from the last GET address for
that destination to registered host memory. The device only publishes
visibility through the first GET still awaiting a readback, exclusive.
Update the EIC plugin and device headers together and rebuild cached kernels.

When either endpoint publishes an error CQE, the GPU checks the error
without waiting for the other endpoint. It prints
the hardware status and reason, QP and CQ numbers, CQ index, request ID and
opcode, then traps the kernel. Unknown statuses retain their raw hexadecimal
value. The host can observe the launch failure at GPU synchronization.

## EIC provider ABI

The queue descriptors and five-argument CQ creation function in
`eic/fic2_abi.h` mirror `providers/fic2/fic2dv.h`. The device SQE/CQE layouts
follow `providers/fic2/fic2_hw.h`. The reference is ali-rdma-core v1.3.9 at
`a5957b7d050ea6c9a79897a11210a0db0c7e7272`. The deployed combination
checked was SOE 1.3.9 with `libfic2.so.1.0.61.0` from
`ibverbs-providers 2601mlnx61.27-1.hpn`. The plugin resolves the provider
function at runtime. Building PCCL does not require those private headers.

To compare a provider checkout with the bundled declarations, run the
following from the PCCL root with `FIC2_SRC` set to the checkout's
`providers/fic2` directory and the verbs development headers installed.
The test checks object size and alignment, field types and offsets, the CQ
function signature, and individual SQE/CQE bits.

```sh
c++ -std=c++17 -Wall -Wextra -Werror -I"$FIC2_SRC" -Isrc/include \
  plugins/gin/eic/tests/fic2_abi.cc -o /tmp/pccl-fic2-abi && /tmp/pccl-fic2-abi
```
