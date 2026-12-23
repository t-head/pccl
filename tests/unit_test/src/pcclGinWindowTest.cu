/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <mpi.h>
#include <hggc.h>
#include <hggc_runtime.h>
#include <pccl.h>
#include <pccl_device.h>

// Existing device programs read these fields at fixed offsets.
static_assert(sizeof(pcclWindow_vidmem) == 88 && offsetof(pcclWindow_vidmem, ginOffset4K) == 32 &&
              offsetof(pcclWindow_vidmem, ginWins) == 40 && offsetof(pcclWindow_vidmem, ginMultiSegmentWins) == 72,
              "GIN window ABI");

#define CHECK(expr) do {                                                      \
  if (!(expr)) {                                                              \
    fprintf(stderr, "Rank %d, line %d: %s failed\n", rank, __LINE__, #expr);  \
    MPI_Abort(MPI_COMM_WORLD, 1);                                             \
  }                                                                           \
} while (0)

static constexpr size_t bytes = PCCL_WIN_REQUIRED_ALIGNMENT;
static constexpr size_t windowSize = 2 * bytes;

__global__ void lookup(pcclDevComm comm, void* data) {
  auto found = pcclFindWindow(pcclCoopThread{}, comm, static_cast<char*>(data) + bytes);
  *static_cast<pcclWindow_t*>(data) = found;
}

static void checkLookup(int rank, const pcclDevComm& dev, void* data, pcclWindow_t expected) {
  lookup<<<1, 1>>>(dev, data);
  CHECK(hggcGetLastError() == hggcSuccess);
  pcclWindow_t result = nullptr;
  CHECK(hggcMemcpy(&result, data, sizeof(result), hggcMemcpyDeviceToHost) == hggcSuccess);
  CHECK(result == expected);
}

__global__ void exchange(pcclDevComm comm, pcclWindow_t win) {
  pcclGin gin(comm, 0);
  auto coop = pcclCoopThread{};
  gin.put(pcclTeamWorld(comm), 1 - comm.rank, win, bytes, win, 0, bytes,
          pcclGin_SignalInc{0}, pcclGin_None{}, coop);
  gin.waitSignal(coop, 0, 1);
  gin.flush(coop);
}

static void checkWindows(int rank, pcclComm_t comm, bool hostRma) {
  void* data = nullptr;
  CHECK(pcclMemAlloc(&data, windowSize) == pcclSuccess);
  pcclDevCommRequirements_t req = PCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.ginConnectionType = PCCL_GIN_CONNECTION_FULL;
  req.ginContextCount = req.ginSignalCount = 1;

  // A failed group must not replay the remaining registration or device
  // communicator creation on the next call. Use distinct output slots.
  pcclWindow_t bad = nullptr, pending = nullptr;
  pcclDevComm abandoned{};
  CHECK(pcclGroupStart() == pcclSuccess);
  CHECK(pcclCommWindowRegister(comm, data, windowSize, &bad, rank ? PCCL_WIN_DEFAULT : PCCL_WIN_GIN_ONLY) == pcclSuccess);
  CHECK(pcclCommWindowRegister(comm, data, windowSize, &pending, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  CHECK(pcclDevCommCreate(comm, &req, &abandoned) == pcclSuccess);
  CHECK(pcclGroupEnd() == pcclInvalidUsage);
  CHECK(!bad && !pending && !abandoned.ginContextCount);

  CHECK(pcclGroupStart() == pcclSuccess);
  if (rank) CHECK(pcclCommWindowRegister(comm, data, windowSize, &pending, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  CHECK(pcclDevCommCreate(comm, &req, &abandoned) == pcclSuccess);
  CHECK(pcclGroupEnd() == pcclInvalidUsage);
  CHECK(!pending && !abandoned.ginContextCount);

  // At a batch boundary one rank still has another window to register.
  // Neither rank may publish any of the matching prefix.
  pcclWindow_t batch[33] = {};
  CHECK(pcclGroupStart() == pcclSuccess);
  for (int i = 0; i < 32 + rank; i++) {
    CHECK(pcclCommWindowRegister(comm, data, windowSize, &batch[i], PCCL_WIN_GIN_ONLY) == pcclSuccess);
  }
  CHECK(pcclGroupEnd() == pcclInvalidUsage);
  for (auto win : batch) CHECK(!win);

  // Only one rank retains the original registration. A fresh registration
  // succeeds, but activating GIN must fail until both registries agree.
  pcclWindow_t original = nullptr, gin = nullptr, ordinary = nullptr;
  CHECK(pcclCommWindowRegister(comm, data, windowSize, &original, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  CHECK(original && !bad && !pending && !abandoned.ginContextCount);
  if (rank == 0) CHECK(pcclCommWindowDeregister(comm, original) == pcclSuccess);
  CHECK(pcclCommWindowRegister(comm, data, windowSize, &gin, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  pcclDevComm dev{};
  CHECK(pcclDevCommCreate(comm, &req, &dev) == pcclInvalidUsage);
  if (rank == 1) CHECK(pcclCommWindowDeregister(comm, original) == pcclSuccess);
  CHECK(pcclDevCommCreate(comm, &req, &dev) == pcclSuccess);

  // Mixing registration modes must fail before lazy symmetric initialization.
  CHECK(pcclCommWindowRegister(comm, data, windowSize, &bad,
                               rank ? PCCL_WIN_COLL_SYMMETRIC : PCCL_WIN_GIN_ONLY) == pcclInvalidUsage);
  CHECK(!bad);
  CHECK(pcclCommWindowRegister(comm, data, windowSize, &bad,
                               PCCL_WIN_COLL_SYMMETRIC | PCCL_WIN_GIN_ONLY) == pcclInvalidArgument);
  CHECK(!bad);

  // Implicit device lookup must select the ordinary window in both orders.
  int flags = hostRma ? PCCL_WIN_COLL_SYMMETRIC : PCCL_WIN_DEFAULT;
  CHECK(pcclCommWindowRegister(comm, data, windowSize, &ordinary, flags) == pcclSuccess);
  CHECK(ordinary && gin && ordinary != gin);
  checkLookup(rank, dev, data, ordinary);
  CHECK(pcclCommWindowDeregister(comm, gin) == pcclSuccess);
  checkLookup(rank, dev, data, ordinary);
  void* alias = nullptr;
  CHECK(pcclGetPeerDevicePointer(ordinary, 0, rank, &alias) == pcclSuccess && alias);
  CHECK(pcclCommWindowRegister(comm, data, windowSize, &gin, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  checkLookup(rank, dev, data, ordinary);
  CHECK(pcclGetLsaDevicePointer(gin, 0, dev.lsaRank, &alias) == pcclInvalidUsage);
  CHECK(pcclGetPeerDevicePointer(gin, 0, rank, &alias) == pcclInvalidUsage);
  if (hostRma) {
    CHECK(pcclPutSignal(data, 1, pcclUint32, 1 - rank, gin, bytes, 0, 0, 0, comm, nullptr) == pcclInvalidArgument);
  }
  CHECK(pcclCommWindowDeregister(comm, ordinary) == pcclSuccess);

  checkLookup(rank, dev, data, gin);

  // A partial cache hit must leave the old window usable after both new
  // references are released.
  void* other = data;
  if (rank == 1) CHECK(pcclMemAlloc(&other, windowSize) == pcclSuccess);
  pcclWindow_t second = nullptr, third = nullptr;
  CHECK(pcclCommWindowRegister(comm, other, windowSize, &second, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  CHECK(pcclCommWindowRegister(comm, other, windowSize, &third, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  CHECK(pcclCommWindowDeregister(comm, second) == pcclSuccess);
  CHECK(pcclCommWindowDeregister(comm, third) == pcclSuccess);
  if (rank == 1) CHECK(pcclMemFree(other) == pcclSuccess);

  unsigned char input[bytes], output[bytes];
  for (size_t i = 0; i < bytes; i++) input[i] = (i + 17 * rank) % 251;
  CHECK(hggcMemcpy(data, input, bytes, hggcMemcpyHostToDevice) == hggcSuccess);
  CHECK(hggcMemset(static_cast<char*>(data) + bytes, 0, bytes) == hggcSuccess);
  CHECK(hggcDeviceSynchronize() == hggcSuccess);
  CHECK(MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS);
  exchange<<<1, 1>>>(dev, gin);
  CHECK(hggcGetLastError() == hggcSuccess);
  CHECK(hggcDeviceSynchronize() == hggcSuccess);
  CHECK(hggcMemcpy(output, static_cast<char*>(data) + bytes, bytes, hggcMemcpyDeviceToHost) == hggcSuccess);
  for (size_t i = 0; i < bytes; i++) CHECK(output[i] == (i + 17 * (1 - rank)) % 251);
  CHECK(MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS);
  CHECK(pcclCommWindowDeregister(comm, gin) == pcclSuccess);
  CHECK(pcclDevCommDestroy(comm, &dev) == pcclSuccess);

  // Both ranks participate in this group, but only one queues a window.
  // Neither may start the suspend or retain it for the next group.
  CHECK(pcclGroupStart() == pcclSuccess);
  CHECK(pcclCommSuspend(comm, PCCL_SUSPEND_MEM) == pcclSuccess);
  if (rank) CHECK(pcclCommWindowRegister(comm, data, windowSize, &pending, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  CHECK(pcclGroupEnd() == pcclInvalidUsage);
  CHECK(!pending);
  CHECK(pcclCommWindowRegister(comm, data, windowSize, &gin, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  CHECK(pcclCommWindowDeregister(comm, gin) == pcclSuccess);
  CHECK(pcclMemFree(data) == pcclSuccess);
}

__global__ void exchangeMixed(pcclDevComm comm, pcclWindow_t dst, pcclWindow_t src, size_t split) {
  pcclGin gin(comm, 0);
  auto coop = pcclCoopThread{};
  gin.put(pcclTeamWorld(comm), 1 - comm.rank, dst, 0, src, split - bytes / 2, bytes,
          pcclGin_SignalInc{0}, pcclGin_None{}, coop, pcclGin_None{},
          hggc::thread_scope_thread, hggc::thread_scope_device, pcclGinOptFlagsDefault, pcclGin_SegmentMixed{});
  gin.waitSignal(coop, 0, 1);
  gin.flush(coop);
}

static void checkPageReuse(int rank, pcclComm_t comm, const pcclDevComm& dev,
                           HGmemAllocationProp host, HGmemAllocationProp gpu, size_t span) {
  // A 17-segment table and a 32-entry lookup page share a shadow pool size class.
  constexpr int segments = 17;
  HGdeviceptr base;
  CHECK(hgMemAddressReserve(&base, segments * span, span, 0, 0) == HGGC_SUCCESS);
  for (int i = 0; i < segments; i++) {
    HGmemGenericAllocationHandle handle{};
    CHECK(hgMemCreate(&handle, span, i ? &gpu : &host, 0) == HGGC_SUCCESS);
    CHECK(hgMemMap(base + i * span, span, 0, handle, 0) == HGGC_SUCCESS);
    CHECK(hgMemRelease(handle) == HGGC_SUCCESS);
  }
  HGmemAccessDesc access{};
  access.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
  access.location = gpu.location;
  CHECK(hgMemSetAccess(base, segments * span, &access, 1) == HGGC_SUCCESS);
  access.location = host.location;
  CHECK(hgMemSetAccess(base, span, &access, 1) == HGGC_SUCCESS);
  void* data = reinterpret_cast<void*>(base);
  pcclWindow_t many = nullptr;
  CHECK(pcclCommWindowRegister(comm, data, segments * span, &many, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  pcclWindow_vidmem view{};
  CHECK(hggcMemcpy(&view, many, sizeof(view), hggcMemcpyDeviceToHost) == hggcSuccess);
  CHECK(view.numSegments == segments);
  CHECK(pcclCommWindowDeregister(comm, many) == pcclSuccess);

  // Expand the partially filled GIN page using aliases of one short window.
  // Read the new page directly so a stale next pointer is never followed.
  pcclDevCommWindowTable page{};
  CHECK(hggcMemcpy(&page, dev.windowTable, sizeof(page), hggcMemcpyDeviceToHost) == hggcSuccess);
  auto* tail = page.next;
  CHECK(tail);
  CHECK(hggcMemcpy(&page, tail, sizeof(page), hggcMemcpyDeviceToHost) == hggcSuccess);
  CHECK(!page.next);
  pcclWindow_t aliases[32]{};
  CHECK(pcclGroupStart() == pcclSuccess);
  for (auto& alias : aliases) {
    CHECK(pcclCommWindowRegister(comm, data, bytes, &alias, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  }
  CHECK(pcclGroupEnd() == pcclSuccess);
  CHECK(hggcMemcpy(&page, tail, sizeof(page), hggcMemcpyDeviceToHost) == hggcSuccess);
  auto* added = page.next;
  CHECK(added);
  for (auto alias : aliases) CHECK(pcclCommWindowDeregister(comm, alias) == pcclSuccess);
  CHECK(hggcMemcpy(&page, added, sizeof(page), hggcMemcpyDeviceToHost) == hggcSuccess);
  CHECK(!page.next);
  for (const auto& entry : page.entries) CHECK(!entry.base && !entry.size && !entry.window);
  for (int i = 0; i < segments; i++) CHECK(hgMemUnmap(base + i * span, span) == HGGC_SUCCESS);
  CHECK(hgMemAddressFree(base, segments * span) == HGGC_SUCCESS);
}

// Exercise an imported host allocation adjacent to a device allocation.
// Different starting addresses leave the requested size identical across ranks.
static void checkHostWindows(int rank, int device, pcclComm_t comm) {
  HGmemAllocationProp host{}, gpu{};
  host.type = gpu.type = HG_MEM_ALLOCATION_TYPE_PINNED;
  host.requestedHandleTypes = gpu.requestedHandleTypes = HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  host.location.type = HG_MEM_LOCATION_TYPE_HOST_NUMA;
  CHECK(hgDeviceGetAttribute(&host.location.id, HG_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device) == HGGC_SUCCESS);
  if (host.location.id < 0) host.location.id = 0;
  gpu.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
  gpu.location.id = device;
  gpu.allocFlags.gpuDirectRDMACapable = 1;
  size_t hostGran, devGran;
  CHECK(hgMemGetAllocationGranularity(&hostGran, &host, HG_MEM_ALLOC_GRANULARITY_RECOMMENDED) == HGGC_SUCCESS);
  CHECK(hgMemGetAllocationGranularity(&devGran, &gpu, HG_MEM_ALLOC_GRANULARITY_RECOMMENDED) == HGGC_SUCCESS);
  size_t span = hostGran > devGran ? hostGran : devGran;
  CHECK(hostGran && devGran && span > bytes && span % hostGran == 0 && span % devGran == 0);

  HGmemGenericAllocationHandle original{}, imported{}, deviceMem{};
  CHECK(hgMemCreate(&original, 2 * span, &host, 0) == HGGC_SUCCESS);
  int fd = -1;
  CHECK(hgMemExportToShareableHandle(&fd, original, host.requestedHandleTypes, 0) == HGGC_SUCCESS);
  CHECK(hgMemImportFromShareableHandle(&imported, reinterpret_cast<void*>(static_cast<uintptr_t>(fd)),
                                      host.requestedHandleTypes) == HGGC_SUCCESS);
  CHECK(close(fd) == 0);
  CHECK(hgMemCreate(&deviceMem, span, &gpu, 0) == HGGC_SUCCESS);
  HGdeviceptr addr;
  CHECK(hgMemAddressReserve(&addr, 3 * span, span, 0, 0) == HGGC_SUCCESS);
  CHECK(hgMemMap(addr, span, 0, deviceMem, 0) == HGGC_SUCCESS);
  CHECK(hgMemMap(addr + span, 2 * span, 0, imported, 0) == HGGC_SUCCESS);
  HGmemAccessDesc access{};
  access.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
  access.location = gpu.location;
  CHECK(hgMemSetAccess(addr, 3 * span, &access, 1) == HGGC_SUCCESS);
  access.location = host.location;
  CHECK(hgMemSetAccess(addr + span, 2 * span, &access, 1) == HGGC_SUCCESS);

  char* data = reinterpret_cast<char*>(addr);
  pcclWindow_t win = nullptr;
  // First mismatch the segment counts, then start inside the first segment
  // on just one rank. Both peers must reject each incompatible layout.
  CHECK(pcclCommWindowRegister(comm, rank ? data : data + span, 2 * span, &win, PCCL_WIN_GIN_ONLY) == pcclInvalidUsage);
  CHECK(!win);
  CHECK(pcclCommWindowRegister(comm, rank ? data : data + bytes, 2 * span, &win, PCCL_WIN_GIN_ONLY) == pcclInvalidUsage);
  CHECK(!win);

  // Single-segment subwindows must retain their offset and legacy host tag.
  CHECK(pcclCommWindowRegister(comm, data + span + bytes, bytes, &win, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  pcclWindow_vidmem view{};
  CHECK(hggcMemcpy(&view, win, sizeof(view), hggcMemcpyDeviceToHost) == hggcSuccess);
  CHECK(view.numSegments == 1 && view.ginOffset4K == 1);
  pcclSegmentWindow segment{};
  CHECK(hggcMemcpy(&segment, view.ginMultiSegmentWins, sizeof(segment), hggcMemcpyDeviceToHost) == hggcSuccess);
  CHECK(segment.memType == HG_MEM_LOCATION_TYPE_HOST_NUMA);

  // Both windows start one page into their allocation. Read across the
  // segment boundary and write to the single-segment side of a mixed put.
  pcclWindow_t mixed = nullptr;
  CHECK(pcclCommWindowRegister(comm, data + bytes, 2 * span, &mixed, PCCL_WIN_GIN_ONLY) == pcclSuccess);
  pcclDevCommRequirements_t req = PCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.ginConnectionType = PCCL_GIN_CONNECTION_FULL;
  req.ginContextCount = req.ginSignalCount = 1;
  pcclDevComm dev{};
  CHECK(pcclDevCommCreate(comm, &req, &dev) == pcclSuccess);
  unsigned char input[bytes], output[bytes];
  for (size_t i = 0; i < bytes; i++) input[i] = (i + 17 * rank) % 251;
  CHECK(hggcMemcpy(data + span - bytes / 2, input, bytes / 2, hggcMemcpyHostToDevice) == hggcSuccess);
  CHECK(hggcMemcpy(data + span, input + bytes / 2, bytes / 2, hggcMemcpyHostToDevice) == hggcSuccess);
  CHECK(hggcMemset(data + span + bytes, 0, bytes) == hggcSuccess);
  CHECK(hggcDeviceSynchronize() == hggcSuccess);
  CHECK(MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS);
  exchangeMixed<<<1, 1>>>(dev, win, mixed, span - bytes);
  CHECK(hggcGetLastError() == hggcSuccess);
  CHECK(hggcDeviceSynchronize() == hggcSuccess);
  CHECK(hggcMemcpy(output, data + span + bytes, bytes, hggcMemcpyDeviceToHost) == hggcSuccess);
  for (size_t i = 0; i < bytes; i++) CHECK(output[i] == (i + 17 * (1 - rank)) % 251);
  CHECK(hggcMemcpy(output, data + span, bytes / 2, hggcMemcpyDeviceToHost) == hggcSuccess);
  CHECK(memcmp(output, input + bytes / 2, bytes / 2) == 0);
  CHECK(MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS);
  checkPageReuse(rank, comm, dev, host, gpu, span);
  CHECK(pcclDevCommDestroy(comm, &dev) == pcclSuccess);
  CHECK(pcclCommWindowDeregister(comm, mixed) == pcclSuccess);
  CHECK(pcclCommWindowDeregister(comm, win) == pcclSuccess);
  CHECK(hgMemUnmap(addr, span) == HGGC_SUCCESS);
  CHECK(hgMemUnmap(addr + span, 2 * span) == HGGC_SUCCESS);
  CHECK(hgMemAddressFree(addr, 3 * span) == HGGC_SUCCESS);
  CHECK(hgMemRelease(deviceMem) == HGGC_SUCCESS);
  CHECK(hgMemRelease(imported) == HGGC_SUCCESS);
  CHECK(hgMemRelease(original) == HGGC_SUCCESS);
}

// Run both devices in one process so a failed worker would abort its peer.
// With one rank per LSA team, symmetric registration activates GIN lazily.
static void checkSymmetricRetry() {
  const int rank = 0;
  pcclComm_t comm[2]{};
  int devices[] = {0, 1};
  CHECK(pcclCommInitAll(comm, 2, devices) == pcclSuccess);
  void* data[2]{};
  pcclWindow_t pending[2]{}, sym[2]{};
  for (int i = 0; i < 2; i++) {
    CHECK(hggcSetDevice(i) == hggcSuccess);
    CHECK(pcclMemAlloc(&data[i], windowSize) == pcclSuccess);
  }
  CHECK(pcclGroupStart() == pcclSuccess);
  for (int i = 0; i < 2; i++) {
    CHECK(pcclCommWindowRegister(comm[i], data[i], windowSize, &pending[i], PCCL_WIN_GIN_ONLY) == pcclSuccess);
  }
  CHECK(pcclGroupEnd() == pcclSuccess);
  CHECK(pcclCommWindowDeregister(comm[0], pending[0]) == pcclSuccess);
  for (int attempt = 0; attempt < 2; attempt++) {
    CHECK(pcclGroupStart() == pcclSuccess);
    for (int i = 0; i < 2; i++) {
      CHECK(pcclCommWindowRegister(comm[i], data[i], windowSize, &sym[i],
                                   PCCL_WIN_COLL_SYMMETRIC) == pcclSuccess);
    }
    CHECK(pcclGroupEnd() == (attempt ? pcclSuccess : pcclInvalidUsage));
    if (!attempt) {
      CHECK(!sym[0] && !sym[1]);
      CHECK(pcclCommWindowDeregister(comm[1], pending[1]) == pcclSuccess);
    }
  }
  for (int i = 0; i < 2; i++) {
    CHECK(hggcSetDevice(i) == hggcSuccess);
    CHECK(sym[i]);
    CHECK(pcclCommWindowDeregister(comm[i], sym[i]) == pcclSuccess);
    CHECK(pcclMemFree(data[i]) == pcclSuccess);
    CHECK(pcclCommDestroy(comm[i]) == pcclSuccess);
  }
}

int main(int argc, char** argv) {
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
  int rank = -1, size, localRank;
  CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank) == MPI_SUCCESS);
  CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size) == MPI_SUCCESS);
  // Bound a regression that strands a rank in a collective.
  alarm(120);
  if (argc == 2 && strcmp(argv[1], "--sym-gin") == 0) {
    CHECK(size == 1);
    checkSymmetricRetry();
    printf("PASS: grouped symmetric GIN activation retry\n");
    alarm(0);
    return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
  }
  CHECK(size == 2);
  CHECK(argc == 1 || (argc == 2 && strcmp(argv[1], "--host") == 0));
  MPI_Comm local;
  CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local) == MPI_SUCCESS);
  CHECK(MPI_Comm_rank(local, &localRank) == MPI_SUCCESS);
  CHECK(MPI_Comm_free(&local) == MPI_SUCCESS);
  CHECK(hggcSetDevice(localRank) == hggcSuccess);
  pcclUniqueId id;
  if (rank == 0) CHECK(pcclGetUniqueId(&id) == pcclSuccess);
  CHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD) == MPI_SUCCESS);
  pcclComm_t comm;
  CHECK(pcclCommInitRank(&comm, size, id, rank) == pcclSuccess);
  pcclCommProperties_t props = PCCL_COMM_PROPERTIES_INITIALIZER;
  CHECK(pcclCommQueryProperties(comm, &props) == pcclSuccess);
  if (!props.deviceApiSupport || props.ginType == PCCL_GIN_TYPE_NONE) {
    if (rank == 0) printf("SKIP: requires full GIN connectivity\n");
  } else {
    checkWindows(rank, comm, props.hostRmaSupport);
    if (argc == 2) checkHostWindows(rank, localRank, comm);
    if (rank == 0) printf("PASS: GIN-only windows%s\n", argc == 2 ? " and imported host memory" : "");
  }
  CHECK(pcclCommDestroy(comm) == pcclSuccess);
  alarm(0);
  return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
