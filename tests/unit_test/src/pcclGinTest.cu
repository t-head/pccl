/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include <pccl.h>
#include <pccl_device.h>

// Legacy kernels load these fields at fixed offsets, even with a newer host runtime.
static_assert(sizeof(pcclWindow_vidmem) == 88 && offsetof(pcclWindow_vidmem, ginWins) == 40 &&
              offsetof(pcclWindow_vidmem, ginMultiSegmentWins) == 72, "GIN window ABI");
static_assert(sizeof(pcclDevComm) == 240 && offsetof(pcclDevComm, ginHandles) == 152 &&
              offsetof(pcclDevComm, abortFlag) == 208, "GIN communicator ABI");

#define CHECK(expr) do {                                                      \
  if (!(expr)) {                                                              \
    fprintf(stderr, "Rank %d, line %d: %s failed\n", rank, __LINE__, #expr);  \
    MPI_Abort(MPI_COMM_WORLD, 1);                                             \
  }                                                                           \
} while (0)

static constexpr int bytes = 4096;

__global__ void exchange(pcclDevComm comm, pcclWindow_t win) {
  pcclGin gin(comm, comm.ginContextCount - 1);
  auto coop = pcclCoopThread{};
  gin.put(pcclTeamWorld(comm), 1 - comm.rank, win, bytes, win, 0, bytes,
          pcclGin_StrongSignalAdd{0, 2}, pcclGin_None{}, coop);
  gin.waitSignal(coop, 0, 2);
  gin.flush(coop);
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, size, localRank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  CHECK(size == 2);
  MPI_Comm local;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
  MPI_Comm_rank(local, &localRank);
  MPI_Comm_free(&local);
  CHECK(hggcSetDevice(localRank) == hggcSuccess);

  pcclUniqueId id;
  if (rank == 0) CHECK(pcclGetUniqueId(&id) == pcclSuccess);
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  pcclComm_t comm;
  CHECK(pcclCommInitRank(&comm, size, id, rank) == pcclSuccess);
  pcclCommProperties_t props = PCCL_COMM_PROPERTIES_INITIALIZER;
  CHECK(pcclCommQueryProperties(comm, &props) == pcclSuccess);
  if (props.ginMinStride != 1 || !props.ginSupport[PCCL_GIN_TYPE_GDAKI] || !props.ginSupport[PCCL_GIN_TYPE_PROXY]) {
    if (rank == 0) printf("SKIP: requires both GDAKI and Proxy with full connectivity\n");
  } else {
    void* data;
    CHECK(pcclMemAlloc(&data, 2 * bytes) == pcclSuccess);
    pcclWindow_t win = nullptr;
    int flags = 0;
#ifdef PCCL_WIN_GIN_ONLY
    flags = PCCL_WIN_GIN_ONLY;
#endif
    CHECK(pcclCommWindowRegister(comm, data, 2 * bytes, &win, flags) == pcclSuccess);

    pcclDevComm dev[2]{};
    pcclDevCommRequirements_t req = PCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    req.ginSignalCount = 1;
    req.ginContextCount = 3;
    req.ginType = PCCL_GIN_TYPE_GDAKI;
    req.ginConnectionType = PCCL_GIN_CONNECTION_CUSTOM_ARRAY;
    // One-sided peer selection must fail on both ranks before any transport
    // starts connecting. Then retry on the same communicator without self.
    int peer = 1;
    req.ginCustomArray = &peer;
    req.ginCustomArrayCount = 1;
    CHECK(pcclDevCommCreate(comm, &req, &dev[0]) == pcclInvalidUsage);
    peer = 1 - rank;
    CHECK(pcclDevCommCreate(comm, &req, &dev[0]) == pcclSuccess);
    req.ginType = PCCL_GIN_TYPE_PROXY;
    req.ginConnectionType = PCCL_GIN_CONNECTION_CUSTOM_STRIDE;
    req.ginCustomStride = 1;
    req.ginQueueDepth = 16;
    CHECK(pcclDevCommCreate(comm, &req, &dev[1]) == pcclSuccess);
    CHECK(dev[0].backendIndex != dev[1].backendIndex);

    for (auto& dc : dev) {
      CHECK(dc.ginContextCount >= 3 && dc.ginConnectionCount > 0 && dc.ginContextCount % dc.ginConnectionCount == 0);
      CHECK(hggcMemset(data, rank + 1, bytes) == hggcSuccess);
      CHECK(hggcMemset(static_cast<char*>(data) + bytes, 0, bytes) == hggcSuccess);
      CHECK(hggcDeviceSynchronize() == hggcSuccess);
      MPI_Barrier(MPI_COMM_WORLD);
      exchange<<<1, 1>>>(dc, win);
      CHECK(hggcGetLastError() == hggcSuccess);
      CHECK(hggcDeviceSynchronize() == hggcSuccess);
      unsigned char out[bytes];
      CHECK(hggcMemcpy(out, static_cast<char*>(data) + bytes, bytes, hggcMemcpyDeviceToHost) == hggcSuccess);
      for (auto byte : out) CHECK(byte == 2 - rank);
      CHECK(pcclDevCommDestroy(comm, &dc) == pcclSuccess);
    }
    CHECK(pcclCommWindowDeregister(comm, win) == pcclSuccess);
    CHECK(pcclMemFree(data) == pcclSuccess);
    if (rank == 0) printf("PASS: GDAKI and Proxy shared one window\n");
  }
  CHECK(pcclCommDestroy(comm) == pcclSuccess);
  MPI_Finalize();
  return 0;
}
