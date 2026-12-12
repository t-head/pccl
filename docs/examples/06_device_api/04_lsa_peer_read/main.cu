/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/

#include "pccl_device.h"
#include "utils.h"
#include <atomic>

// Pthread ranks share the exit status. MPI collects each process's exit status.
static std::atomic<bool> failed{false};

__global__ void readNextRank(pcclDevComm devComm, pcclWindow_t window) {
  const pcclTeam team = pcclTeamLsa(devComm);
  pcclCoopCta cta;
  pcclLsaBarrierSession<pcclCoopCta> barrier(cta, devComm, team, devComm.lsaBarrier, 0);
  barrier.sync(cta, hggc::memory_order_acq_rel);
  if (threadIdx.x == 0) {
    const int peer = (team.rank + 1) % team.nRanks;
    const int* source = static_cast<const int*>(pcclGetLsaPointer(window, 0, peer));
    int* result = static_cast<int*>(pcclGetLocalPointer(window, sizeof(int)));
    *result = *source;
  }
  // Every peer must finish reading before a rank can release its window.
  barrier.sync(cta, hggc::memory_order_acq_rel);
}

static void* runRank(int rank, int ranks, int device, int) {
  HGGCCHECK(hggcSetDevice(device));
  pcclUniqueId id;
  if (rank == 0) PCCLCHECK(pcclGetUniqueId(&id));
  util_broadcast(0, rank, &id);
  pcclComm_t comm;
  PCCLCHECK(pcclCommInitRank(&comm, ranks, id, rank));
  pcclCommProperties_t props = PCCL_COMM_PROPERTIES_INITIALIZER;
  PCCLCHECK(pcclCommQueryProperties(comm, &props));
  if (ranks < 2 || !props.deviceApiSupport || props.nLsaTeams != 1) {
    fprintf(stderr, "This example requires at least two ranks in one Device API capable LSA team.\n");
    PCCLCHECK(pcclCommDestroy(comm));
    failed = true;
    return nullptr;
  }

  const pcclTeam team = pcclTeamLsa(comm);
  int words[] = {team.rank, -1};
  void* buffer;
  pcclWindow_t window;
  PCCLCHECK(pcclMemAlloc(&buffer, sizeof(words)));
  PCCLCHECK(pcclCommWindowRegister(comm, buffer, sizeof(words), &window, PCCL_WIN_COLL_SYMMETRIC));
  HGGCCHECK(hggcMemcpy(buffer, words, sizeof(words), hggcMemcpyHostToDevice));

  pcclDevCommRequirements reqs = PCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.lsaBarrierCount = 1;  // All ranks launch one CTA using barrier index zero.
  pcclDevComm devComm;
  PCCLCHECK(pcclDevCommCreate(comm, &reqs, &devComm));
  void* args[] = {&devComm, &window};
  HGGCCHECK(hggcLaunchKernel((const void*)readNextRank, 1, 32, args, 0, 0));
  HGGCCHECK(hggcStreamSynchronize(0));
  HGGCCHECK(hggcMemcpy(words, buffer, sizeof(words), hggcMemcpyDeviceToHost));

  PCCLCHECK(pcclDevCommDestroy(comm, &devComm));
  PCCLCHECK(pcclCommWindowDeregister(comm, window));
  PCCLCHECK(pcclMemFree(buffer));
  PCCLCHECK(pcclCommFinalize(comm));
  PCCLCHECK(pcclCommDestroy(comm));

  const int expected = (team.rank + 1) % team.nRanks;
  if (words[1] != expected) {
    fprintf(stderr, "LSA rank %d expected %d, read %d\n", team.rank, expected, words[1]);
    failed = true;
  } else {
    printf("LSA rank %d read %d\n", team.rank, words[1]);
  }
  return nullptr;
}

int main(int argc, char** argv) {
  const int status = run_example(argc, argv, runRank);
  return status == 0 && !failed ? EXIT_SUCCESS : EXIT_FAILURE;
}
