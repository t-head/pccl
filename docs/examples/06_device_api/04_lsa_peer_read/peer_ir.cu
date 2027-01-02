/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/

// Declarations only. All Device API calls below must resolve from the .bc.
#include <pccl_device_wrapper.h>

extern "C" __global__ void readNextRank(pcclDevComm devComm, pcclWindow_t window) {
  pcclCoopAny cta;
  pcclCoopAnyInitCta(&cta);
  const pcclTeam team = pcclTeamLsa(devComm);
  const pcclLsaBarrierHandle handle = pcclDevComm_LsaBarrier(&devComm);

  // One launch per fresh DevComm. The IR API constructs the session in
  // caller-owned storage and has no session teardown entry point.
  alignas(pcclLsaBarrierSession_C) unsigned char storage[sizeof(pcclLsaBarrierSession_C)];
  auto* session = reinterpret_cast<pcclLsaBarrierSession_C*>(storage);
  pcclLsaBarrierSessionInit(session, cta, devComm, team, handle, 0);
  pcclLsaBarrierSessionSync(session, cta, hggc::memory_order_acq_rel);
  if (pcclCoopThreadRank(&cta) == 0) {
    const int peer = (pcclDevComm_LsaRank(&devComm) + 1) % team.nRanks;
    const int* source = static_cast<const int*>(pcclGetLsaPointer(window, 0, peer));
    int* result = static_cast<int*>(pcclGetLocalPointer(window, sizeof(int)));
    *result = *source;
  }
  pcclLsaBarrierSessionSync(session, cta, hggc::memory_order_acq_rel);
}
