/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _PCCL_DEVICE_GIN_BARRIER_H_
#define _PCCL_DEVICE_GIN_BARRIER_H_
#include "core.h"
#if defined(PCCL_OS_WINDOWS)
#include "gin_win_stub.h"
#else
#include "gin.h"
#endif

struct pcclGinBarrierHandle;

PCCL_EXTERN_C __host__ pcclResult_t pcclGinBarrierCreateRequirement(pcclComm_t, pcclTeam_t, int nBarriers, pcclGinBarrierHandle_t* outHandle, pcclDevResourceRequirements_t* outReq);

#if PCCL_CHECK_HGGCCC
// Bit-flag enum: Put and Get (and any future flags) are independent bits that compose via
// bitwise OR.
enum class pcclGinFenceLevel : uint32_t {
  None = 0,        // Pure synchronization. No drain.
  Put = 1u << 0,  // After the barrier returns, puts issued by other team members
                      // targeting the calling rank prior to the barrier are visible in
                      // the calling rank's memory.
  Get = 1u << 1,  // After the barrier returns, gets issued by the calling rank prior
                      // to the barrier have landed in the calling rank's local memory.
  Relaxed = None,     // Deprecated alias for None; kept for source-level backward compatibility.
};

// Composition operators so callers can write `pcclGinFenceLevel::Put | pcclGinFenceLevel::Get`.
PCCL_HOST_DEVICE_INLINE constexpr pcclGinFenceLevel operator|(pcclGinFenceLevel a, pcclGinFenceLevel b) {
  return static_cast<pcclGinFenceLevel>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
PCCL_HOST_DEVICE_INLINE constexpr pcclGinFenceLevel operator&(pcclGinFenceLevel a, pcclGinFenceLevel b) {
  return static_cast<pcclGinFenceLevel>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

// Pass `pcclGinAllContexts(comm)` to a barrier in place of an `pcclGin` to expand the fence
// across every GIN context on the comm.
struct pcclGinAllContexts {
  pcclDevComm const& comm;
  PCCL_HOST_DEVICE_INLINE constexpr pcclGinAllContexts(pcclDevComm const& comm_) : comm(comm_) {}
};

template <typename Coop>
struct pcclGinBarrierSession_internal;

template <typename Coop>
struct pcclGinBarrierSession : pcclGinBarrierSession_internal<Coop> {
  // Bind the barrier's fence to a single GIN context.
  PCCL_DEVICE_INLINE pcclGinBarrierSession(Coop, pcclGin, pcclTeam, pcclGinBarrierHandle, uint32_t index);
  PCCL_DEVICE_INLINE pcclGinBarrierSession(Coop, pcclGin, pcclTeamTagRail, uint32_t index);
  PCCL_DEVICE_INLINE pcclGinBarrierSession(Coop, pcclGin, pcclTeamTagWorld, uint32_t index);

  // Bind the barrier's fence to every GIN context on the comm.
  PCCL_DEVICE_INLINE pcclGinBarrierSession(Coop, pcclGinAllContexts, pcclTeam, pcclGinBarrierHandle, uint32_t index);
  PCCL_DEVICE_INLINE pcclGinBarrierSession(Coop, pcclGinAllContexts, pcclTeamTagRail, uint32_t index);
  PCCL_DEVICE_INLINE pcclGinBarrierSession(Coop, pcclGinAllContexts, pcclTeamTagWorld, uint32_t index);

  PCCL_DEVICE_INLINE ~pcclGinBarrierSession();

  pcclGinBarrierSession(pcclGinBarrierSession const&) = delete; // Sessions are not copyable

  PCCL_DEVICE_INLINE void sync(Coop, hggc::memory_order,
                               pcclGinFenceLevel = pcclGinFenceLevel::Put | pcclGinFenceLevel::Get);
  PCCL_DEVICE_INLINE pcclResult_t sync(Coop, hggc::memory_order, pcclGinFenceLevel, uint64_t timeoutCycles);
};

// Free-function GIN barrier. Wraps session construct + sync + destruct so callers don't need
// to manage a session object for one-shot barriers.
//
// `gin_or_allCtx` is either an `pcclGin` (single context for both signal and fence) or
// `pcclGinAllContexts(comm)` (signal and fence on every context on the comm).

template <typename Coop>
PCCL_DEVICE_INLINE void pcclGinBarrier(Coop, pcclGin, pcclTeam, pcclGinBarrierHandle, uint32_t index,
                                       hggc::memory_order = hggc::memory_order_acq_rel,
                                       pcclGinFenceLevel = pcclGinFenceLevel::Put | pcclGinFenceLevel::Get);
template <typename Coop>
PCCL_DEVICE_INLINE void pcclGinBarrier(Coop, pcclGin, pcclTeamTagRail, uint32_t index,
                                       hggc::memory_order = hggc::memory_order_acq_rel,
                                       pcclGinFenceLevel = pcclGinFenceLevel::Put | pcclGinFenceLevel::Get);
template <typename Coop>
PCCL_DEVICE_INLINE void pcclGinBarrier(Coop, pcclGin, pcclTeamTagWorld, uint32_t index,
                                       hggc::memory_order = hggc::memory_order_acq_rel,
                                       pcclGinFenceLevel = pcclGinFenceLevel::Put | pcclGinFenceLevel::Get);

template <typename Coop>
PCCL_DEVICE_INLINE void pcclGinBarrier(Coop, pcclGinAllContexts, pcclTeam, pcclGinBarrierHandle, uint32_t index,
                                       hggc::memory_order = hggc::memory_order_acq_rel,
                                       pcclGinFenceLevel = pcclGinFenceLevel::Put | pcclGinFenceLevel::Get);
template <typename Coop>
PCCL_DEVICE_INLINE void pcclGinBarrier(Coop, pcclGinAllContexts, pcclTeamTagRail, uint32_t index,
                                       hggc::memory_order = hggc::memory_order_acq_rel,
                                       pcclGinFenceLevel = pcclGinFenceLevel::Put | pcclGinFenceLevel::Get);
template <typename Coop>
PCCL_DEVICE_INLINE void pcclGinBarrier(Coop, pcclGinAllContexts, pcclTeamTagWorld, uint32_t index,
                                       hggc::memory_order = hggc::memory_order_acq_rel,
                                       pcclGinFenceLevel = pcclGinFenceLevel::Put | pcclGinFenceLevel::Get);
#endif

#endif // _PCCL_DEVICE_GIN_BARRIER_H_
