/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 ************************************************************************/
#ifndef _PCCL_DEVICE_WRAPPER__IMPL_H_
#define _PCCL_DEVICE_WRAPPER__IMPL_H_

/*
 * PCCL Device API force instantiation and C style APIs for LLVM IR generation
 */

#include "pccl_device.h"
#include "pccl_device_wrapper.h"
#include <new>

#if PCCL_CHECK_HGGCCC
/* Session size getters */
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE size_t pcclLsaBarrierSession_C_size() { return sizeof(pcclLsaBarrierSession_C); }
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE size_t pcclGinBarrierSession_C_size() { return sizeof(pcclGinBarrierSession_C); }
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE size_t pcclBarrierSession_C_size()    { return sizeof(pcclBarrierSession_C); }

/* pcclDevComm field accessors */
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE int pcclDevComm_Rank(pcclDevComm const* comm) {
  return comm->rank;
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE int pcclDevComm_NRanks(pcclDevComm const* comm) {
  return comm->nRanks;
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE int pcclDevComm_LsaRank(pcclDevComm const* comm) {
  return comm->lsaRank;
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE int pcclDevComm_LsaSize(pcclDevComm const* comm) {
  return comm->lsaSize;
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE pcclLsaBarrierHandle pcclDevComm_LsaBarrier(pcclDevComm const* comm) {
  return comm->lsaBarrier;
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE pcclGinBarrierHandle pcclDevComm_RailGinBarrier(pcclDevComm const* comm) {
  return comm->railGinBarrier;
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE pcclLsaBarrierHandle pcclDevComm_HybridLsaBarrier(pcclDevComm const* comm) {
  return comm->hybridLsaBarrier;
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE pcclGinBarrierHandle pcclDevComm_HybridRailGinBarrier(pcclDevComm const* comm) {
  return comm->hybridRailGinBarrier;
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE pcclGinBarrierHandle pcclDevComm_WorldGinBarrier(pcclDevComm const* comm) {
  return comm->worldGinBarrier;
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE pcclMultimemHandle pcclDevComm_LsaMultimem(pcclDevComm const* comm) {
  return comm->lsaMultimem;
}

PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void* pcclGetPeerPointerTeam(pcclWindow_t w, size_t offset, pcclTeam tm, int peer) {
  return pcclGetPeerPointer(w, offset, tm, peer);
}

/* coop */
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclCoopAnyInitThread(pcclCoopAny* coop) {
  ::new (coop) pcclCoopAny(pcclCoopThread());
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclCoopAnyInitWarp(pcclCoopAny* coop) {
  ::new (coop) pcclCoopAny(pcclCoopWarp());
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclCoopAnyInitLanes(pcclCoopAny* coop, uint32_t lane_mask) {
  ::new (coop) pcclCoopAny(pcclCoopLanes(lane_mask));
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclCoopAnyInitWarpSpan(pcclCoopAny* coop, int warp0, int nWarps, int id) {
  ::new (coop) pcclCoopAny(pcclCoopWarpSpan(warp0, nWarps, id));
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclCoopAnyInitCta(pcclCoopAny* coop) {
  ::new (coop) pcclCoopAny(pcclCoopCta());
}

PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE int pcclCoopThreadRank(const pcclCoopAny* coop) {
  return coop->thread_rank();
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE int pcclCoopSize(const pcclCoopAny* coop) {
  return coop->size();
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE int pcclCoopNumThreads(const pcclCoopAny* coop) {
  return coop->num_threads();
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclCoopSync(const pcclCoopAny* coop) {
  const_cast<pcclCoopAny*>(coop)->sync();
}

/* lsa barrier session */
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclLsaBarrierSessionInit(
    pcclLsaBarrierSession_C* session,
    pcclCoopAny coop,
    pcclDevComm const& comm,
    pcclTeam team,
    pcclLsaBarrierHandle handle,
    uint32_t index,
    bool multimem,
    pcclMultimemHandle mmHandle) {
  ::new (&(session->bar)) pcclLsaBarrierSession<pcclCoopAny>(coop, comm, team, handle, index, multimem, mmHandle);
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE
void pcclLsaBarrierSessionArrive(pcclLsaBarrierSession_C* session, pcclCoopAny coop, hggc::memory_order order) {
  session->bar.arrive(coop, order);
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE
void pcclLsaBarrierSessionWait(pcclLsaBarrierSession_C* session, pcclCoopAny coop, hggc::memory_order order) {
  session->bar.wait(coop, order);
}
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE
void pcclLsaBarrierSessionSync(pcclLsaBarrierSession_C* session, pcclCoopAny coop, hggc::memory_order order) {
  session->bar.sync(coop, order);
}

// Recover the global index used to initialize the C handle, without
// type-punning pcclGin_C as an unrelated C++ object.
static PCCL_DEVICE_INLINE pcclGin makeGin(pcclGin_C const& net) {
  return pcclGin(net.comm, net.contextId * net.nConnections + net.connectionId, net.resourceSharingMode);
}

/* GIN barrier session */
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclGinBarrierSessionInit(
    pcclGinBarrierSession_C* session,
    pcclCoopAny coop,
    pcclGin_C net,
    pcclTeam team,
    pcclGinBarrierHandle handle,
    uint32_t index) {
  ::new (&(session->bar)) pcclGinBarrierSession<pcclCoopAny>(coop, makeGin(net), team, handle, index);
}

PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclGinBarrierSessionInitAllContexts(
    pcclGinBarrierSession_C* session,
    pcclCoopAny coop,
    pcclDevComm const& comm,
    pcclTeam team,
    pcclGinBarrierHandle handle,
    uint32_t index) {
  ::new (&(session->bar)) pcclGinBarrierSession<pcclCoopAny>(coop, pcclGinAllContexts(comm), team, handle, index);
}

PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclGinBarrierSessionSync(
    pcclGinBarrierSession_C* session,
    pcclCoopAny coop,
    hggc::memory_order order,
    pcclGinFenceLevel fence) {
  session->bar.sync(coop, order, fence);
}

/* Barrier Session*/
PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclBarrierSessionInit(
    pcclBarrierSession_C* session,
    pcclCoopAny coop,
    pcclTeam innerTeam,
    pcclTeam outerTeam,
    pcclGin_C net,
    pcclLsaBarrierHandle const innerBarHandle,
    pcclGinBarrierHandle const outerBarHandle,
    uint32_t index,
    bool multimem, pcclMultimemHandle const innerMmHandle) {
  ::new (&(session->bar)) pcclBarrierSession<pcclCoopAny>(coop, innerTeam, outerTeam, makeGin(net),
      innerBarHandle, outerBarHandle, index, multimem, innerMmHandle);
}

PCCL_IR_EXTERN_C PCCL_DEVICE_INLINE void pcclBarrierSessionSync(
    pcclBarrierSession_C* session,
    pcclCoopAny coop,
    hggc::memory_order order,
    pcclGinFenceLevel fence) {
  session->bar.sync(coop, order, fence);
}
#endif

#endif // _PCCL_DEVICE_WRAPPER__IMPL_H_
