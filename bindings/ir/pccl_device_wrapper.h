/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 ************************************************************************/
#ifndef _PCCL_DEVICE_WRAPPER_H_
#define _PCCL_DEVICE_WRAPPER_H_

/*
 * PCCL Device API C-style wrapper functions
 */

/*
 * Declaration/type-only view of the PCCL Device API for LLVM IR users.
 *
 * This header intentionally excludes pccl_device/impl/xxx__funcs.h so user IR
 * bitcode can resolve PCCL Device API implementations from libpccl_device.bc.
 */
#ifndef __clang_llvm_bitcode_lib__
#error "Compile both the IR caller and library with -D__clang_llvm_bitcode_lib__ for C linkage"
#endif

#include "pccl_device/coop.h"
#include "pccl_device/core.h"
#include "pccl_device/ll_a2a.h"
#include "pccl_device/lsa_barrier.h"
#include "pccl_device/gin_barrier.h"
#include "pccl_device/barrier.h"
#include "pccl_device/ptr.h"
#include "pccl_device/reduce_copy.h"

#include "pccl_device/impl/core__types.h"
#include "pccl_device/impl/comm__types.h"
#include "pccl_device/impl/ll_a2a__types.h"
#include "pccl_device/impl/lsa_barrier__types.h"
#include "pccl_device/impl/gin__types.h"
#include "pccl_device/impl/gin_barrier__types.h"
#include "pccl_device/impl/barrier__types.h"
#include "pccl_device/impl/ptr__types.h"
#include "pccl_device/impl/reduce_copy__types.h"

/* Struct definitions */
struct pcclLsaBarrierSession_C {
  pcclLsaBarrierSession<pcclCoopAny> bar;
};

struct pcclGinBarrierSession_C {
  pcclGinBarrierSession<pcclCoopAny> bar;
};

struct pcclBarrierSession_C {
  // v2.30.7 reserves a second optional GIN session for the world-team
  // constructor. The explicit inner/outer-team constructor used here needs
  // only one. Keep the upstream storage extent without changing C++ kernels.
  union {
    pcclBarrierSession<pcclCoopAny> bar;
    alignas(8) unsigned char reserved[368];
  };
};

static_assert(sizeof(pcclBarrierSession_C) == 368 && alignof(pcclBarrierSession_C) == 8, "hybrid session ABI");
static_assert(sizeof(pcclGinBarrierSession_C) == 96 && alignof(pcclGinBarrierSession_C) == 8, "GIN session ABI");
static_assert(sizeof(pcclLsaBarrierSession_C) == 80 && alignof(pcclLsaBarrierSession_C) == 8, "LSA session ABI");
static_assert(sizeof(pcclDevComm) == 240 && alignof(pcclDevComm) == 8, "DevComm ABI");
static_assert(sizeof(pcclCoopAny) == 24 && alignof(pcclCoopAny) == 8, "coop ABI");
static_assert(sizeof(pcclGin_C) == 48 && alignof(pcclGin_C) == 8, "GIN ABI");
static_assert(sizeof(pcclTeam) == 12 && alignof(pcclTeam) == 4, "team ABI");

// Session storage sizes for callers that treat these objects as opaque.
PCCL_IR_EXTERN_C __device__ size_t pcclLsaBarrierSession_C_size();
PCCL_IR_EXTERN_C __device__ size_t pcclGinBarrierSession_C_size();
PCCL_IR_EXTERN_C __device__ size_t pcclBarrierSession_C_size();

// Access fields without requiring the caller to mirror the full DevComm.
PCCL_IR_EXTERN_C __device__ int                  pcclDevComm_Rank(pcclDevComm const* comm);
PCCL_IR_EXTERN_C __device__ int                  pcclDevComm_NRanks(pcclDevComm const* comm);
PCCL_IR_EXTERN_C __device__ int                  pcclDevComm_LsaRank(pcclDevComm const* comm);
PCCL_IR_EXTERN_C __device__ int                  pcclDevComm_LsaSize(pcclDevComm const* comm);
PCCL_IR_EXTERN_C __device__ pcclLsaBarrierHandle pcclDevComm_LsaBarrier(pcclDevComm const* comm);
PCCL_IR_EXTERN_C __device__ pcclGinBarrierHandle pcclDevComm_RailGinBarrier(pcclDevComm const* comm);
PCCL_IR_EXTERN_C __device__ pcclLsaBarrierHandle pcclDevComm_HybridLsaBarrier(pcclDevComm const* comm);
PCCL_IR_EXTERN_C __device__ pcclGinBarrierHandle pcclDevComm_HybridRailGinBarrier(pcclDevComm const* comm);
PCCL_IR_EXTERN_C __device__ pcclGinBarrierHandle pcclDevComm_WorldGinBarrier(pcclDevComm const* comm);
PCCL_IR_EXTERN_C __device__ pcclMultimemHandle   pcclDevComm_LsaMultimem(pcclDevComm const* comm);

/* Peer pointer API */
PCCL_IR_EXTERN_C __device__ void* pcclGetPeerPointerTeam(pcclWindow_t w, size_t offset, pcclTeam tm, int peer);

/* Coop initialization and utility functions */
PCCL_IR_EXTERN_C __device__ void pcclCoopAnyInitThread(pcclCoopAny* coop);
PCCL_IR_EXTERN_C __device__ void pcclCoopAnyInitWarp(pcclCoopAny* coop);
PCCL_IR_EXTERN_C __device__ void pcclCoopAnyInitLanes(pcclCoopAny* coop, uint32_t lane_mask);
PCCL_IR_EXTERN_C __device__ void pcclCoopAnyInitWarpSpan(pcclCoopAny* coop, int warp0, int nWarps, int id);
PCCL_IR_EXTERN_C __device__ void pcclCoopAnyInitCta(pcclCoopAny* coop);

PCCL_IR_EXTERN_C __device__ int pcclCoopThreadRank(const pcclCoopAny* coop);
PCCL_IR_EXTERN_C __device__ int pcclCoopSize(const pcclCoopAny* coop);
PCCL_IR_EXTERN_C __device__ int pcclCoopNumThreads(const pcclCoopAny* coop);
PCCL_IR_EXTERN_C __device__ void pcclCoopSync(const pcclCoopAny* coop);

/* LSA Barrier Session APIs */
PCCL_IR_EXTERN_C __device__ void pcclLsaBarrierSessionInit(
    pcclLsaBarrierSession_C* session,
    pcclCoopAny coop,
    pcclDevComm const& comm,
    pcclTeam team,
    pcclLsaBarrierHandle handle,
    uint32_t index,
    bool multimem = false,
    pcclMultimemHandle mmHandle = {});
PCCL_IR_EXTERN_C __device__
void pcclLsaBarrierSessionArrive(pcclLsaBarrierSession_C* session, pcclCoopAny coop, hggc::memory_order order);
PCCL_IR_EXTERN_C __device__
void pcclLsaBarrierSessionWait(pcclLsaBarrierSession_C* session, pcclCoopAny coop, hggc::memory_order order);
PCCL_IR_EXTERN_C __device__
void pcclLsaBarrierSessionSync(pcclLsaBarrierSession_C* session, pcclCoopAny coop, hggc::memory_order order);

// Put | Get = 3. Older compatibility headers name only the Relaxed enumerator.
/* GIN Barrier Session APIs */
PCCL_IR_EXTERN_C __device__ void pcclGinBarrierSessionInit(
    pcclGinBarrierSession_C* session,
    pcclCoopAny coop,
    pcclGin_C net,
    pcclTeam team,
    pcclGinBarrierHandle handle,
    uint32_t index);

// Synchronize all GIN contexts on the communicator.
PCCL_IR_EXTERN_C __device__ void pcclGinBarrierSessionInitAllContexts(
    pcclGinBarrierSession_C* session,
    pcclCoopAny coop,
    pcclDevComm const& comm,
    pcclTeam team,
    pcclGinBarrierHandle handle,
    uint32_t index);

PCCL_IR_EXTERN_C __device__ void pcclGinBarrierSessionSync(
    pcclGinBarrierSession_C* session,
    pcclCoopAny coop,
    hggc::memory_order order,
    pcclGinFenceLevel fence = static_cast<pcclGinFenceLevel>(3u));

/* Barrier Session APIs */
PCCL_IR_EXTERN_C __device__ void pcclBarrierSessionInit(
    pcclBarrierSession_C* session,
    pcclCoopAny coop,
    pcclTeam innerTeam,
    pcclTeam outerTeam,
    pcclGin_C net,
    pcclLsaBarrierHandle const innerBarHandle,
    pcclGinBarrierHandle const outerBarHandle,
    uint32_t index,
    bool multimem = false, pcclMultimemHandle const innerMmHandle = {});

PCCL_IR_EXTERN_C __device__ void pcclBarrierSessionSync(
    pcclBarrierSession_C* session,
    pcclCoopAny coop,
    hggc::memory_order order,
    pcclGinFenceLevel fence = static_cast<pcclGinFenceLevel>(3u));

#endif // _PCCL_DEVICE_WRAPPER_H_
