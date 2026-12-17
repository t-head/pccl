/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

#ifndef PCCL_DEVICE_GIN_FLOW__FUNCS_H_
#define PCCL_DEVICE_GIN_FLOW__FUNCS_H_

#include "gin_flow__types.h"
#include "core__funcs.h"
#include "gin__funcs.h"
#include "ptr__funcs.h"
#include "../utility.h"
#include <assert.h>

#if PCCL_CHECK_HGGCCC
template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE pcclGinFlowConn<GinBackendMask, Protocol>::pcclGinFlowConn(
  pcclDevComm const& comm, int contextId, pcclTeam team_, int peer_, pcclSymPtr<char> recvFifo,
  pcclSymPtr<char> sendFifo, pcclSymPtr<pcclFlowConnState> state_, pcclGinSignal_t signal0, size_t signalIndex,
  int nSlices_, size_t stepSize_, int type_, bool waitRole, bool recvPost)
  : nSlices(nSlices_), sliceSteps(pcclFlowFifoSlots / nSlices_), stepSize(stepSize_), type(type_), gin(comm, contextId),
    team(team_), peer(peer_), state(state_.localPtr()), fifo(), peerFifo(), step(0), llStep(0), signalValue(0),
    flushOnClose(false) {
  if (type != pcclFlowTypeNone) {
    if (waitRole) {
      assert(state->ginContextId_plus_1[type] == 0 || state->ginContextId_plus_1[type] == (uint32_t)contextId + 1);
      state->ginContextId_plus_1[type] = (uint32_t)contextId + 1;
    }
    if (type == pcclFlowTypeSend) {
      fifo = sendFifo;
      peerFifo = recvFifo;
    } else {
      fifo = recvFifo;
    }

    localSignal = signal0 + 2 * signalIndex + type;
    peerSignal = signal0 + 2 * signalIndex + 1 - type;
    // Resume on a slice boundary if the preceding protocol used a different FIFO depth.
    uint64_t const savedStep = state->step[type];
    step = pccl::utility::alignUp(savedStep, (uint64_t)sliceSteps);
    llStep = state->llStep[type];
    signalValue = state->signalValue[type];

    // Publish skipped credits even when below the usual batch size.
    if (recvPost) postRecv(step != savedStep);
  }
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE void pcclGinFlowConn<GinBackendMask, Protocol>::close() {
  if (type == pcclFlowTypeNone) return;
  if (flushOnClose) gin.flush(pcclCoopThread{});
  state->step[type] = step;
  state->llStep[type] = llStep;
  state->signalValue[type] = signalValue;
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE void* pcclGinFlowConn<GinBackendMask, Protocol>::waitSend() {
  void* const ptr = advanceSlice();
  gin.waitSignal(pcclCoopThread{}, localSignal, step, /*bits=*/64);
  return ptr;
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE void pcclGinFlowConn<GinBackendMask, Protocol>::postSend(size_t bytes) {
  size_t const offset = Protocol == pcclFlowProtocolLL ? ((llStep - 1) % nSlices) * sliceSteps * stepSize :
                                                         ((step - sliceSteps) % pcclFlowFifoSlots) * stepSize;
  assert(bytes <= stepSize * sliceSteps);
  if (Protocol == pcclFlowProtocolSimple) {
    postSendSimple(bytes, fifo + offset, peerFifo + offset);
  } else if (bytes != 0) {
    gin.put(team, peer, peerFifo + offset, fifo + offset, bytes);
  }
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE void pcclGinFlowConn<GinBackendMask, Protocol>::postSendFrom(size_t bytes, pcclSymPtr<char> source) {
  size_t const offset = ((step - sliceSteps) % pcclFlowFifoSlots) * stepSize;
  if (bytes != 0) flushOnClose = true;
  postSendSimple(bytes, source, peerFifo + offset);
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE void pcclGinFlowConn<GinBackendMask, Protocol>::postSendDirect(
  size_t bytes, pcclSymPtr<char> peerOutput, pcclSymPtr<char> source) {
  bool const externalSource = source.window != nullptr;
  if (!externalSource) {
    size_t const offset = ((step - sliceSteps) % pcclFlowFifoSlots) * stepSize;
    source = fifo + offset;
  }
  if (bytes != 0 && externalSource) flushOnClose = true;
  postSendSimple(bytes, source, peerOutput);
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE void pcclGinFlowConn<GinBackendMask, Protocol>::postSendSimple(size_t bytes, pcclSymPtr<char> source,
                                                                                  pcclSymPtr<char> destination) {
  assert(Protocol == pcclFlowProtocolSimple);
  assert(bytes <= stepSize * sliceSteps);
  uint64_t const delta = step - signalValue;
  if (bytes != 0) {
    gin.put(team, peer, destination, source, bytes, pcclGin_StrongSignalAdd{peerSignal, delta});
  } else {
    gin.signal(team, peer, pcclGin_StrongSignalAdd{peerSignal, delta});
  }
  signalValue = step;
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE void pcclGinFlowConn<GinBackendMask, Protocol>::advanceStep() {
  if (Protocol == pcclFlowProtocolLL) llStep++;
  step += sliceSteps;
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE void pcclGinFlowConn<GinBackendMask, Protocol>::signal(uint64_t value) {
  if (value == signalValue) return;
  uint64_t const delta = value - signalValue;
  gin.signal(team, peer, pcclGin_StrongSignalAdd{peerSignal, delta});
  signalValue = value;
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE void* pcclGinFlowConn<GinBackendMask, Protocol>::waitRecv() {
  void* const ptr = advanceSlice();
  gin.waitSignal(pcclCoopThread{}, localSignal, step, /*bits=*/64);
  return ptr;
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE void* pcclGinFlowConn<GinBackendMask, Protocol>::advanceSlice() {
  size_t const offset =
    Protocol == pcclFlowProtocolLL ? (llStep % nSlices) * sliceSteps * stepSize : (step % pcclFlowFifoSlots) * stepSize;
  advanceStep();
  return fifo.localPtr() + offset;
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE uint64_t pcclGinFlowConn<GinBackendMask, Protocol>::stepFlag() const {
#ifdef TEST_LL_CLEANUP
  // Match the shortened LL flag period when exercising wraparound.
  return Protocol == pcclFlowProtocolLL ? llStep % 0x100 : step;
#else
  return Protocol == pcclFlowProtocolLL ? llStep : step;
#endif
}

template <unsigned GinBackendMask, pcclFlowProtocol Protocol>
PCCL_DEVICE_INLINE void pcclGinFlowConn<GinBackendMask, Protocol>::postRecv(bool force) {
  uint64_t const value = step + pcclFlowFifoSlots;
  uint64_t const batch = sliceSteps * ((nSlices + 1) / 2);
  if (signalValue == 0 || (value > signalValue && (force || value - signalValue >= batch))) signal(value);
}

#endif

#endif // PCCL_DEVICE_GIN_FLOW__FUNCS_H_
