/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

#ifndef PCCL_DEVICE_GIN_FLOW_H_
#define PCCL_DEVICE_GIN_FLOW_H_

#include "gin.h"
#include "impl/flow__types.h"
#include "ptr.h"

#if PCCL_CHECK_HGGCCC
template <unsigned GinBackendMask = PCCL_GIN_BACKEND_MASK_ALL, pcclFlowProtocol Protocol = pcclFlowProtocolSimple>
struct pcclGinFlowConn {
  const int nSlices;
  const int sliceSteps;
  const size_t stepSize;
  const int type;
  pcclGin_BackendMask<GinBackendMask> gin;
  pcclTeam team;
  int peer;
  pcclFlowConnState* state;
  pcclSymPtr<char> fifo;
  pcclSymPtr<char> peerFifo;
  pcclGinSignal_t localSignal;
  pcclGinSignal_t peerSignal;
  // Transport counters are shared across protocols; LL tracks its FIFO slice and flag sequence separately.
  uint64_t step;
  uint32_t llStep;
  uint64_t signalValue;
  // Connection-owned FIFOs remain valid across kernels and are reused after
  // receive credits. Only sends sourced from an external window need to be
  // drained before the kernel returns.
  bool flushOnClose;

  // nSlices must divide pcclFlowFifoSlots.
  PCCL_DEVICE_INLINE pcclGinFlowConn(pcclDevComm const& comm, int contextId, pcclTeam team, int peer,
                                     pcclSymPtr<char> recvFifo, pcclSymPtr<char> sendFifo,
                                     pcclSymPtr<pcclFlowConnState> state, pcclGinSignal_t signal0, size_t signalIndex,
                                     int nSlices, size_t stepSize, int type, bool waitRole, bool recvPost);

  PCCL_DEVICE_INLINE void close();
  PCCL_DEVICE_INLINE void* waitSend();
  PCCL_DEVICE_INLINE void postSend(size_t bytes);
  PCCL_DEVICE_INLINE void postSendFrom(size_t bytes, pcclSymPtr<char> source);
  PCCL_DEVICE_INLINE void postSendDirect(size_t bytes, pcclSymPtr<char> peerOutput, pcclSymPtr<char> source);
  PCCL_DEVICE_INLINE void* waitRecv();
  PCCL_DEVICE_INLINE void postRecv(bool force = false);

  PCCL_DEVICE_INLINE void advanceStep();
  PCCL_DEVICE_INLINE void postSendSimple(size_t bytes, pcclSymPtr<char> source, pcclSymPtr<char> destination);
  PCCL_DEVICE_INLINE void signal(uint64_t value);
  PCCL_DEVICE_INLINE void* advanceSlice();
  PCCL_DEVICE_INLINE uint64_t stepFlag() const;
};

#endif

#endif // PCCL_DEVICE_GIN_FLOW_H_
