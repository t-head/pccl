/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_RMA_PROXY_H_
#define PCCL_RMA_PROXY_H_

#include "pccl_internal.h"
#include "pccl_common.h"
#include "alloc.h"
#include "utils.h"
#include "strongstream.h"
#include "dev_runtime.h"
#include "gin/gin_host.h"
#include <thread>
#include <mutex>
#include <condition_variable>

struct ncclRmaArgs;
struct ncclKernelPlan;
struct ncclRmaProxyCtx;

struct ncclRmaSignal_t {
  void* signalMhandle;
  uint64_t offset;
  uint64_t val;
  uint32_t op;
};

typedef enum ncclRmaDescState_t {
  ncclRmaDescStateInit = 0,
  ncclRmaDescStateReady = 1,
  ncclRmaDescStateInProgress = 2,
} ncclRmaDescState_t;

struct ncclRmaPutSignalDesc {
  // Network function descriptor
  uint64_t srcOff;
  void* srcHandle;
  uint64_t dstOff;
  void* dstHandle;
  size_t size;
  int targetRank;
  ncclRmaSignal_t signal;
  // Request handle for the network operation
  void* request;
};

struct ncclRmaProxyDesc {
  struct ncclRmaProxyDesc* next;
  ncclRmaDescState_t rmaDescState;

  struct ncclRmaPutSignalDesc putSignal;

  // Desc does not own the sequence allocations but points to the ctx's sequence allocations
  uint64_t opSeq;
  uint64_t* readySeq;
  uint64_t* readySeqDev;
  void* readySeqGdrHandle;
  uint64_t* doneSeq;
  uint64_t* doneSeqDev;
  void* doneSeqGdrHandle;
};

struct ncclRmaProxyCtx {
  ncclComm_t comm;

  // GIN context for the RMA proxy context
  void* ginCollComm;
  void* ginCtx;
  ncclNetDeviceHandle_t* devHandle;
  ncclNetProperties_v12_t props;

  //---------Non-graph descriptor queues and synchronization---------

  // Lock-free circular buffer for pending Descs
  size_t queueSize;  // Power of 2 size for pending queue
  struct ncclRmaProxyDesc** circularBuffers;  // Lock-free circular buffer per peer
  uint32_t* pis;  // Producer Indices per peer
  uint32_t* cis;  // Consumer Indices per peer

  // Per-rank inProgressQueues: Descs with issued network operations waiting for completion
  struct ncclIntruQueue<struct ncclRmaProxyDesc, &ncclRmaProxyDesc::next>* inProgressQueues;

  // The progress thread tracks outstanding requests per target, independently of the pending ring.
  uint32_t maxInflightRequests;
  uint32_t* inflightRequests;

  // Per-rank sequence number and counters
  uint64_t* opSeqs;
  uint64_t* opSeqsDev;
  void* opSeqsGdrHandle;
  uint64_t* readySeqs;
  uint64_t* readySeqsDev;
  void* readySeqsGdrHandle;
  uint64_t* doneSeqs;
  uint64_t* doneSeqsDev;
  void* doneSeqsGdrHandle;

  // Signal memory layout and management
  // Each RMA context allocates a signal buffer with the following layout:
  // - Offsets [0 to nRanks*8-1]: per-rank distinct signals (8 bytes per rank)
  // - Offset [nRanks*8]: shared aggregate signal counter (8 bytes)
  // Total signal buffer size: (nRanks + 1) * 8 bytes
  HGmemGenericAllocationHandle signalsCumemhandle;
  void* signalsMhandle;
  void *signalsGinHandle;
  uint64_t* signalsDev;
  uint64_t* signalsHost; // Host buffer to track the expected values of the signals
};

struct ncclRmaProxyState {
  ncclComm_t comm;
  // GIN plugin instance dedicated to the RMA proxy. The proxy connects its own
  // physical GIN communicators so it does not depend on the device GIN path.
  ncclGin_t* ncclGin;
  void* ginInstance;       // comm->rmaGinContext
  bool connected;
  int ginType;

  // Physical GIN communicator contexts owned by the RMA proxy
  int ginCommCount;
  void* ginComms[NCCL_GIN_MAX_CONNECTIONS];
  ncclNetProperties_v12_t props[NCCL_GIN_MAX_CONNECTIONS];

  // Virtual RMA proxy contexts
  int rmaProxyCtxCount;
  void** rmaProxyCtxs;
  ncclNetDeviceHandle_t** rmaProxyDevHandles;
  int needsProxyProgress;  // Whether we need to progress GIN operations with the proxy
  int ginProgress;         // GIN progress is enabled
  std::thread thread;
  std::mutex mutex;
  std::condition_variable cond;
  ncclResult_t asyncResult;
};

// Proxy-specific function declarations
ncclResult_t ncclRmaProxyPutLaunch(ncclComm_t comm, struct ncclKernelPlan* plan, hggcStream_t stream);
ncclResult_t ncclRmaProxyWaitLaunch(ncclComm_t comm, struct ncclKernelPlan* plan, hggcStream_t stream);

// RMA Proxy lifecycle functions
ncclResult_t ncclRmaProxyConnectOnce(struct pcclComm* comm);
ncclResult_t ncclRmaProxyFinalize(struct pcclComm* comm);

// Memory registration on the RMA proxy's own GIN communicators.
ncclResult_t ncclRmaProxyRegister(struct pcclComm* comm, void* address, size_t size,
                                  void* rmaHostWins[NCCL_GIN_MAX_CONNECTIONS],
                                  ncclGinWindow_t rmaDevWins[NCCL_GIN_MAX_CONNECTIONS], int winFlags);
ncclResult_t ncclRmaProxyDeregister(struct pcclComm* comm, void* rmaHostWins[NCCL_GIN_MAX_CONNECTIONS]);

// RMA Proxy context management
ncclResult_t ncclRmaProxyCreateContext(struct pcclComm* comm, void* collComm, ncclNetProperties_v12_t props,
                                     void** outRmaProxyCtx, ncclNetDeviceHandle_t** outDevHandle);
ncclResult_t ncclRmaProxyDestroyContext(ncclGin_t* ginComm, void* rmaProxyCtx);
ncclResult_t ncclRmaProxyProgress(ncclGin_t* ncclGin, void* rmaProxyCtx);
void* ncclRmaProxyProgressThread(struct ncclRmaProxyState* rmaProxyState);

// Circular buffer helpers
bool ncclRmaProxyCircularBufFull(struct ncclRmaProxyCtx* ctx, int peer);
bool ncclRmaProxyCircularBufEmpty(struct ncclRmaProxyCtx* ctx, int peer);

// Descriptor destruction
ncclResult_t ncclRmaProxyDestroyDescNonPersistent(struct ncclRmaProxyDesc* desc);

// Debug: dump the proxy state when the configured signal is delivered.
ncclResult_t dumpRmaProxyState(struct ncclRmaProxyState* rmaProxyState);
void ncclDumpRmaProxyState(int signal);

#endif
