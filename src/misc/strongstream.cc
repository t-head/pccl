/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2024-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "strongstream.h"
#include "checks.h"
#include "drv_extension.h"
#include "utils.h"

#include <new>

// Each active capture gets an HGGC stream. Once capture ends the stream can
// be reused without waiting for the corresponding graph to be destroyed.
struct ncclStrongStreamCapture {
  struct ncclStrongStreamCapture* next;
  unsigned long long graphId;
  hggcStream_t captureStream;
  bool hasMixingWait;
};

ncclResult_t ncclCudaGetCapturingGraph(struct ncclCudaGraph* graph, hggcStream_t stream, int graphUsageMode) {
  hggcStreamCaptureStatus status;
  *graph = ncclCudaGraphNone(graphUsageMode);
#if HGGCRT_VERSION >= 13000
  HGGCCHECK(hggcStreamGetCaptureInfo(stream, &status, &graph->graphId, &graph->graph, nullptr, nullptr, nullptr));
#else
  HGGCCHECK(hggcStreamGetCaptureInfo_v2(stream, &status, &graph->graphId, &graph->graph, nullptr, nullptr));
#endif
  if (status == hggcStreamCaptureStatusActive) {
    graph->origin = stream;
  } else {
    *graph = ncclCudaGraphNone(graphUsageMode);
  }
  return ncclSuccess;
}

ncclResult_t ncclStrongStreamConstruct(struct ncclStrongStream* ss) {
  // Shared resources come from ncclCalloc, so construct the mutex explicitly.
  new (ss) ncclStrongStream{};
  ncclResult_t result = ncclSuccess;
  HGGCCHECKGOTO(hggcEitInterface::getInstance().wrapHggcStreamCreateForCopyEngine(&ss->liveStream), result, fail);
  if (ss->liveStream == nullptr) {
    WARN("Failed to create the strong stream for the copy engine");
    result = ncclInternalError;
    goto fail;
  }
  HGGCCHECKGOTO(hggcEventCreateWithFlags(&ss->serialEvent, hggcEventDisableTiming), result, fail);
  return ncclSuccess;

fail:
  if (ss->liveStream) HGGCCHECKIGNORE(hggcStreamDestroy(ss->liveStream));
  ss->~ncclStrongStream();
  return result;
}

ncclResult_t ncclStrongStreamDestruct(struct ncclStrongStream* ss) {
  hggcError_t error = hggcStreamDestroy(ss->liveStream);
  while (ss->captureHead != nullptr) {
    ncclStrongStreamCapture* cap = ss->captureHead;
    ss->captureHead = cap->next;
    hggcError_t status = hggcStreamDestroy(cap->captureStream);
    if (error == hggcSuccess) error = status;
    NCCLCHECK(ncclFree(cap));
  }
  hggcError_t status = hggcEventDestroy(ss->serialEvent);
  ss->~ncclStrongStream();
  HGGCCHECK(error);
  HGGCCHECK(status);
  return ncclSuccess;
}

// HGGC 13 exposes edge annotations in the base APIs. Older runtimes use
// GetCaptureInfo_v2 and the four-argument dependency update.
struct CaptureDependencies {
  const hggcGraphNode_t* nodes;
  size_t count;
#if HGGCRT_VERSION >= 13000
  const hggcGraphEdgeData* edges;
#endif
};

static ncclResult_t getCaptureDependencies(ncclCudaGraph graph, hggcStream_t stream, CaptureDependencies* deps) {
  hggcStreamCaptureStatus status;
  unsigned long long graphId;
#if HGGCRT_VERSION >= 13000
  // Only query edge data when the runtime would otherwise drop annotations.
  hggcError_t rc = hggcStreamGetCaptureInfo(stream, &status, &graphId, nullptr, &deps->nodes, nullptr, &deps->count);
  if (rc == hggcErrorLossyQuery) {
    (void)hggcGetLastError();
    HGGCCHECK(hggcStreamGetCaptureInfo(stream, &status, &graphId, nullptr, &deps->nodes, &deps->edges, &deps->count));
  } else {
    HGGCCHECK(rc);
  }
#else
  HGGCCHECK(hggcStreamGetCaptureInfo_v2(stream, &status, &graphId, nullptr, &deps->nodes, &deps->count));
#endif
  if (status != hggcStreamCaptureStatusActive || graphId != graph.graphId) {
    WARN("Strong stream is not participating in the expected capture");
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}

static ncclResult_t setCaptureDependencies(hggcStream_t stream, const CaptureDependencies& deps) {
  hggcGraphNode_t* nodes = const_cast<hggcGraphNode_t*>(deps.nodes);
#if HGGCRT_VERSION >= 13000
  HGGCCHECK(hggcStreamUpdateCaptureDependencies(stream, nodes, deps.edges, deps.count,
                                                hggcStreamSetCaptureDependencies));
#else
  HGGCCHECK(hggcStreamUpdateCaptureDependencies(stream, nodes, deps.count, hggcStreamSetCaptureDependencies));
#endif
  return ncclSuccess;
}

ncclResult_t ncclStreamWaitStream(hggcStream_t a, hggcStream_t b, hggcEvent_t scratchEvent) {
  HGGCCHECK(hggcEventRecord(scratchEvent, b));
  HGGCCHECK(hggcStreamWaitEvent(a, scratchEvent, 0));
  return ncclSuccess;
}

static ncclResult_t joinCapture(ncclCudaGraph graph, hggcStream_t stream) {
  // Join through the origin, then remove that temporary dependency. The
  // strong stream has its own ordering across graph launches.
  hggcEvent_t scratch;
  HGGCCHECK(hggcEventCreateWithFlags(&scratch, hggcEventDisableTiming));
  ncclResult_t result = ncclStreamWaitStream(stream, graph.origin, scratch);
  hggcError_t status = hggcEventDestroy(scratch);
  NCCLCHECK(result);
  HGGCCHECK(status);

  return setCaptureDependencies(stream, {});
}

// A split communicator can enable mixing after its parent has already
// joined this graph. Keep the parent's dependencies and add one wait per
// capture, even if another graph already initialized the shared event.
static ncclResult_t ensureMixingWait(ncclCudaGraph graph, ncclStrongStream* ss, ncclStrongStreamCapture* cap) {
  if (graph.graphUsageMode != 2 || cap->hasMixingWait) return ncclSuccess;

  // Bootstrap the first external wait with all earlier live work.
  if (!__atomic_load_n(&ss->everCaptured, __ATOMIC_ACQUIRE)) {
    HGGCCHECK(hggcEventRecord(ss->serialEvent, ss->liveStream));
    __atomic_store_n(&ss->everCaptured, true, __ATOMIC_RELEASE);
  }
#if HGGCRT_VERSION >= 13000
  HGGCCHECK(hggcStreamWaitEvent(cap->captureStream, ss->serialEvent, hggcEventWaitExternal));
#else
  hggcGraphNode_t waitNode;
  HGGCCHECK(hggcGraphAddEventWaitNode(&waitNode, graph.graph, nullptr, 0, ss->serialEvent));
  HGGCCHECK(hggcStreamUpdateCaptureDependencies(cap->captureStream, &waitNode, 1,
                                                hggcStreamAddCaptureDependencies));
#endif
  cap->hasMixingWait = true;
  return ncclSuccess;
}

ncclResult_t ncclStrongStreamAcquire(ncclCudaGraph graph, ncclStrongStream* ss, bool concurrent,
                                     hggcStream_t* workStream) {
  if (!ncclCudaGraphValid(graph)) {
    if (graph.graphUsageMode == 2 && __atomic_load_n(&ss->everCaptured, __ATOMIC_ACQUIRE)) {
      HGGCCHECK(hggcStreamWaitEvent(ss->liveStream, ss->serialEvent, 0));
    }
    *workStream = ss->liveStream;
    return ncclSuccess;
  }

  std::unique_lock<std::mutex> lock(ss->mutex, std::defer_lock);
  if (concurrent) lock.lock();
  ncclStrongStreamCapture** spare = nullptr;
  ncclStrongStreamCapture** link = &ss->captureHead;
  while (*link != nullptr) {
    ncclStrongStreamCapture* cap = *link;
    if (cap->graphId == graph.graphId) {
      NCCLCHECK(ensureMixingWait(graph, ss, cap));
      *workStream = cap->captureStream;
      return ncclSuccess;
    }
    hggcStreamCaptureStatus status;
    HGGCCHECK(hggcStreamIsCapturing(cap->captureStream, &status));
    if (status == hggcStreamCaptureStatusNone) {
      if (spare != nullptr) {
        HGGCCHECK(hggcStreamDestroy(cap->captureStream));
        *link = cap->next;
        NCCLCHECK(ncclFree(cap));
        continue;
      }
      spare = link;
    }
    link = &cap->next;
  }

  // Keep an idle stream linked until the search succeeds. Only publish
  // the new graph ID after the stream has fully joined its capture.
  ncclStrongStreamCapture* cap;
  if (spare != nullptr) {
    cap = *spare;
    *spare = cap->next;
  } else {
    NCCLCHECK(ncclCalloc(&cap, 1));
    hggcError_t status = hggcStreamCreateWithFlags(&cap->captureStream, hggcStreamNonBlocking);
    if (status != hggcSuccess) {
      NCCLCHECK(ncclFree(cap));
      HGGCCHECK(status);
    }
  }
  cap->hasMixingWait = false;
  ncclResult_t result = joinCapture(graph, cap->captureStream);
  if (result == ncclSuccess) result = ensureMixingWait(graph, ss, cap);
  if (result != ncclSuccess) {
    HGGCCHECKIGNORE(hggcStreamDestroy(cap->captureStream));
    NCCLCHECK(ncclFree(cap));
    return result;
  }
  cap->graphId = graph.graphId;
  cap->next = ss->captureHead;
  ss->captureHead = cap;
  *workStream = cap->captureStream;
  return ncclSuccess;
}

ncclResult_t ncclStrongStreamAcquiredWorkStream(ncclCudaGraph graph, ncclStrongStream* ss, bool concurrent,
                                                hggcStream_t* workStream) {
  if (!ncclCudaGraphValid(graph)) {
    *workStream = ss->liveStream;
    return ncclSuccess;
  }
  std::unique_lock<std::mutex> lock(ss->mutex, std::defer_lock);
  if (concurrent) lock.lock();
  for (ncclStrongStreamCapture* cap = ss->captureHead; cap; cap = cap->next) {
    if (cap->graphId == graph.graphId) {
      *workStream = cap->captureStream;
      return ncclSuccess;
    }
  }
  WARN("Missing strong stream for capture %llu", graph.graphId);
  return ncclInternalError;
}

ncclResult_t ncclStrongStreamRelease(ncclCudaGraph graph, ncclStrongStream* ss, bool concurrent) {
  if (graph.graphUsageMode != 2) return ncclSuccess;
  if (!ncclCudaGraphValid(graph)) {
    if (__atomic_load_n(&ss->everCaptured, __ATOMIC_ACQUIRE)) {
      HGGCCHECK(hggcEventRecord(ss->serialEvent, ss->liveStream));
    }
    return ncclSuccess;
  }

  hggcStream_t stream;
  NCCLCHECK(ncclStrongStreamAcquiredWorkStream(graph, ss, concurrent, &stream));
  // Publish a graph event with the current dependencies. Later work in this
  // capture must follow the record node, including when the graph is updated.
  hggcGraphNode_t record;
  CaptureDependencies deps = {};
#if HGGCRT_VERSION >= 13000
  HGGCCHECK(hggcGraphAddEventRecordNode(&record, graph.graph, nullptr, 0, ss->serialEvent));
  NCCLCHECK(getCaptureDependencies(graph, stream, &deps));
  for (size_t i = 0; i < deps.count; ++i) {
    const hggcGraphEdgeData* edge = deps.edges ? &deps.edges[i] : nullptr;
    HGGCCHECK(hggcGraphAddDependencies(graph.graph, &deps.nodes[i], &record, edge, 1));
  }
#else
  NCCLCHECK(getCaptureDependencies(graph, stream, &deps));
  HGGCCHECK(hggcGraphAddEventRecordNode(&record, graph.graph, deps.nodes, deps.count, ss->serialEvent));
#endif
  CaptureDependencies next = {};
  next.nodes = &record;
  next.count = 1;
  return setCaptureDependencies(stream, next);
}

ncclResult_t ncclStreamAdvanceToEvent(ncclCudaGraph graph, hggcStream_t stream, hggcStream_t launchStream,
                                       hggcEvent_t event) {
  if (!ncclCudaGraphValid(graph)) {
    HGGCCHECK(hggcStreamWaitEvent(stream, event, 0));
    return ncclSuccess;
  }
  // No work was submitted to launchStream after the record, so its current
  // dependencies also describe the event. They include all prior work on stream.
  CaptureDependencies deps = {};
  NCCLCHECK(getCaptureDependencies(graph, launchStream, &deps));
  return setCaptureDependencies(stream, deps);
}

ncclResult_t ncclStrongStreamSynchronize(ncclStrongStream* ss) {
  HGGCCHECK(hggcStreamWaitEvent(ss->liveStream, ss->serialEvent, 0));
  HGGCCHECK(hggcStreamSynchronize(ss->liveStream));
  return ncclSuccess;
}
