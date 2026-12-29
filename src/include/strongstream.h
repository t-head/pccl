/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2024-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_STRONGSTREAM_H_
#define NCCL_STRONGSTREAM_H_

#include "pccl.h"
#include "checks.h"

#include <limits.h>
#include <mutex>
#include <stdint.h>

// The origin is the user stream used to bring internal streams into this capture.
struct ncclCudaGraph {
  hggcStream_t origin;
  hggcGraph_t graph;
  unsigned long long graphId;
  int graphUsageMode;
};

inline struct ncclCudaGraph ncclCudaGraphNone(int graphUsageMode) {
  struct ncclCudaGraph tmp;
  tmp.origin = nullptr;
  tmp.graph = nullptr;
  tmp.graphId = ULLONG_MAX;
  tmp.graphUsageMode = graphUsageMode;
  return tmp;
}

inline bool ncclCudaGraphValid(struct ncclCudaGraph graph) {
  return graph.graph != nullptr;
}

inline bool ncclCudaGraphSame(struct ncclCudaGraph a, struct ncclCudaGraph b) {
  return a.graphId == b.graphId;
}

ncclResult_t ncclCudaGetCapturingGraph(struct ncclCudaGraph* graph, hggcStream_t stream, int graphUsageMode);

// Strong streams serialize access to persistent resources across ordinary work
// and graph replays. Acquire returns an HGGC stream on which callers enqueue
// work directly. Release publishes that work to subsequent acquisitions.
struct ncclStrongStreamCapture;

struct ncclStrongStream {
  hggcStream_t liveStream;
  hggcEvent_t serialEvent;
  bool everCaptured;
  std::mutex mutex;
  struct ncclStrongStreamCapture* captureHead;
};

ncclResult_t ncclStrongStreamConstruct(struct ncclStrongStream* ss);
ncclResult_t ncclStrongStreamDestruct(struct ncclStrongStream* ss);

// Pass concurrent=true when distinct captures can access the capture list
// concurrently. This does not serialize submissions to the same work stream.
ncclResult_t ncclStrongStreamAcquire(struct ncclCudaGraph graph, struct ncclStrongStream* ss,
                                     bool concurrent, hggcStream_t* workStream);
ncclResult_t ncclStrongStreamAcquiredWorkStream(struct ncclCudaGraph graph, struct ncclStrongStream* ss,
                                                bool concurrent, hggcStream_t* workStream);
ncclResult_t ncclStrongStreamRelease(struct ncclCudaGraph graph, struct ncclStrongStream* ss, bool concurrent);
ncclResult_t ncclStrongStreamSynchronize(struct ncclStrongStream* ss);

ncclResult_t ncclStreamWaitStream(hggcStream_t a, hggcStream_t b, hggcEvent_t scratchEvent);
// The event must be the last operation on launchStream and include all prior work on stream.
ncclResult_t ncclStreamAdvanceToEvent(struct ncclCudaGraph graph, hggcStream_t stream, hggcStream_t launchStream,
                                       hggcEvent_t event);

#endif
