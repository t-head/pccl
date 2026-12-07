/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mutex>

#include "alloc.h"
#include "checks.h"
#include "comm.h"
#include "diagnostics_checks.h"
#include "diagnostics_checks_common.h"
#include "graph.h"
#include "graph/topo.h"

// *************************************************************************
// Path type detection check.
// *************************************************************************
// Reports, per communicator, the union of path types observed in its ranks' established topology, annotating any
// type present on only a subset of ranks with a "(present/total)" ratio, e.g. "self+ICN(6/7)+SYS+NET across 7 ranks".
// This classifies the topology; it neither tests link health nor identifies the transport used by each channel.
//
// The per-rank probe reads comm->topo, so it must run while ncclCommsMutex is held. commFree calls ncclRasCommFini,
// which clears the registry slot under this mutex, before ncclTopoFree. A non-null slot under the lock guarantees
// that topo stays alive. Initialization is separately checked below. Do not use the after-unlock
// rasDiagnosticsCollectLocalRecords() helper or retain a topology pointer in the returned records.

// PCCL's topology types end at PATH_SYS. RAS adds NET and DIS for diagnostics only.
#define RAS_DIAG_PATH_NET (PATH_SYS + 1)
#define RAS_DIAG_PATH_DIS (RAS_DIAG_PATH_NET + 1)
#define RAS_DIAG_PATH_TYPES (RAS_DIAG_PATH_DIS + 1)
static_assert(RAS_DIAG_PATH_TYPES <= 32, "Path categories must fit in pathMask");

enum rasDiagnosticsPathsState : uint8_t {
  RAS_DIAG_PATHS_AVAILABLE = 0,
  RAS_DIAG_PATHS_LOCAL_PPU_MISSING = 1,
  RAS_DIAG_PATHS_TOPOLOGY_NOT_READY = 2,
};

struct rasDiagnosticsPathsData {
  uint32_t pathMask; // One bit for each topology or diagnostics-only path category observed by this rank.
  rasDiagnosticsPathsState state;
};

// Classifies this rank's paths, treating peers absent from the local topology as NET.
// The caller must hold ncclCommsMutex to keep topo alive.
static void rasDiagnosticsPathsUsage(struct ncclTopoSystem* topo, int rank, int nRanks,
                                     struct rasDiagnosticsPathsData* paths) {
  int myGpuIdx = -1;

  memset(paths, 0, sizeof(*paths));

  if (topo != nullptr) ncclTopoRankToIndex(topo, rank, &myGpuIdx);
  if (myGpuIdx < 0) {
    // Without our own PPU we cannot classify any peer; report that rather than mislabelling every path as NET.
    paths->state = RAS_DIAG_PATHS_LOCAL_PPU_MISSING;
    return;
  }

  for (int peer = 0; peer < nRanks; peer++) {
    int t;
    if (peer == rank) {
      t = PATH_LOC;
    } else {
      int peerGpuIdx = -1;
      ncclTopoRankToIndex(topo, peer, &peerGpuIdx);
      if (peerGpuIdx < 0) t = RAS_DIAG_PATH_NET;
      else if (topo->nodes[GPU].nodes[myGpuIdx].paths[GPU] == nullptr) t = RAS_DIAG_PATH_DIS;
      else {
        const struct ncclTopoLinkList* path = topo->nodes[GPU].nodes[myGpuIdx].paths[GPU] + peerGpuIdx;
        t = path->type;
        // A non-self zero-hop path may retain a stale type; classify it as DIS.
        if (path->count <= 0 || t < PATH_LOC || t > PATH_SYS) t = RAS_DIAG_PATH_DIS;
      }
    }
    paths->pathMask |= 1u << t;
  }
}

ncclResult_t rasDiagnosticsPathsCollectLocal(const struct rasDiagnosticsContext* ctx,
                                             struct rasDiagnosticsLocalData* data) {
  char* records = nullptr;
  const size_t recordStride = rasDiagnosticsLocalRecordStride(sizeof(struct rasDiagnosticsPathsData));
  int nRecords = 0;
  int recordIdx = 0;

  if (data == nullptr) {
    WARN("RAS diagnostics paths check local data output is null");
    return ncclInternalError;
  }
  memset(data, 0, sizeof(*data));

  if (ctx == nullptr) {
    WARN("RAS diagnostics paths check local collection requested with null context");
    return ncclInternalError;
  }
  if (recordStride > (size_t)INT_MAX) {
    WARN("RAS diagnostics paths check local record stride %zu is invalid", recordStride);
    return ncclInternalError;
  }

  // topo is read below, so the whole probe runs under ncclCommsMutex (see comment above).
  {
    std::lock_guard<std::recursive_mutex> lock(ncclCommsMutex);

    for (int i = 0; i < nNcclComms; i++) {
      struct pcclComm* comm = ncclComms[i].comm;
      if (comm == nullptr) continue;
      if (!__atomic_load_n(&comm->peerInfoValid, __ATOMIC_ACQUIRE)) continue;
      if (!rasDiagnosticsCommMatchesContext(ctx, comm)) continue;
      nRecords++;
    }

    if (nRecords == 0) return ncclSuccess;
    if ((size_t)nRecords > (size_t)INT_MAX / recordStride) {
      WARN("RAS diagnostics paths check local data too large");
      return ncclInternalError;
    }

    NCCLCHECK(ncclCalloc(&records, (size_t)nRecords * recordStride));
    for (int i = 0; i < nNcclComms && recordIdx < nRecords; i++) {
      struct pcclComm* comm = ncclComms[i].comm;
      if (comm == nullptr) continue;
      if (!__atomic_load_n(&comm->peerInfoValid, __ATOMIC_ACQUIRE)) continue;
      if (!rasDiagnosticsCommMatchesContext(ctx, comm)) continue;

      // Even filtered requests can arrive before topology construction completes.
      ncclResult_t initState = comm->initState;
      if (initState != ncclSuccess && initState != ncclInProgress) continue;

      char* record = records + (size_t)recordIdx * recordStride;
      struct rasDiagnosticsCommSnapshot snapshot;
      struct rasDiagnosticsPathsData* paths;

      rasDiagnosticsCommSnapshotInit(&snapshot, comm);
      memcpy(record, &snapshot.rank, sizeof(snapshot.rank));

      paths = (struct rasDiagnosticsPathsData*)(record + sizeof(struct rasDiagnosticsRankHeader));
      if (initState == ncclInProgress) {
        memset(paths, 0, sizeof(*paths));
        paths->state = RAS_DIAG_PATHS_TOPOLOGY_NOT_READY;
      } else {
        rasDiagnosticsPathsUsage(comm->topo, comm->rank, comm->nRanks, paths);
      }
      recordIdx++;
    }
    nRecords = recordIdx;
    if (nRecords == 0) {
      free(records);
      return ncclSuccess;
    }
  }

  data->records = records;
  data->recordsBytes = (int)((size_t)nRecords * recordStride);
  data->recordStride = (int)recordStride;
  data->nRecords = nRecords;
  return ncclSuccess;
}

static const struct rasDiagnosticsPathsData* rasDiagnosticsPathsDataFromRecord(const char* record) {
  return (const struct rasDiagnosticsPathsData*)(record + sizeof(struct rasDiagnosticsRankHeader));
}

// Appends one path type to the summary buffer as "NAME" (all ranks) or "NAME(present/total)" (partial). Returns
// the running offset; on overflow it stops advancing so the caller-visible string stays NUL-terminated and bounded.
static int rasDiagnosticsPathsAppendType(char* buf, size_t bufLen, int pos, bool first, int type, int nPresent,
                                         int commNRanks) {
  const char* name = type == PATH_LOC ? "self" :
    type == RAS_DIAG_PATH_NET ? "NET" : type == RAS_DIAG_PATH_DIS ? "DIS" : topoPathTypeStr[type];

  if (pos < 0 || (size_t)pos >= bufLen) return pos;
  if (nPresent == commNRanks) {
    pos += snprintf(buf + pos, bufLen - pos, "%s%s", first ? "" : "+", name);
  } else {
    pos += snprintf(buf + pos, bufLen - pos, "%s%s(%d/%d)", first ? "" : "+", name, nPresent, commNRanks);
  }
  return pos;
}

ncclResult_t rasDiagnosticsPathsSummarize(const struct rasDiagnosticsContext* ctx,
                                          const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  ncclResult_t ret = ncclSuccess;
  char* records = nullptr;
  const size_t recordStride = rasDiagnosticsLocalRecordStride(sizeof(struct rasDiagnosticsPathsData));
  int nRecords;

  (void)ctx;

  if (reporter == nullptr || reporter->emit == nullptr) {
    WARN("RAS diagnostics paths check received invalid reporter");
    return ncclInternalError;
  }
  if (nData == 0) return ncclSuccess;
  if (data == nullptr) {
    WARN("RAS diagnostics paths check received null data with size %d", nData);
    return ncclInternalError;
  }
  if (nData < 0 || nData % (int)recordStride != 0) {
    WARN("RAS diagnostics paths check received malformed data size %d", nData);
    return ncclInternalError;
  }

  nRecords = nData / (int)recordStride;
  NCCLCHECK(ncclCalloc(&records, nData));
  memcpy(records, data, nData);
  qsort(records, nRecords, recordStride, rasDiagnosticsRankHeaderCompare);

  for (int start = 0; start < nRecords;) {
    const char* startRecord = records + (size_t)start * recordStride;
    const struct rasDiagnosticsRankHeader* startRank = rasDiagnosticsRankHeaderFromRecord(startRecord);
    int commNRanks = startRank->commNRanks;
    int ranksWithType[RAS_DIAG_PATH_TYPES] = {};
    int missingRanks[RAS_DIAG_RANK_SET_MAX];
    int nMissing = 0, nMissingStored = 0;
    int nTopologyNotReady = 0;
    int end = start;

    while (end < nRecords) {
      const char* record = records + (size_t)end * recordStride;
      const struct rasDiagnosticsRankHeader* rank = rasDiagnosticsRankHeaderFromRecord(record);
      const struct rasDiagnosticsPathsData* paths;

      if (end > start && rasDiagnosticsCommIdCompare(&startRank->commId, &rank->commId) != 0) break;
      paths = rasDiagnosticsPathsDataFromRecord(record);
      if (paths->state == RAS_DIAG_PATHS_LOCAL_PPU_MISSING) {
        if (nMissingStored < RAS_DIAG_RANK_SET_MAX) missingRanks[nMissingStored++] = rank->commRank;
        nMissing++;
      } else if (paths->state == RAS_DIAG_PATHS_TOPOLOGY_NOT_READY) {
        nTopologyNotReady++;
      } else if (paths->state == RAS_DIAG_PATHS_AVAILABLE) {
        for (int t = 0; t < RAS_DIAG_PATH_TYPES; t++) {
          if (paths->pathMask & (1u << t)) ranksWithType[t]++;
        }
      } else {
        WARN("RAS diagnostics paths check received invalid path state %d", (int)paths->state);
        ret = ncclInternalError;
        goto exit;
      }
      end++;
    }

    bool incomplete = end - start != commNRanks;
    if (incomplete) {
      NCCLCHECKGOTO(rasDiagnosticsReportIncomplete(reporter, "Paths", startRank, end - start), ret, exit);
    } else if (nMissing > 0) {
      char rankSet[256];

      rasDiagnosticsFormatRankSet(rankSet, sizeof(rankSet), missingRanks, nMissingStored, nMissing);
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                         "Paths: could not locate the rank's own PPU in the topology, so its paths "
                                         "are unknown -- %s in comm 0x%lx",
                                         rankSet, startRank->commId.commHash),
                    ret, exit);
    }

    if (nTopologyNotReady > 0) {
      NCCLCHECKGOTO(rasDiagnosticsReportTopologyNotReady(reporter, "Paths", startRank, nTopologyNotReady), ret, exit);
    }

    if (!incomplete && nTopologyNotReady == 0) {
      char buf[512];
      int pos = 0;
      bool first = true;
      // Partial coverage and disconnected paths are informational, not failures: uneven topologies (e.g. mixed
      // interop clusters) are legal, and a rank whose own PPU is missing simply could not be classified.
      bool info = (nMissing > 0) || (ranksWithType[RAS_DIAG_PATH_DIS] > 0);

      buf[0] = '\0';
      for (int t = 0; t < RAS_DIAG_PATH_TYPES; t++) {
        if (ranksWithType[t] == 0) continue;
        if (ranksWithType[t] != commNRanks) info = true;
        pos = rasDiagnosticsPathsAppendType(buf, sizeof(buf), pos, first, t, ranksWithType[t], commNRanks);
        first = false;
      }

      if (!first) {
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, info ? RAS_DIAG_TAG_INFO : RAS_DIAG_TAG_OK,
                                           "Paths: %s across %d ranks in comm 0x%lx", buf, commNRanks,
                                           startRank->commId.commHash),
                      ret, exit);
      }
    }

    start = end;
  }

exit:
  free(records);
  return ret;
}
