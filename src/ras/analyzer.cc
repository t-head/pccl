//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#include "analyzer.h"
#include "ring_backtrace.h"

#include <algorithm>
#include <climits>
#include <map>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <unistd.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#define PCCL_RAS_ANALYZER_MAGIC        0x50434844u
#define PCCL_RAS_ANALYZER_MAX_BLOB_SIZE (256 * 1024 * 1024)

struct analyzerCommView {
  rasCommId id;
  int nRanks;
  size_t nRecords;
  std::vector<analyzerRankView> ranks;
  // Excluded snapshots do not prevent analysis of the valid ranks above.
  bool malformed = false;
  bool unavailable = false;
};

static int analyzerCommIdCompare(const rasCommId& a, const rasCommId& b) {
  if (a.commHash != b.commHash) return a.commHash < b.commHash ? -1 : 1;
  if (a.hostHash != b.hostHash) return a.hostHash < b.hostHash ? -1 : 1;
  return a.pidHash == b.pidHash ? 0 : (a.pidHash < b.pidHash ? -1 : 1);
}

static bool analyzerRecordLess(const rasDiagnosticsCommStateRecord* a,
                               const rasDiagnosticsCommStateRecord* b) {
  int cmp = analyzerCommIdCompare(a->rank.commId, b->rank.commId);
  if (cmp) return cmp < 0;
  if (a->rank.commRank != b->rank.commRank) return a->rank.commRank < b->rank.commRank;
  if (a->channelId != b->channelId) return a->channelId < b->channelId;
  if (a->type != b->type) return a->type < b->type;
  if (a->type != RAS_DIAG_COMM_STATE_CONNECTION) return false;
  const auto& ap = a->value.connection;
  const auto& bp = b->value.connection;
  if (ap.peerRank != bp.peerRank) return ap.peerRank < bp.peerRank;
  if (ap.connector != bp.connector) return ap.connector < bp.connector;
  return ap.direction < bp.direction;
}

static bool analyzerBuildRankView(const rasDiagnosticsCommStateRecord* const* records,
                                  size_t count, analyzerRankView* out, bool* unavailable) {
  if (count == 0 || records[0]->type != RAS_DIAG_COMM_STATE_RANK || records[0]->channelId != -1) return false;
  const auto& header = records[0]->value.rankData;
  if (header.version != RAS_DIAG_COMM_STATE_WIRE_VERSION ||
      (header.availability != RAS_DIAG_COMM_STATE_AVAILABLE && header.availability != RAS_DIAG_COMM_STATE_ABORTED &&
       header.availability != RAS_DIAG_COMM_STATE_UNAVAILABLE) ||
      header.nChannels < 0 || header.nChannels > MAXCHANNELS) return false;
  out->commRank = records[0]->rank.commRank;
  out->nChannels = header.nChannels;
  if (header.availability != RAS_DIAG_COMM_STATE_AVAILABLE) {
    *unavailable = true;
    return count == 1 && header.nChannels == 0;
  }
  size_t i = 1;
  int previousChannel = -1;
  while (i < count) {
    const auto* record = records[i++];
    if (record->type != RAS_DIAG_COMM_STATE_CHANNEL || record->channelId <= previousChannel ||
        record->channelId >= MAXCHANNELS) return false;
    const auto& channel = record->value.channel;
    if (channel.nPeerEntries < 0 ||
        (size_t)channel.nPeerEntries > count - i || channel.devHangReportedKernelIdxValid > 1 ||
        channel.devCompletedKernelIdxValid > 1) return false;
    previousChannel = record->channelId;
    analyzerChannelView view = {record->channelId, &channel, {}};
    for (int p = 0; p < channel.nPeerEntries; p++, i++) {
      const auto* connection = records[i];
      const auto& peer = connection->value.connection;
      if (connection->type != RAS_DIAG_COMM_STATE_CONNECTION || connection->channelId != record->channelId ||
          peer.peerRank < 0 || peer.peerRank >= record->rank.commNRanks || peer.connector >= RAS_DIAG_COMM_STATE_MAX_CONNS ||
          peer.direction > 1 || peer.connected != 1) return false;
      if (p > 0 && !analyzerRecordLess(records[i - 1], connection)) return false;
      view.peers.push_back(&peer);
    }
    out->channels.push_back(std::move(view));
  }
  return out->channels.size() == (size_t)header.nChannels;
}

static bool analyzerBuildCommStateViews(const rasDiagnosticsCommStateRecord* data, int nRecords,
                                        std::vector<analyzerCommView>* comms) {
  if (nRecords < 0 || (nRecords > 0 && data == nullptr) ||
      (size_t)nRecords > (size_t)INT_MAX / sizeof(*data)) return false;
  std::vector<const rasDiagnosticsCommStateRecord*> records;
  records.reserve(nRecords);
  for (int i = 0; i < nRecords; i++) records.push_back(data + i);
  std::sort(records.begin(), records.end(), analyzerRecordLess);
  for (size_t begin = 0; begin < records.size();) {
    size_t end = begin + 1;
    while (end < records.size() &&
           analyzerCommIdCompare(records[begin]->rank.commId, records[end]->rank.commId) == 0) end++;
    analyzerCommView comm = {};
    comm.id = records[begin]->rank.commId;
    comm.nRecords = end - begin;
    for (size_t rankBegin = begin; rankBegin < end;) {
      size_t rankEnd = rankBegin + 1;
      while (rankEnd < end && records[rankEnd]->rank.commRank == records[rankBegin]->rank.commRank) rankEnd++;
      int nRanks = records[rankBegin]->rank.commNRanks;
      bool valid = nRanks > 0;
      for (size_t i = rankBegin; i < rankEnd; i++) {
        const auto& record = *records[i];
        if (record.rank.commNRanks != nRanks || record.rank.commRank < 0 ||
            record.rank.commRank >= nRanks || record.type > RAS_DIAG_COMM_STATE_CONNECTION) valid = false;
      }
      analyzerRankView rank = {};
      bool unavailable = false;
      if (!valid || !analyzerBuildRankView(records.data() + rankBegin, rankEnd - rankBegin,
                                          &rank, &unavailable)) {
        comm.malformed = true;
      } else if (unavailable) {
        // Unavailable snapshots must not determine the size used to validate usable ranks.
        comm.unavailable = true;
      } else if (comm.nRanks != 0 && comm.nRanks != nRanks) {
        comm.malformed = true;
      } else {
        comm.nRanks = nRanks;
        // Rules may dereference every advertised channel/peer; never publish a partial rank view.
        comm.ranks.push_back(std::move(rank));
      }
      rankBegin = rankEnd;
    }
    comms->push_back(std::move(comm));
    begin = end;
  }
  return true;
}

static bool analyzerCommUsable(FILE* fp, const analyzerCommView& comm) {
  if (comm.ranks.empty()) {
    fprintf(fp, "[INFO] CommState: no usable snapshots for comm 0x%lx; analysis skipped\n",
            (unsigned long)comm.id.commHash);
    return false;
  }
  if (comm.malformed || comm.unavailable || comm.ranks.size() != (size_t)comm.nRanks)
    fprintf(fp, "[INFO] CommState: partial snapshots for comm 0x%lx (%zu/%d usable ranks); "
                "PASS applies only to checked data\n",
            (unsigned long)comm.id.commHash, comm.ranks.size(), comm.nRanks);
  return true;
}

static std::vector<analyzerRankEntry> analyzerRankIndex(const analyzerCommView& comm) {
  std::vector<analyzerRankEntry> result;
  result.reserve(comm.ranks.size());
  for (const auto& rank : comm.ranks) result.push_back({rank.commRank, &rank});
  return result;
}

struct analyzerSummaryMessage {
  uint64_t commHash;
  std::string brief;
  bool isWarn;
};

typedef enum {
  ANALYZER_CAT_CONN_TYPE = 0,
  ANALYZER_CAT_CONSISTENCY,
  ANALYZER_CAT_RING_GRAPH,
  ANALYZER_CAT_P2P_CONNECT,
  ANALYZER_CAT_HANG_REPORTED,
  ANALYZER_CAT_COUNT
} analyzerCategory_t;

typedef enum {
  analyzerSuccess = 0,
  analyzerInternalError,
  analyzerDataMissing,
} analyzerResult_t;

static const char* analyzerConnTypeToString(uint8_t t) {
  if (t == RAS_DIAG_CONN_NONE) return "NONE";
  if (t >= CONN_NUM) return "UNKNOWN";
  return rasConnTypeStr[t];
}

int analyzerConnTypeFromString(const char* s, int peer) {
  if (s == nullptr || peer < 0) return RAS_DIAG_CONN_NONE;
  if (strcmp(s, "NONE") == 0) return CONN_NUM;
  for (int i = 0; i < CONN_NUM; i++) {
    if (strcmp(s, rasConnTypeStr[i]) == 0) return i;
  }
  fprintf(stderr, "WARN: unrecognized conn type token \"%s\" in comm dump, treating as NONE\n", s);
  return RAS_DIAG_CONN_NONE;
}

// Standalone pcclras does not link init.cc; keep these names identical to
// ncclFuncStr/ncclProtoStr there, like the connection-name table above.
static const char* const kRasFuncStr[] = {
  "Broadcast", "Reduce", "AllGather", "ReduceScatter", "AllReduce", "SendRecv"
};
static_assert(sizeof(kRasFuncStr) / sizeof(kRasFuncStr[0]) == NCCL_NUM_FUNCTIONS_WITH_P2P,
              "kRasFuncStr must match NCCL_NUM_FUNCTIONS_WITH_P2P");
static const char* const kRasProtoStr[] = {
  "LL", "LL128", "Simple", "Signal", "SimpleBulk", "SignalBulk", "SimpleBulkAR"
};
static_assert(sizeof(kRasProtoStr) / sizeof(kRasProtoStr[0]) == NCCL_NUM_PROTOCOLS,
              "kRasProtoStr must match NCCL_NUM_PROTOCOLS");

static const char* analyzerFuncToString(uint8_t func) {
  return func < NCCL_NUM_FUNCTIONS_WITH_P2P ? kRasFuncStr[func] : "Unknown";
}
static const char* analyzerProtoToString(uint8_t proto) {
  return proto < NCCL_NUM_PROTOCOLS ? kRasProtoStr[proto] : "Unknown";
}

static bool analyzerConnTypeIsValid(uint8_t t) {
  if (t == RAS_DIAG_CONN_NONE) return true;
  return (t == CONN_ICN || t == CONN_GDRDMA || t == CONN_RDMA || t == CONN_NET_EXT);
}

static const char* const kCategoryNames[] = {
  "conntype", "consistency", "ringgraph", "p2pconnect", "hangreported"
};
static const char* analyzerCategoryName(int c) {
  if (c >= 0 && c < ANALYZER_CAT_COUNT) return kCategoryNames[c];
  return "unknown";
}

static int rankIndexCompare(const void* a, const void* b) {
  return ((const analyzerRankEntry*)a)->rank - ((const analyzerRankEntry*)b)->rank;
}

static bool formatCompactRankList(const std::vector<int>& sortedRanks, char* out, size_t outLen) {
  if (sortedRanks.empty()) { if (outLen) out[0] = '\0'; return false; }
  const int MAX_SEGMENTS = 8;
  std::vector<std::pair<int,int>> segs;
  int s = sortedRanks[0], e = sortedRanks[0];
  for (size_t i = 1; i < sortedRanks.size(); i++) {
    if (sortedRanks[i] == e + 1) { e = sortedRanks[i]; continue; }
    segs.push_back({s, e}); s = e = sortedRanks[i];
  }
  segs.push_back({s, e});

  size_t pos = 0;
  bool truncated = false;
  auto emit = [&](int sv, int ev, bool first) {
    if (pos >= outLen - 1) return;
    int n;
    if (!first) { n = snprintf(out + pos, outLen - pos, ","); pos += (n > 0 ? (size_t)n : 0); }
    if (sv == ev) n = snprintf(out + pos, outLen - pos, "%d", sv);
    else          n = snprintf(out + pos, outLen - pos, "%d-%d", sv, ev);
    pos += (n > 0 ? (size_t)n : 0);
  };

  if ((int)segs.size() <= MAX_SEGMENTS) {
    for (size_t i = 0; i < segs.size(); i++) emit(segs[i].first, segs[i].second, i == 0);
  } else {
    truncated = true;
    for (int i = 0; i < MAX_SEGMENTS - 1; i++) emit(segs[i].first, segs[i].second, i == 0);
    int n = snprintf(out + pos, outLen - pos, ",...");
    pos += (n > 0 ? (size_t)n : 0);
    emit(segs.back().first, segs.back().second, false);
  }
  return truncated;
}

///////////////////////////////////////////////////////////////////////////////
// Common edge check util                                                    //
///////////////////////////////////////////////////////////////////////////////

enum { EDGE_OK = 0, EDGE_ERROR = 1, EDGE_WARN = 2, EDGE_INFO = 3 };

static int classifyEdge(uint64_t producerStep, uint64_t consumerStep,
                        uint64_t producerHead, uint64_t consumerTail, bool headTailValid = true) {
  if (producerStep != consumerStep) return EDGE_ERROR;
  if (!headTailValid) return EDGE_OK;
  // A published tail beyond the saved step is already a useful backlog clue
  // when the receiver has not consumed its first slice. A head below the saved
  // step (including constructor credit adjustments) still has no such meaning.
  bool headActive = (int64_t)producerHead >= (int64_t)consumerStep;
  bool tailActive = (int64_t)consumerTail > (int64_t)producerStep;
  if (headActive && tailActive && producerHead != consumerTail) return EDGE_WARN;
  return EDGE_OK;
}

template<typename EnsureHeaderFn>
static int checkEdgeStepHeadTail(FILE* fp, EnsureHeaderFn ensureHeader,
                                  int srcRank, int dstRank,
                                  uint64_t producerStep, uint64_t consumerStep,
                                  uint64_t producerHead, uint64_t consumerTail,
                                  const char* prodLabel, const char* consLabel, bool headTailValid = true) {
  int classification = classifyEdge(producerStep, consumerStep, producerHead, consumerTail, headTailValid);
  if (fp == nullptr) return classification;
  if (classification == EDGE_ERROR) {
    ensureHeader();
    long delta = (long)((int64_t)consumerStep - (int64_t)producerStep);
    fprintf(fp, "    [ERROR] rank%d -> rank%d : %s=%ld %s=%ld (delta=%+ld)\n",
            srcRank, dstRank, prodLabel, (long)producerStep,
            consLabel, (long)consumerStep, delta);
    return EDGE_ERROR;
  }
  if (!headTailValid) return EDGE_OK;
  // Use signed comparison: head/tail can be negative (initialized to -NCCL_STEPS
  // in shared mode for flow control credit accounting).
  bool headActive = ((int64_t)producerHead > (int64_t)consumerStep);
  bool tailActive = ((int64_t)consumerTail > (int64_t)producerStep);
  if (classification == EDGE_WARN) {
    ensureHeader();
    fprintf(fp, "    [WARN]  rank%d -> rank%d : head/tail mismatch (head=%ld tail=%ld), "
                "kernel in-flight, possible anomaly\n",
            srcRank, dstRank, (long)producerHead, (long)consumerTail);
    return EDGE_WARN;
  }
  if (headActive) {
    ensureHeader();
    fprintf(fp, "    [INFO]  rank%d -> rank%d : producer.head=%ld > consumer.step=%ld, "
                "kernel in-flight (consumer receiving)\n",
            srcRank, dstRank, (long)producerHead, (long)consumerStep);
    return EDGE_INFO;
  }
  if (tailActive) {
    ensureHeader();
    fprintf(fp, "    [INFO]  rank%d -> rank%d : consumer.tail=%ld > producer.step=%ld, "
                "kernel in-flight (producer sending)\n",
            srcRank, dstRank, (long)consumerTail, (long)producerStep);
    return EDGE_INFO;
  }
  return EDGE_OK;
}

///////////////////////////////////////////////////////////////////////////////
// Check functions                                                           //
///////////////////////////////////////////////////////////////////////////////

static analyzerResult_t analyzerCheckConnType(FILE* fp, const analyzerRankEntry* ranks, int nRanks) {
  if (fp == nullptr || ranks == nullptr || nRanks <= 0) return analyzerDataMissing;
  fprintf(fp, "\n[Check: ConnType]\n");
  int nBad = 0;
  for (int r = 0; r < nRanks; r++) {
    const analyzerRankView* rh = ranks[r].rh;
    const analyzerChannelView* dc = rh->channels.data();
    bool printedRank = false;
    for (int c = 0; c < rh->nChannels; c++) {
      struct { const char* name; uint8_t t; bool isFc; } legs[] = {
        {"ring_send", dc->state->ringSendConn, false},
        {"ring_recv", dc->state->ringRecvConn, false},
        {"tree_up",   dc->state->treeUpConn,   false},
        {"tree_down", dc->state->treeDownConn, false},
        {"fc",        dc->state->fcConnType,   true},
      };
      bool printedChannel = false;
      for (auto& leg : legs) {
        bool valid = (leg.t == RAS_DIAG_CONN_NONE) ||
                     (leg.isFc ? (leg.t == CONN_ICN) : analyzerConnTypeIsValid(leg.t));
        if (!valid) {
          if (!printedRank) { fprintf(fp, "  rank %d:\n", rh->commRank); printedRank = true; }
          if (!printedChannel) { fprintf(fp, "    channel %d:\n", dc->channelId); printedChannel = true; }
          fprintf(fp, "      [ERROR] %s = %s (invalid)\n", leg.name, analyzerConnTypeToString(leg.t));
          nBad++;
        }
      }
      dc++;
    }
  }
  if (nBad == 0) fprintf(fp, "  PASS (no invalid connection types)\n");
  else            fprintf(fp, "  FAIL (%d invalid entries)\n", nBad);
  return analyzerSuccess;
}

static bool analyzerConsistencyStateValid(const analyzerChannelView* dc) {
  return dc != nullptr && dc->state->devCompletedKernelIdxValid && dc->state->devHangReportedKernelIdxValid;
}

static analyzerResult_t analyzerCheckConsistency(FILE* fp, const analyzerRankEntry* ranks, int nRanks,
                                               int expectedRanks) {
  if (fp == nullptr || ranks == nullptr || nRanks <= 0) return analyzerDataMissing;
  fprintf(fp, "\n[Check: Consistency (per-channel device kernel index across ranks; kernel idx is 1-based, 0 = none yet)]\n");

  // Check nChannels agreement across ranks
  int minN = ranks[0].rh->nChannels, maxN = minN;
  for (int r = 1; r < nRanks; r++) {
    int n = ranks[r].rh->nChannels;
    if (n < minN) minN = n;
    if (n > maxN) maxN = n;
  }
  if (minN != maxN) {
    std::unordered_map<int, std::vector<int>> byNChannel;
    for (int r = 0; r < nRanks; r++) byNChannel[ranks[r].rh->nChannels].push_back(ranks[r].rank);
    fprintf(fp, "  [WARN] ranks have inconsistent nChannels:\n");
    char rankBuf[320];
    for (auto& kv : byNChannel) {
      std::sort(kv.second.begin(), kv.second.end());
      formatCompactRankList(kv.second, rankBuf, sizeof(rankBuf));
      fprintf(fp, "    nChannels=%d: ranks [%s]\n", kv.first, rankBuf);
    }
  }

  // Build per-channel rank count for iteration
  std::unordered_map<int, int> channelCount;
  for (int r = 0; r < nRanks; r++) {
    const analyzerChannelView* dc = ranks[r].rh->channels.data();
    for (int c = 0; c < ranks[r].rh->nChannels; c++) { channelCount[dc->channelId]++; dc++; }
  }
  // Group ranks by (completedIdx, hangIdx) state per channel
  struct GroupInfo {
    std::vector<int> ranksInGroup;
    uint64_t minWft, maxWft;
  };
  auto stateKey = [](uint64_t cmpl, uint64_t hang) {
    return std::pair<uint64_t, uint64_t>(cmpl, hang);
  };
  struct PairHash {
    size_t operator()(const std::pair<uint64_t,uint64_t>& p) const noexcept {
      return std::hash<uint64_t>()(p.first) * 31ULL ^ std::hash<uint64_t>()(p.second);
    }
  };

  int nBad = 0;
  size_t nUnavailable = 0;
  for (auto& kv : channelCount) {
    int channelId = kv.first;
    std::unordered_map<std::pair<uint64_t,uint64_t>, GroupInfo, PairHash> groups;
    int nSkipped = std::max(0, expectedRanks - nRanks);
    for (int r = 0; r < nRanks; r++) {
      const analyzerChannelView* dc = findChannelInRank(ranks[r].rh, channelId);
      if (!analyzerConsistencyStateValid(dc)) { nSkipped++; continue; }
      auto key = stateKey(dc->state->devCompletedKernelIdx, dc->state->devHangReportedKernelIdx);
      auto it = groups.find(key);
      if (it == groups.end()) { // new state group
        GroupInfo gi;
        gi.minWft = gi.maxWft = dc->state->workFifoTail;
        gi.ranksInGroup.push_back(ranks[r].rank);
        groups.emplace(key, std::move(gi));
      } else { // merge into existing group
        GroupInfo& gi = it->second;
        gi.ranksInGroup.push_back(ranks[r].rank);
        if (dc->state->workFifoTail < gi.minWft) gi.minWft = dc->state->workFifoTail;
        if (dc->state->workFifoTail > gi.maxWft) gi.maxWft = dc->state->workFifoTail;
      }
    }

    // Report divergent groups sorted by completedIdx↑ then hangIdx↓
    if (groups.size() > 1) {
      typedef const std::pair<const std::pair<uint64_t,uint64_t>, GroupInfo>* GroupPtr;
      std::vector<GroupPtr> ordered;
      ordered.reserve(groups.size());
      for (auto& g : groups) ordered.push_back(&g);
      std::sort(ordered.begin(), ordered.end(), [](GroupPtr a, GroupPtr b) {
        if (a->first.first != b->first.first) return a->first.first < b->first.first;
        return a->first.second > b->first.second;
      });

      fprintf(fp, "  [ERROR] channel %d divergent (%zu state(s) across %d rank(s)):\n",
              channelId, groups.size(), nRanks);
      struct AlignedLine { std::string left, ranks; size_t nRanks; bool truncated; };
      std::vector<AlignedLine> alines;
      int maxLeftLen = 0;
      char rankBuf[320], wftBuf[64], hangIdxBuf[32], leftBuf[256];
      for (auto* g : ordered) {
        auto& info = const_cast<GroupInfo&>(g->second);
        std::sort(info.ranksInGroup.begin(), info.ranksInGroup.end());
        bool trunc = formatCompactRankList(info.ranksInGroup, rankBuf, sizeof(rankBuf));
        if (info.minWft == info.maxWft) snprintf(wftBuf, sizeof(wftBuf), "%lu", (unsigned long)info.minWft);
        else                            snprintf(wftBuf, sizeof(wftBuf), "%lu..%lu",
                                                  (unsigned long)info.minWft, (unsigned long)info.maxWft);
        if (g->first.second == 0) snprintf(hangIdxBuf, sizeof(hangIdxBuf), "None");
        else                      snprintf(hangIdxBuf, sizeof(hangIdxBuf), "%lu", (unsigned long)g->first.second);
        snprintf(leftBuf, sizeof(leftBuf),
                 "      hostWorkFifoTail=%s devCompletedKernelIdx=%lu devHangReportedKernelIdx=%s",
                 wftBuf, (unsigned long)g->first.first, hangIdxBuf);
        AlignedLine al;
        al.left = leftBuf; al.ranks = rankBuf; al.nRanks = info.ranksInGroup.size(); al.truncated = trunc;
        int len = (int)al.left.size();
        if (len > maxLeftLen) maxLeftLen = len;
        alines.push_back(std::move(al));
      }
      for (auto& al : alines) {
        fprintf(fp, "%-*s - %zu rank(s) [%s%s]\n",
                maxLeftLen, al.left.c_str(), al.nRanks, al.ranks.c_str(), al.truncated ? " truncated" : "");
      }
      nBad++;
    }
    nUnavailable += nSkipped;
    if (nSkipped > 0) {
      fprintf(fp, "  [WARN] channel %d: %d rank(s) with missing channel data or an unreadable device index (unknown)\n",
              channelId, nSkipped);
    }
  }
  if (nBad > 0) fprintf(fp, "  FAIL (%d channel(s) divergent)\n", nBad);
  else if (channelCount.empty()) fprintf(fp, "  INCONCLUSIVE (no channel state available)\n");
  else if (nUnavailable > 0)
    fprintf(fp, "  INCONCLUSIVE (%zu rank-channel state(s) unavailable; agreement cannot be established)\n", nUnavailable);
  else fprintf(fp, "  PASS (all ranks agree on completed and hang-reported kernel idx per channel)\n");
  return analyzerSuccess;
}

static void reportRingTrace(FILE* fp, const ringTraceResult& trace, const analyzerRankEntry* ranks) {
  if (trace.status != RING_TRACE_SUSPECT && trace.status != RING_TRACE_BACKLOG) return;
  // Print the operands from existing peer records and the gaps already computed
  // by traceRingHead. Do not reconstruct the diagnostic rule in the formatter.
  const char* stepPrefix = trace.stepAlignment > 1 ? "ROUNDUP(" : "";
  std::string stepSuffix = trace.stepAlignment > 1 ? ", " + std::to_string(trace.stepAlignment) + ")" : "";
  bool usesIcnRecvHead = false;
  bool usesNetSendHead = false;
  auto printComparison = [&](int rank, int64_t gap, const char* relation) {
    auto* channel = findChannelInRank(ranks[rank].rh, trace.channelId);
    int previousRank = channel->state->ringPrev;
    int nextRank = channel->state->ringNext;
    const auto* recvPeer = findPeerInChannel(channel, previousRank, /*recv*/ 1, /*coll*/ 0);
    const auto* sendPeer = findPeerInChannel(channel, nextRank, /*send*/ 0, /*coll*/ 0);
    auto* previousChannel = findChannelInRank(ranks[previousRank].rh, trace.channelId);
    auto* nextChannel = findChannelInRank(ranks[nextRank].rh, trace.channelId);
    bool incomingIsNet = previousChannel->state->ringOperation.sendIsNet;
    bool outgoingIsNet = channel->state->ringOperation.sendIsNet;
    uint64_t recvHead = ringConsumedHead(previousChannel->state, findPeerInChannel(previousChannel, rank, 0, 0), recvPeer);
    uint64_t sendHead = ringConsumedHead(channel->state, sendPeer, findPeerInChannel(nextChannel, rank, 1, 0));
    usesIcnRecvHead |= !incomingIsNet;
    usesNetSendHead |= outgoingIsNet;
    fprintf(fp, "rank%d.forwardingGap=(rank%d.recv.head=%lu - %srank%d.recv.devStep=%lu%s) - ",
            rank, rank, recvHead, stepPrefix, rank, recvPeer->devStep, stepSuffix.c_str());
    fprintf(fp, "(rank%d.send.%s=%lu - %srank%d.send.devStep=%lu%s)=%ld %s 0",
            rank, outgoingIsNet ? "logicalHead" : "head", sendHead,
            stepPrefix, rank, sendPeer->devStep, stepSuffix.c_str(), (long)gap, relation);
  };
  auto printRingEdge = [&](int rank) {
    const auto* channel = findChannelInRank(ranks[rank].rh, trace.channelId);
    const auto& operation = channel->state->ringOperation;
    if (operation.sendIsNet && operation.sendProxyRank != rank) {
      if (operation.sendProxyRank >= 0) fprintf(fp, "->(%d)", operation.sendProxyRank);
      else if (operation.sendProxyTpRank >= 0) fprintf(fp, "->(tpRank=%d)", operation.sendProxyTpRank);
      else fprintf(fp, "->(?)");
    }
    fprintf(fp, "->%d", channel->state->ringNext);
  };
  fprintf(fp, "  [%s] HeadRingTrace channel %d seq=%lu: collective=%s protocol=%s candidates=%zu\n",
          trace.status == RING_TRACE_BACKLOG ? "BACKLOG" : "SUSPECT",
          trace.channelId, trace.seqNumber, analyzerFuncToString(trace.collective), analyzerProtoToString(trace.protocol),
          trace.candidates.size());
  for (const auto& candidate : trace.candidates) {
    const auto* sourceChannel = findChannelInRank(ranks[candidate.sourceRank].rh, trace.channelId);
    const auto* destinationChannel = findChannelInRank(ranks[candidate.destinationRank].rh, trace.channelId);
    // PXN keeps an ICN device send type; report this edge's logical NET transport.
    uint8_t transport = sourceChannel->state->ringOperation.sendIsNet ? destinationChannel->state->ringRecvConn : sourceChannel->state->ringSendConn;
    fprintf(fp, "    rank%d -> rank%d: ring=%d", candidate.sourceRank, candidate.destinationRank, sourceChannel->state->ringPrev);
    printRingEdge(sourceChannel->state->ringPrev);
    printRingEdge(candidate.sourceRank);
    if (candidate.destinationIsForwarder) printRingEdge(candidate.destinationRank);
    fprintf(fp, "; rank%d.kernelIndex=%lu rank%d.kernelIndex=%lu; transport=%s; ",
            candidate.sourceRank, sourceChannel->state->ringOperation.kernelIndex, candidate.destinationRank,
            destinationChannel->state->ringOperation.kernelIndex,
            analyzerConnTypeToString(transport));
    printComparison(candidate.sourceRank, candidate.forwardingGap, ">");
    if (candidate.destinationIsForwarder) {
      fprintf(fp, "; ");
      printComparison(candidate.destinationRank, candidate.nextForwardingGap,
                      trace.collective < ncclFuncAllGather ? "==" : "<=");
    }
    fprintf(fp, "\n");
  }
  fprintf(fp, "    ");
  if (usesIcnRecvHead) fprintf(fp, "ICN recv.head read via prev.send.head; ");
  if (usesNetSendHead) fprintf(fp, "NET/PXN send.logicalHead=next.recv.head; ");
  fprintf(fp,
          "single snapshot; counter stability not checked; %d positive forwarding lower-bound gap(s). "
          "%s; transient backlog possible; cross-rank snapshot is not atomic, not proof of physical cause or a unique fault.\n",
          trace.positiveGapCount,
          trace.collective < ncclFuncAllGather ? "First boundary from open-chain terminal"
                                               : "Terminal boundaries of closed-ring backlog segments");
  if (trace.timeouts.empty()) fprintf(fp, "    No active device timeout observed: backlog only, not established stall.\n");
  for (const auto& timeout : trace.timeouts)
    fprintf(fp, "    Timeout context: rank%d channel%d kernelIndex=%lu (%s).\n", timeout.rank, timeout.channel,
            timeout.kernel, timeout.sameWork ? "same work" : "different work; may be a downstream timeout");
}

// Shared Ring result for detailed reports and summaries. Counters remain in the
// original records; only diagnostic results and coverage are retained here.
enum ringGraphStatus { RING_GRAPH_PASS, RING_GRAPH_SKIPPED, RING_GRAPH_INCONCLUSIVE, RING_GRAPH_WARNING, RING_GRAPH_ERROR };

static const char* ringGraphStatusName(ringGraphStatus status) {
  static const char* const names[] = {"PASS", "SKIPPED", "INCONCLUSIVE", "WARNING", "ERROR"};
  return names[status];
}

struct ringGraphResult {
  std::vector<ringTraceResult> traces;
  int nonRingChannels = 0;
  int stepMismatches = 0, inflightWarnings = 0, uncheckedEdges = 0;

  ringGraphStatus status() const {
    if (stepMismatches) return RING_GRAPH_ERROR;
    bool skipped = false, inconclusive = false, suspect = false;
    for (const auto& trace : traces) {
      skipped |= trace.status == RING_TRACE_SKIPPED;
      inconclusive |= trace.status == RING_TRACE_INCONCLUSIVE || trace.status == RING_TRACE_BACKLOG;
      suspect |= trace.status == RING_TRACE_SUSPECT;
    }
    if (suspect || inflightWarnings) return RING_GRAPH_WARNING;
    if (inconclusive || uncheckedEdges || (traces.empty() && !nonRingChannels)) return RING_GRAPH_INCONCLUSIVE;
    if (skipped || traces.empty()) return RING_GRAPH_SKIPPED;
    return RING_GRAPH_PASS;
  }
};

// Coalesce expected skips and incomplete diagnoses by reason. Suspect channels
// retain their detailed operands; completed channels need no separate message.
static std::vector<std::string> ringGraphReasons(const ringGraphResult& result) {
  std::map<std::pair<ringTraceStatus, std::string>, std::vector<int>> groups;
  for (const auto& trace : result.traces) {
    if (trace.status == RING_TRACE_SKIPPED || trace.status == RING_TRACE_INCONCLUSIVE || trace.status == RING_TRACE_BACKLOG)
      groups[{trace.status, trace.reason}].push_back(trace.channelId);
  }
  std::vector<std::string> messages;
  for (auto& group : groups) {
    char channels[320];
    formatCompactRankList(group.second, channels, sizeof(channels));
    const char* status = group.first.first == RING_TRACE_SKIPPED ? "SKIPPED" : "INCONCLUSIVE";
    messages.push_back(std::string("[") + status + "] HeadRingTrace channels [" + channels + "]: " + group.first.second);
  }
  if (result.nonRingChannels)
    messages.push_back("[SKIPPED] " + std::to_string(result.nonRingChannels) + " non-Ring channel(s)");
  if (result.traces.empty() && !result.nonRingChannels)
    messages.push_back("[INCONCLUSIVE] no usable Ring channel snapshots");
  return messages;
}

// A null output stream collects the identical results without printing details.
static ringGraphResult analyzeRingGraph(FILE* fp, const analyzerRankEntry* ranks, int nRanks, int expectedRanks) {
  ringGraphResult result;
  struct ChannelCoverage { int present = 0; int nonRing = 0; };
  std::map<int, ChannelCoverage> channels;
  std::vector<ringTimeoutSource> timeouts;
  for (int r = 0; r < nRanks; r++) {
    for (const auto& view : ranks[r].rh->channels) {
      const auto* dc = view.state;
      auto& coverage = channels[view.channelId];
      coverage.present++;
      if (dc->ringExcluded == 1) coverage.nonRing++;
      // Collect once; a different work's timeout is context only.
      if (dc->devHangReportedKernelIdxValid && dc->devCompletedKernelIdxValid &&
          dc->devHangReportedKernelIdx > dc->devCompletedKernelIdx && dc->devHangReportedKernelIdx <= dc->workFifoTail)
        timeouts.push_back({r, view.channelId, dc});
    }
  }
  for (const auto& channel : channels) {
    int channelId = channel.first;
    // Exclude only explicitly non-Ring channels. Negative Ring peers alone may
    // mean incomplete initialization; missing ranks or conflicting snapshots stay inconclusive.
    if (nRanks == expectedRanks && channel.second.nonRing == channel.second.present) {
      result.nonRingChannels++;
      continue;
    }
    result.traces.push_back(traceRingHead(ranks, nRanks, expectedRanks, channelId, timeouts));
    const auto& trace = result.traces.back();
    if (fp) reportRingTrace(fp, trace, ranks);
    bool printedHeader = false;
    auto ensureHeader = [&]() {
      if (!printedHeader) { fprintf(fp, "  channel %d:\n", channelId); printedHeader = true; }
    };
    for (int r = 0; r < nRanks; r++) {
      auto* myChannel = findChannelInRank(ranks[r].rh, channelId);
      if (!myChannel) { result.uncheckedEdges++; continue; }
      int myRank = ranks[r].rank;
      int prev = myChannel->state->ringPrev;
      if (prev < 0) { result.uncheckedEdges++; continue; }
      analyzerRankEntry key{prev, nullptr};
      auto* found = static_cast<analyzerRankEntry*>(bsearch(&key, ranks, nRanks, sizeof(*ranks), rankIndexCompare));
      auto* prevChannel = found ? findChannelInRank(found->rh, channelId) : nullptr;
      auto* prevSend = prevChannel ? findPeerInChannel(prevChannel, myRank, 0, 0) : nullptr;
      auto* myRecv = findPeerInChannel(myChannel, prev, 1, 0);
      if (!prevSend || !myRecv || !prevSend->connected || !myRecv->connected ||
          !(prevSend->readValid & RAS_DIAG_PEER_STEP_VALID) || !(myRecv->readValid & RAS_DIAG_PEER_STEP_VALID)) {
        result.uncheckedEdges++;
        continue;
      }
      // Still compare valid saved steps when either head/tail read failed.
      // Count the secondary check as incomplete instead of interpreting placeholders.
      bool headTailValid = (prevSend->readValid & RAS_DIAG_PEER_HEAD_VALID) &&
                           (myRecv->readValid & RAS_DIAG_PEER_TAIL_VALID);
      if (!headTailValid) result.uncheckedEdges++;
      int edgeResult = checkEdgeStepHeadTail(fp, ensureHeader, prev, myRank,
                           prevSend->devStep, myRecv->devStep, prevSend->head, myRecv->tail,
                           "prev.send.devStep", "my.recv.devStep", headTailValid);
      if (edgeResult == EDGE_ERROR) result.stepMismatches++;
      if (edgeResult == EDGE_WARN) result.inflightWarnings++;
    }
  }
  return result;
}

static analyzerResult_t analyzerCheckRingGraph(FILE* fp, const analyzerRankEntry* ranks, int nRanks, int expectedRanks) {
  if (fp == nullptr) return analyzerDataMissing;
  fprintf(fp, "\n[Check: RingGraph (saved steps, head/tail and consumption-head attribution)]\n");
  auto result = analyzeRingGraph(fp, ranks, nRanks, expectedRanks);
  if (result.uncheckedEdges)
    fprintf(fp, "  [INCONCLUSIVE] Legacy: %d edge check(s) incomplete; missing peer data or unreadable head/tail/step\n",
            result.uncheckedEdges);
  for (const auto& reason : ringGraphReasons(result)) fprintf(fp, "  %s\n", reason.c_str());
  fprintf(fp, "  Result: %s\n", ringGraphStatusName(result.status()));
  return analyzerSuccess;
}

static analyzerResult_t analyzerCheckP2pConnect(FILE* fp, const analyzerRankEntry* ranks, int nRanks) {
  if (fp == nullptr || ranks == nullptr || nRanks <= 0) return analyzerDataMissing;
  fprintf(fp, "\n[Check: P2pConnect (per p2p send/recv pair: devStep, head/tail)]\n");
  std::unordered_map<int, int> channelCount;
  for (int r = 0; r < nRanks; r++) {
    const analyzerChannelView* dc = ranks[r].rh->channels.data();
    for (int c = 0; c < ranks[r].rh->nChannels; c++) { channelCount[dc->channelId]++; dc++; }
  }
  std::vector<int> sortedChannels;
  sortedChannels.reserve(channelCount.size());
  for (auto& kv : channelCount) sortedChannels.push_back(kv.first);
  std::sort(sortedChannels.begin(), sortedChannels.end());

  int nBad = 0;
  int nInflightWarn = 0;
  int nPairsChecked = 0;
  for (int channelId : sortedChannels) {
    int nSkippedNoPeerRank = 0, nSkippedNoPeerChannel = 0, nSkippedNoRecvEntry = 0;
    bool printedHeader = false;
    auto ensureHeader = [&]() {
      if (!printedHeader) { fprintf(fp, "  channel %d:\n", channelId); printedHeader = true; }
    };
    for (int r = 0; r < nRanks; r++) {
      const analyzerChannelView* myChannel = findChannelInRank(ranks[r].rh, channelId);
      if (myChannel == nullptr) continue;
      int myRank = ranks[r].rank;
      const rasDiagPeer* const* dp = myChannel->peers.data();
      for (int i = 0; i < myChannel->state->nPeerEntries; i++) {
        if (!dp[i]->connected || dp[i]->direction != 0) continue;
        if (dp[i]->connector != 1) continue;
        int peer = dp[i]->peerRank;
        if (peer <= myRank) continue;
        analyzerRankEntry key{peer, nullptr};
        analyzerRankEntry* found = static_cast<analyzerRankEntry*>(bsearch(&key, ranks, nRanks, sizeof(*ranks), rankIndexCompare));
        if (!found)              { nSkippedNoPeerRank++; continue; }
        const analyzerChannelView* peerChannel = findChannelInRank(found->rh, channelId);
        if (!peerChannel)           { nSkippedNoPeerChannel++; continue; }
        const rasDiagPeer* peerRecv = findPeerInChannel(peerChannel, myRank, /*recv*/1, dp[i]->connector);
        if (!peerRecv)           { nSkippedNoRecvEntry++; continue; }
        nPairsChecked++;
        int edgeResult = checkEdgeStepHeadTail(fp, ensureHeader, myRank, peer,
                            dp[i]->devStep, peerRecv->devStep,
                            dp[i]->head, peerRecv->tail,
                            "send.devStep", "recv.devStep");
        if (edgeResult == EDGE_ERROR) { nBad++; continue; }
        if (edgeResult == EDGE_WARN) nInflightWarn++;
      }
    }
    if (nSkippedNoPeerRank || nSkippedNoPeerChannel || nSkippedNoRecvEntry) {
      ensureHeader();
      fprintf(fp, "    [WARN]  skipped");
      if (nSkippedNoPeerRank)  fprintf(fp, " %d pair(s) [peer rank has no diag block]", nSkippedNoPeerRank);
      if (nSkippedNoPeerChannel)  fprintf(fp, " %d pair(s) [peer rank missing this channel]", nSkippedNoPeerChannel);
      if (nSkippedNoRecvEntry) fprintf(fp, " %d pair(s) [peer's matching recv entry not found]", nSkippedNoRecvEntry);
      fprintf(fp, "\n");
    }
  }
  if (nPairsChecked == 0) {
    fprintf(fp, "  PASS (no comparable p2p (connector=1) pairs in received snapshots; "
                "coll connector pairs are covered by RingGraph)\n");
  } else if (nBad > 0) {
    fprintf(fp, "  FAIL (%d p2p pair(s) with devStep mismatch%s; %d pair(s) checked)\n",
            nBad, nInflightWarn ? "; additional inflight imbalances also detected" : "", nPairsChecked);
  } else if (nInflightWarn > 0) {
    fprintf(fp, "  WARNING: %d p2p pair(s) with inflight head/tail mismatch; %d pair(s) checked\n",
            nInflightWarn, nPairsChecked);
  } else {
    fprintf(fp, "  PASS (devStep matched on every checked p2p pair; %d pair(s) checked)\n", nPairsChecked);
  }
  return analyzerSuccess;
}

static analyzerResult_t analyzerCheckHangReported(FILE* fp, const analyzerRankEntry* ranks, int nRanks) {
  if (fp == nullptr || ranks == nullptr || nRanks <= 0) return analyzerDataMissing;
  fprintf(fp, "\n[Check: HangReportedKernelIdx (kernel idx is 1-based; idx=N means the N-th kernel ever submitted)]\n");
  std::unordered_map<uint64_t, std::unordered_set<int>> byIdx;
  std::unordered_set<int> uniqReportingRanks;
  int nUnknownChannels = 0;
  for (int r = 0; r < nRanks; r++) {
    const analyzerRankView* rh = ranks[r].rh;
    const analyzerChannelView* dc = rh->channels.data();
    for (int c = 0; c < rh->nChannels; c++) {
      if (!dc->state->devHangReportedKernelIdxValid) {
        nUnknownChannels++;
      } else if (dc->state->devHangReportedKernelIdx != 0) {
        byIdx[dc->state->devHangReportedKernelIdx].insert(rh->commRank);
        uniqReportingRanks.insert(rh->commRank);
      }
      dc++;
    }
  }
  int nReporting = (int)uniqReportingRanks.size();
  fprintf(fp, "  ranks self-reporting a hung kernel: %d / %d\n", nReporting, nRanks);
  std::vector<uint64_t> idxs;
  idxs.reserve(byIdx.size());
  for (auto& kv : byIdx) idxs.push_back(kv.first);
  std::sort(idxs.begin(), idxs.end());
  char rankBuf[320];
  for (uint64_t idx : idxs) {
    std::vector<int> sortedRanks(byIdx[idx].begin(), byIdx[idx].end());
    std::sort(sortedRanks.begin(), sortedRanks.end());
    bool truncated = formatCompactRankList(sortedRanks, rankBuf, sizeof(rankBuf));
    fprintf(fp, "  devHangReportedKernelIdx %lu: %zu rank(s) [%s%s]\n",
            (unsigned long)idx, sortedRanks.size(), rankBuf, truncated ? " truncated" : "");
  }
  if (nUnknownChannels > 0)
    fprintf(fp, "  [WARN] %d channel(s) had an unreadable hang-reported index (hang status unknown there)\n",
            nUnknownChannels);
  if (nReporting > 0)
    fprintf(fp, "  FAIL (%d rank(s) self-reported hang)\n", nReporting);
  else if (nUnknownChannels > 0)
    fprintf(fp, "  INCONCLUSIVE (no readable channel self-reported hang, but %d channel(s) unreadable)\n",
            nUnknownChannels);
  else
    fprintf(fp, "  PASS (no received rank self-reported hang)\n");
  return analyzerSuccess;
}

///////////////////////////////////////////////////////////////////////////////
// Renderers                                                                 //
///////////////////////////////////////////////////////////////////////////////

int analyzerFormatCommStateReport(FILE* fp, const rasDiagnosticsCommStateRecord* records, int nRecords,
                                  int nLegTimeouts, int singleCategory, const char* title, int* outAnalyzedComms) {
  if (outAnalyzedComms != nullptr) *outAnalyzedComms = 0;
  if (fp == nullptr) return -1;
  std::vector<analyzerCommView> comms;
  try {
    if (!analyzerBuildCommStateViews(records, nRecords, &comms)) return -1;
  } catch (...) {
    return -1;
  }
  time_t now = time(nullptr);
  char ts[64];
  strftime(ts, sizeof(ts), "%Y%m%d-%H%M%S", localtime(&now));
  fprintf(fp, "=== %s ===\n", title != nullptr ? title : "PCCL Online Hang Analyzer Report");
  fprintf(fp, "wall time      : %s\n", ts);
  fprintf(fp, "leg timeouts   : %d%s\n", nLegTimeouts, nLegTimeouts > 0 ? " (incomplete data!)" : "");
  fprintf(fp, "wire version   : 0x%x\n", RAS_DIAG_COMM_STATE_WIRE_VERSION);
  if (singleCategory >= 0 && singleCategory < ANALYZER_CAT_COUNT)
    fprintf(fp, "category       : %s\n", analyzerCategoryName(singleCategory));
  int analyzed = 0;
  for (const auto& comm : comms) {
    if (!analyzerCommUsable(fp, comm)) continue;
    fprintf(fp, "\n---- comm 0x%lx (%zu/%d ranks, %zu CommState records) ----\n",
            (unsigned long)comm.id.commHash, comm.ranks.size(), comm.nRanks, comm.nRecords);
    try {
      auto ranksVec = analyzerRankIndex(comm);
      const auto* ranks = ranksVec.data();
      int count = (int)ranksVec.size();
      if (singleCategory == -1 || singleCategory == ANALYZER_CAT_CONN_TYPE) analyzerCheckConnType(fp, ranks, count);
      if (singleCategory == -1 || singleCategory == ANALYZER_CAT_CONSISTENCY)
        analyzerCheckConsistency(fp, ranks, count, comm.nRanks);
      if (singleCategory == -1 || singleCategory == ANALYZER_CAT_RING_GRAPH) analyzerCheckRingGraph(fp, ranks, count, comm.nRanks);
      if (singleCategory == -1 || singleCategory == ANALYZER_CAT_P2P_CONNECT) analyzerCheckP2pConnect(fp, ranks, count);
      if (singleCategory == -1 || singleCategory == ANALYZER_CAT_HANG_REPORTED)
        analyzerCheckHangReported(fp, ranks, count);
    } catch (...) {
      return -1;
    }
    analyzed++;
  }
  if (analyzed == 0) fprintf(fp, "\n(no usable CommState snapshots)\n");
  fprintf(fp, "\n=== End of Report ===\n");
  if (ferror(fp)) return -1;
  if (outAnalyzedComms != nullptr) *outAnalyzedComms = analyzed;
  return 0;
}

///////////////////////////////////////////////////////////////////////////////
// Summary                                                                   //
///////////////////////////////////////////////////////////////////////////////

static void buildChannelCount(const analyzerRankEntry* ranks, int nRanks,
                           std::unordered_map<int, int>& channelCount) {
  for (int r = 0; r < nRanks; r++) {
    const analyzerChannelView* dc = ranks[r].rh->channels.data();
    for (int c = 0; c < ranks[r].rh->nChannels; c++) { channelCount[dc->channelId]++; dc++; }
  }
}

static void analyzerCollectConnType(uint64_t commHash, const analyzerRankEntry* ranks, int nRanks,
                            std::vector<analyzerSummaryMessage>& out) {
  int nInvalid = 0;
  std::unordered_map<int, int> badRanks, badChannels;
  for (int r = 0; r < nRanks; r++) {
    const analyzerRankView* rh = ranks[r].rh;
    const analyzerChannelView* dc = rh->channels.data();
    for (int c = 0; c < rh->nChannels; c++) {
      int chanBad = (!analyzerConnTypeIsValid(dc->state->ringSendConn))
                  + (!analyzerConnTypeIsValid(dc->state->ringRecvConn))
                  + (!analyzerConnTypeIsValid(dc->state->treeUpConn))
                  + (!analyzerConnTypeIsValid(dc->state->treeDownConn))
                  + (!analyzerConnTypeIsValid(dc->state->fcConnType));
      if (chanBad) { nInvalid += chanBad; badRanks[rh->commRank]++; badChannels[dc->channelId]++; }
      dc++;
    }
  }
  if (nInvalid == 0) return;
  char buf[256];
  snprintf(buf, sizeof(buf), "%d invalid conn type(s) across %zu rank(s) / %zu channel(s)",
           nInvalid, badRanks.size(), badChannels.size());
  out.push_back({commHash, buf, false});
}

static void analyzerCollectConsistency(uint64_t commHash, const analyzerRankEntry* ranks, int nRanks,
                               int expectedRanks, std::vector<analyzerSummaryMessage>& out) {
  int minN = ranks[0].rh->nChannels, maxN = minN;
  for (int r = 1; r < nRanks; r++) {
    int n = ranks[r].rh->nChannels;
    if (n < minN) minN = n;
    if (n > maxN) maxN = n;
  }
  if (minN != maxN) {
    char buf[256];
    snprintf(buf, sizeof(buf), "ranks have inconsistent nChannels (range %d..%d)", minN, maxN);
    out.push_back({commHash, buf, true});
  }

  std::unordered_map<int, int> channelCount;
  buildChannelCount(ranks, nRanks, channelCount);
  int nDivergent = 0;
  size_t nUnavailable = 0;
  for (auto& kv : channelCount) {
    int channelId = kv.first;
    nUnavailable += std::max(0, expectedRanks - nRanks);
    uint64_t expectedCmpl = 0, expectedHang = 0;
    bool initialized = false, diverged = false;
    for (int r = 0; r < nRanks; r++) {
      const analyzerChannelView* dc = findChannelInRank(ranks[r].rh, channelId);
      if (!analyzerConsistencyStateValid(dc)) { nUnavailable++; continue; }
      if (!initialized) {
        expectedCmpl = dc->state->devCompletedKernelIdx;
        expectedHang = dc->state->devHangReportedKernelIdx;
        initialized = true;
        continue;
      }
      if (dc->state->devCompletedKernelIdx != expectedCmpl || dc->state->devHangReportedKernelIdx != expectedHang) {
        diverged = true;
      }
    }
    if (diverged) nDivergent++;
  }
  if (channelCount.empty()) {
    out.push_back({commHash, "INCONCLUSIVE: no channel state available", true});
  } else if (nUnavailable > 0) {
    char buf[256];
    snprintf(buf, sizeof(buf), "INCONCLUSIVE coverage: %zu rank-channel state(s) missing or unreadable", nUnavailable);
    out.push_back({commHash, buf, true});
  }
  if (nDivergent == 0) return;
  char buf[256];
  snprintf(buf, sizeof(buf), "%d channel(s) divergent in completed-or-hang-reported kernel idx across ranks", nDivergent);
  out.push_back({commHash, buf, false});
}

static ringGraphStatus analyzerCollectRingGraph(uint64_t commHash, const analyzerRankEntry* ranks, int nRanks, int expectedRanks,
                                               std::vector<analyzerSummaryMessage>& out) {
  auto result = analyzeRingGraph(nullptr, ranks, nRanks, expectedRanks);
  for (const auto& trace : result.traces) {
    if (trace.status != RING_TRACE_SUSPECT) continue;
    const auto& firstCandidate = trace.candidates.front();
    char buf[320];
    snprintf(buf, sizeof(buf), "HeadRingTrace channel %d seq=%lu suspect rank%d -> rank%d: collective=%s protocol=%s; "
                              "%zu terminal boundary candidate(s), first shown; see detailed report; not physical root cause",
             trace.channelId, trace.seqNumber, firstCandidate.sourceRank, firstCandidate.destinationRank,
             analyzerFuncToString(trace.collective), analyzerProtoToString(trace.protocol), trace.candidates.size());
    out.push_back({commHash, buf, true});
  }
  for (const auto& reason : ringGraphReasons(result)) out.push_back({commHash, reason, true});
  if (result.stepMismatches)
    out.push_back({commHash, std::to_string(result.stepMismatches) + " ring edge(s) with step mismatch", false});
  if (result.inflightWarnings)
    out.push_back({commHash, std::to_string(result.inflightWarnings) + " ring edge(s) with head/tail imbalance", true});
  if (result.uncheckedEdges)
    out.push_back({commHash, std::to_string(result.uncheckedEdges) +
                            " legacy edge check(s) incomplete: missing peer data or unreadable head/tail/step", true});
  return result.status();
}

static void analyzerCollectP2pConnect(uint64_t commHash, const analyzerRankEntry* ranks, int nRanks,
                              std::vector<analyzerSummaryMessage>& out) {
  std::unordered_map<int, int> channelCount;
  buildChannelCount(ranks, nRanks, channelCount);
  int nMismatch = 0, nInflightWarn = 0;
  std::unordered_map<int, int> errorChannels, warnChannels;
  for (auto& kv : channelCount) {
    int channelId = kv.first;
    for (int r = 0; r < nRanks; r++) {
      const analyzerChannelView* myChannel = findChannelInRank(ranks[r].rh, channelId);
      if (myChannel == nullptr) continue;
      int myRank = ranks[r].rank;
      const rasDiagPeer* const* dp = myChannel->peers.data();
      for (int i = 0; i < myChannel->state->nPeerEntries; i++) {
        if (!dp[i]->connected || dp[i]->direction != 0) continue;
        if (dp[i]->connector != 1) continue;
        int peer = dp[i]->peerRank;
        if (peer <= myRank) continue;
        analyzerRankEntry key{peer, nullptr};
        analyzerRankEntry* found = static_cast<analyzerRankEntry*>(bsearch(&key, ranks, nRanks, sizeof(*ranks), rankIndexCompare));
        if (!found) continue;
        const analyzerChannelView* peerChannel = findChannelInRank(found->rh, channelId);
        if (!peerChannel) continue;
        const rasDiagPeer* peerRecv = findPeerInChannel(peerChannel, myRank, 1, dp[i]->connector);
        if (!peerRecv) continue;
        int cls = classifyEdge(dp[i]->devStep, peerRecv->devStep, dp[i]->head, peerRecv->tail);
        if (cls == EDGE_ERROR) { nMismatch++; errorChannels[channelId]++; }
        else if (cls == EDGE_WARN) { nInflightWarn++; warnChannels[channelId]++; }
      }
    }
  }
  if (nMismatch > 0) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%d p2p pair(s) with step mismatch across %zu channel(s)",
             nMismatch, errorChannels.size());
    out.push_back({commHash, buf, false});
  }
  if (nInflightWarn > 0) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%d p2p pair(s) with head/tail imbalance across %zu channel(s)",
             nInflightWarn, warnChannels.size());
    out.push_back({commHash, buf, true});
  }
}

static void analyzerCollectHangReported(uint64_t commHash, const analyzerRankEntry* ranks, int nRanks,
                                         std::vector<analyzerSummaryMessage>& out) {
  std::unordered_map<uint64_t, std::unordered_map<int, int>> agg;
  int nUnknown = 0;
  for (int r = 0; r < nRanks; r++) {
    const analyzerRankView* rh = ranks[r].rh;
    const analyzerChannelView* dc = rh->channels.data();
    for (int c = 0; c < rh->nChannels; c++) {
      if (!dc->state->devHangReportedKernelIdxValid) {
        nUnknown++;
      } else if (dc->state->devHangReportedKernelIdx != 0) {
        agg[dc->state->devHangReportedKernelIdx][rh->commRank]++;
      }
      dc++;
    }
  }
  if (nUnknown > 0) {
    char ubuf[128];
    snprintf(ubuf, sizeof(ubuf), "%d channel(s) with unreadable hang-reported index (hang status unknown)",
             nUnknown);
    out.push_back({commHash, ubuf, true});
  }
  if (agg.empty()) return;
  std::unordered_map<int, int> allRanks;
  for (auto& kv : agg) for (auto& r : kv.second) allRanks[r.first]++;
  char buf[256];
  snprintf(buf, sizeof(buf), "%zu distinct hang-reported kernel idx value(s) from %zu/%d rank(s)",
           agg.size(), allRanks.size(), nRanks);
  out.push_back({commHash, buf, false});
}

int analyzerFormatCommStateSummary(FILE* fp, const rasDiagnosticsCommStateRecord* records, int nRecords) {
  if (fp == nullptr) return -1;
  std::vector<analyzerCommView> comms;
  std::vector<analyzerSummaryMessage> byCategory[ANALYZER_CAT_COUNT];
  int errorComms[ANALYZER_CAT_COUNT] = {};
  int warnComms[ANALYZER_CAT_COUNT] = {};

  int analyzed = 0;
  std::vector<ringGraphStatus> ringStatuses;
  try {
    if (!analyzerBuildCommStateViews(records, nRecords, &comms)) return -1;
    for (const auto& comm : comms) {
      if (analyzerCommUsable(fp, comm)) {
        auto ranksVec = analyzerRankIndex(comm);
        const auto* ranks = ranksVec.data();
        int nRanks = (int)ranksVec.size();
        if (nRanks > 0) {
          size_t previousSizes[ANALYZER_CAT_COUNT];
          for (int cat = 0; cat < ANALYZER_CAT_COUNT; cat++) previousSizes[cat] = byCategory[cat].size();
          uint64_t h = comm.id.commHash;
          analyzerCollectConnType(h, ranks, nRanks, byCategory[ANALYZER_CAT_CONN_TYPE]);
          analyzerCollectConsistency(h, ranks, nRanks, comm.nRanks, byCategory[ANALYZER_CAT_CONSISTENCY]);
          ringStatuses.push_back(analyzerCollectRingGraph(h, ranks, nRanks, comm.nRanks, byCategory[ANALYZER_CAT_RING_GRAPH]));
          analyzerCollectP2pConnect(h, ranks, nRanks, byCategory[ANALYZER_CAT_P2P_CONNECT]);
          analyzerCollectHangReported(h, ranks, nRanks, byCategory[ANALYZER_CAT_HANG_REPORTED]);
          // Classify per collected entry: an entry counts as ERROR only if it
          // produced an error-severity finding; same-hash comms stay separate.
          for (int cat = 0; cat < ANALYZER_CAT_COUNT; cat++) {
            size_t prev = previousSizes[cat];
            size_t now = byCategory[cat].size();
            if (now <= prev) continue;
            bool hasErrorFinding = false;
            for (size_t i = prev; i < now; i++) {
              if (!byCategory[cat][i].isWarn) hasErrorFinding = true;
            }
            if (hasErrorFinding) errorComms[cat]++;
            else warnComms[cat]++;
          }
          analyzed++;
        }
      } else {
        ringStatuses.push_back(RING_GRAPH_INCONCLUSIVE);
        byCategory[ANALYZER_CAT_RING_GRAPH].push_back(
            {comm.id.commHash, "[INCONCLUSIVE] no usable rank diagnostic snapshots", true});
      }
    }
  } catch (...) {
    return -1;
  }

  if (analyzed == 0 && ringStatuses.empty()) {
    fprintf(fp, "(no usable CommState snapshots)\n\n");
    return 0;
  }
  for (int cat = 0; cat < ANALYZER_CAT_COUNT; cat++) {
    auto& findings = byCategory[cat];
    if (cat == ANALYZER_CAT_RING_GRAPH) {
      ringGraphStatus status = RING_GRAPH_PASS;
      for (auto commStatus : ringStatuses) status = std::max(status, commStatus);
      int affectedComms = std::count(ringStatuses.begin(), ringStatuses.end(), status);
      if (status == RING_GRAPH_PASS) fprintf(fp, "# ringgraph PASS\n");
      else fprintf(fp, "# ringgraph %d/%zu comms %s\n", affectedComms, ringStatuses.size(), ringGraphStatusName(status));
      for (const auto& finding : findings)
        fprintf(fp, "  0x%lx : %s\n", (unsigned long)finding.commHash, finding.brief.c_str());
      continue;
    }
    if (analyzed == 0) continue;
    bool hasError = false, hasWarn = false;
    for (auto& f : findings) { if (f.isWarn) hasWarn = true; else hasError = true; }
    if (hasError) {
      fprintf(fp, "# %s %d/%d comms ERROR\n", analyzerCategoryName(cat), errorComms[cat], analyzed);
    } else if (hasWarn) {
      fprintf(fp, "# %s %d/%d comms WARNING\n", analyzerCategoryName(cat), warnComms[cat], analyzed);
    } else {
      fprintf(fp, "# %s PASS\n", analyzerCategoryName(cat));
      continue;
    }
    for (auto& f : findings) {
      fprintf(fp, "  0x%lx : %s\n", (unsigned long)f.commHash, f.brief.c_str());
    }
  }
  fprintf(fp, "\n");
  return ferror(fp) ? -1 : 0;
}

struct analyzerFileHeader {
  uint32_t magic;
  uint32_t version;
  int32_t nData;
  int32_t nLegTimeouts;
};
static_assert(sizeof(analyzerFileHeader) == 16, "stable analyzer file header");

static int analyzerBuildPath(char* buf, int n, const char* dir,
                             const char* prefix, const char* suffix) {
  char hostname[64] = {0};
  gethostname(hostname, sizeof(hostname));
  hostname[sizeof(hostname) - 1] = '\0';
  for (char* p = hostname; *p; p++) if (*p == '.') { *p = '\0'; break; }
  time_t t = time(nullptr);
  struct tm tm;
  localtime_r(&t, &tm);
  char ts[32];
  strftime(ts, sizeof(ts), "%Y%m%d_%H%M%S", &tm);
  return snprintf(buf, n, "%s/%s_%s_pid-%d_%s.%s",
                  dir, prefix, hostname, (int)getpid(), ts, suffix);
}

int analyzerDumpCommStateData(const char* dir, const rasDiagnosticsCommStateRecord* records,
                              int nRecords, int nLegTimeouts) {
  if (!dir || nLegTimeouts < 0 || nRecords < 0 || (nRecords > 0 && records == nullptr) ||
      (size_t)nRecords > PCCL_RAS_ANALYZER_MAX_BLOB_SIZE / sizeof(*records)) return -1;
  // Preserve raw snapshots so offline analysis can skip malformed ranks and report partial coverage.
  char path[PATH_MAX + 1];
  analyzerBuildPath(path, sizeof(path), dir, "pccl_diag_data", "bin");
  FILE* fp = fopen(path, "wb");
  if (!fp) return -1;
  const size_t bytes = (size_t)nRecords * sizeof(*records);
  analyzerFileHeader header = {PCCL_RAS_ANALYZER_MAGIC, 2, (int32_t)bytes, nLegTimeouts};
  bool ok = fwrite(&header, sizeof(header), 1, fp) == 1;
  if (ok && bytes) ok = fwrite(records, 1, bytes, fp) == bytes;
  if (fclose(fp) != 0) ok = false;
  return ok ? 0 : -1;
}

rasDiagnosticsCommStateRecord* analyzerLoadCommStateData(FILE* fp, int* outNRecords, int* outLegTimeouts) {
  if (outNRecords) *outNRecords = 0;
  if (outLegTimeouts) *outLegTimeouts = 0;
  analyzerFileHeader header;
  if (!fp || fread(&header, sizeof(header), 1, fp) != 1 || header.magic != PCCL_RAS_ANALYZER_MAGIC) return nullptr;
  if (header.version != 2) {
    fprintf(stderr, "analyzerLoadCommStateData: unsupported file version %u; expected version 2. "
                    "Read historical files with the matching PCCL version.\n", (unsigned)header.version);
    return nullptr;
  }
  if (header.nData < 0 || header.nData > PCCL_RAS_ANALYZER_MAX_BLOB_SIZE || header.nLegTimeouts < 0) return nullptr;
  std::unique_ptr<char, decltype(&free)> data((char*)malloc(header.nData ? header.nData : 1), free);
  if (!data) return nullptr;
  size_t bytesRead = fread(data.get(), 1, header.nData, fp);
  if (bytesRead != (size_t)header.nData || ferror(fp))
    fprintf(stderr, "analyzerLoadCommStateData: short read; using %zu of %d payload bytes\n", bytesRead, header.nData);
  else if (fgetc(fp) != EOF)
    fprintf(stderr, "analyzerLoadCommStateData: ignoring trailing file data\n");
  int count = bytesRead / sizeof(rasDiagnosticsCommStateRecord);
  if (bytesRead % sizeof(rasDiagnosticsCommStateRecord) != 0)
    fprintf(stderr, "analyzerLoadCommStateData: ignoring an incomplete final record\n");
  if (header.nData > 0 && count == 0) return nullptr;
  try {
    std::vector<analyzerCommView> comms;
    if (!analyzerBuildCommStateViews(reinterpret_cast<const rasDiagnosticsCommStateRecord*>(data.get()), count, &comms))
      return nullptr;
    bool readable = count == 0, damaged = false;
    for (const auto& comm : comms) {
      if (!comm.ranks.empty() || comm.unavailable) readable = true;
      if (comm.malformed) damaged = true;
    }
    if (damaged) fprintf(stderr, "analyzerLoadCommStateData: malformed rank snapshots will be skipped\n");
    if (!readable) return nullptr;
  } catch (...) {
    return nullptr;
  }
  if (outNRecords) *outNRecords = count;
  if (outLegTimeouts) *outLegTimeouts = header.nLegTimeouts;
  return reinterpret_cast<rasDiagnosticsCommStateRecord*>(data.release());
}

int analyzerDumpCommStateReport(const char* dir, const rasDiagnosticsCommStateRecord* records,
                                int nRecords, int nLegTimeouts) {
  if (!dir) return -1;
  int written = 0;
  for (int category = 0; category < ANALYZER_CAT_COUNT; category++) {
    char path[PATH_MAX + 1], prefix[64];
    snprintf(prefix, sizeof(prefix), "pccl_diag_report_%s", analyzerCategoryName(category));
    analyzerBuildPath(path, sizeof(path), dir, prefix, "log");
    FILE* fp = fopen(path, "w");
    if (!fp) continue;
    int result = analyzerFormatCommStateReport(fp, records, nRecords, nLegTimeouts, category, nullptr);
    if (fclose(fp) != 0) result = -1;
    if (result == 0) written++;
  }
  return written;
}
