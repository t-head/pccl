/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_CE_COLL_DIRECT_TREE_H_
#define PCCL_CE_COLL_DIRECT_TREE_H_

#include "comm.h"
#include <algorithm>
#include <cstring>
#include <stdint.h>

static constexpr int maxTreeRanks = NCCL_MAX_LOCAL_RANKS;
static constexpr int maxTrees = 16;
static constexpr int maxTreeEdges = 128;

struct treeEdge {
  uint8_t dstRank;
  uint8_t treeIdx;
  uint8_t depth;
};

struct treePlan {
  bool valid;
  bool hasRootWriteback;
  int numTrees;
  int maxDepth;
  int numMyEdges;
  struct treeEdge myEdges[maxTreeEdges];
  int numMyRootWbEdges;
  struct treeEdge myRootWbEdges[maxTrees];
};

struct rootPlans {
  bool initialized;
  bool rootDirectAllIcn;
  struct treePlan singleTree; // Min-hop ICN-only BFS tree for small messages when !rootDirectAllIcn
  struct treePlan multiTree;   // Max-bandwidth M edge-disjoint directed spanning trees
};

struct cspCtx {
  int n;
  int root;
  int M;
  int maxD;
  int maxSteps;
  int steps;
  int avail[maxTreeRanks][maxTreeRanks];
  int parent[maxTrees][maxTreeRanks];
  int depth[maxTrees][maxTreeRanks];
};

static int maxFlow(int n, const int cap[maxTreeRanks][maxTreeRanks], int s, int t);
static void buildSingleTree(int n, const int cap[maxTreeRanks][maxTreeRanks], int root, int myRank, struct treePlan* plan);
static bool buildMultiTree(int n, const int cap[maxTreeRanks][maxTreeRanks], int root, int myRank, int M, struct treePlan* plan);

static void initRootPlans(int n, const int* topoArray, int rootRank, int myRank, struct rootPlans* rp) {
  if (n < 2 || n > maxTreeRanks) return;

  int cap[maxTreeRanks][maxTreeRanks];
  memset(cap, 0, sizeof(cap));
  bool allDirect = true;
  for (int u = 0; u < n; u++) {
    for (int v = 0; v < n; v++) {
      if (u == v) continue;
      int c = topoArray[u * n + v];
      cap[u][v] = c;
      if (u == rootRank && c <= 0) allDirect = false;
    }
  }
  rp->rootDirectAllIcn = allDirect;

  // Normalize symmetric link multiplicities by GCD
  int capGcd = 0;
  for (int u = 0; u < n; u++) {
    for (int v = 0; v < n; v++) {
      int c = cap[u][v];
      if (c > 0) {
        if (capGcd == 0) {
          capGcd = c;
        } else {
          int a = capGcd, b = c;
          while (b != 0) { int t = a % b; a = b; b = t; }
          capGcd = a;
        }
      }
    }
  }
  if (capGcd > 1) {
    for (int u = 0; u < n; u++) {
      for (int v = 0; v < n; v++) cap[u][v] /= capGcd;
    }
  }

  int minCut = 1000000;
  for (int v = 0; v < n; v++) {
    if (v == rootRank) continue;
    int f = maxFlow(n, cap, rootRank, v);
    if (f < minCut) minCut = f;
  }
  if (minCut <= 0) return;

  // 1. Single min-hop ICN-only tree (avoids SYS PCIe links for small messages when !allDirect).
  if (!rp->rootDirectAllIcn) {
    buildSingleTree(n, cap, rootRank, myRank, &rp->singleTree);
  }

  // 2. Full-bandwidth M_max edge-disjoint directed spanning trees.
  int fullM = std::min(minCut, maxTrees);
  if (fullM >= 2) {
    buildMultiTree(n, cap, rootRank, myRank, fullM, &rp->multiTree);
  }

  INFO(NCCL_TUNING,
       "CE Direct Broadcast plan rank %d root %d allIcn %d single(M=%d,H=%d) multi(M=%d,H=%d,wb=%d)",
       myRank, rootRank, (int)rp->rootDirectAllIcn,
       rp->singleTree.numTrees, rp->singleTree.maxDepth,
       rp->multiTree.numTrees, rp->multiTree.maxDepth, (int)rp->multiTree.hasRootWriteback);
}

// Compute max flow from s to t via Edmonds-Karp (BFS augmenting paths).
// Used by initRootPlans() to obtain minCut = min_{v != root} maxFlow(root, v),
// which gives the exact max number of edge-disjoint spanning trees (Edmonds' theorem).
static int maxFlow(int n, const int cap[maxTreeRanks][maxTreeRanks], int s, int t) {
  int flow[maxTreeRanks][maxTreeRanks];
  memset(flow, 0, sizeof(flow));
  int total = 0;
  int parent[maxTreeRanks];
  int queue[maxTreeRanks];
  while (true) {
    // Step 1. BFS to find a path from s to t along edges with residual capacity > 0.
    for (int i = 0; i < n; i++) parent[i] = -1;
    parent[s] = s; // From s point starting
    int qh = 0, qt = 0;
    queue[qt++] = s;
    while (qh < qt && parent[t] == -1) {
      int u = queue[qh++];
      for (int v = 0; v < n; v++) {
        if (parent[v] == -1 && cap[u][v] - flow[u][v] > 0) {
          parent[v] = u;
          queue[qt++] = v;
        }
      }
    }
    if (parent[t] == -1) break;

    // Step 2. Walk back t -> s to find the bottleneck residual capacity on this path.
    int aug = 1000000;
    for (int v = t; v != s; v = parent[v]) {
      int u = parent[v];
      int rem = cap[u][v] - flow[u][v];
      if (rem < aug) aug = rem;
    }

    // Step 3. Push `aug` along the path; subtract on reverse edges so later rounds
    //         can cancel/reroute flow if an earlier path blocked a better assignment.
    for (int v = t; v != s; v = parent[v]) {
      int u = parent[v];
      flow[u][v] += aug;
      flow[v][u] -= aug;
    }
    total += aug;
  }
  return total;
}

// Convert global tree tables (parent[t][v], depth[t][v]) into this rank's local treePlan:
//   1. Extract only outgoing edges owned by myRank (parent[t][v] == myRank) and track maxDepth
//   2. Sort myEdges[] by (depth, dstRank, treeIdx) so adjacent sub-chunks coalesce into 1 DMA op
//   3. Assign idle reverse links (depth-1 child -> root at depth 2) for zero-step out-of-place writeback
//   4. Mark plan->valid = (numTrees > 0 && maxDepth > 0)
static void populateTreePlan(int n, const int cap[maxTreeRanks][maxTreeRanks], int root, int myRank, int numTrees, 
                              const int (*parent)[maxTreeRanks], const int (*depth)[maxTreeRanks], struct treePlan* plan) {
  memset(plan, 0, sizeof(*plan));
  plan->numTrees = numTrees;
  int maxDepth = 0;
  for (int t = 0; t < numTrees; t++) {
    for (int v = 0; v < n; v++) {
      if (v == root) continue;
      if (depth[t][v] > maxDepth) maxDepth = depth[t][v];
      if (parent[t][v] == myRank) {
        if (plan->numMyEdges >= maxTreeEdges) return;
        struct treeEdge e;
        e.dstRank = (uint8_t)v;
        e.treeIdx = (uint8_t)t;
        e.depth = (uint8_t)depth[t][v];
        plan->myEdges[plan->numMyEdges++] = e;
      }
    }
  }
  plan->maxDepth = maxDepth;
  // Sort by (depth, dstRank, treeIdx) so consecutive sub-chunks on the same link coalesce.
  std::sort(plan->myEdges, plan->myEdges + plan->numMyEdges,
            [](const struct treeEdge& a, const struct treeEdge& b) {
              if (a.depth != b.depth) return a.depth < b.depth;
              if (a.dstRank != b.dstRank) return a.dstRank < b.dstRank;
              return a.treeIdx < b.treeIdx;
            });

  // Out-of-place RX writeback to root over idle incoming links (child -> root at depth 2).
  // Since no spanning tree uses any edge entering root, all cap[child][root] links are idle.
  if (maxDepth >= 2) {
    int wbRem[maxTreeRanks];
    for (int u = 0; u < n; u++) wbRem[u] = cap[u][root];
    bool wbComplete = true;
    for (int t = 0; t < numTrees; t++) {
      int chosenChild = -1;
      for (int v = 0; v < n; v++) {
        if (v != root && parent[t][v] == root && wbRem[v] > 0) {
          if (chosenChild == -1 || wbRem[v] > wbRem[chosenChild]) {
            chosenChild = v;
          }
        }
      }
      if (chosenChild < 0) {
        wbComplete = false;
        break;
      }
      wbRem[chosenChild]--;
      if (chosenChild == myRank) {
        struct treeEdge e;
        e.dstRank = (uint8_t)root;
        e.treeIdx = (uint8_t)t;
        e.depth = 2;
        plan->myRootWbEdges[plan->numMyRootWbEdges++] = e;
      }
    }
    plan->hasRootWriteback = wbComplete;
    if (!wbComplete) {
      plan->numMyRootWbEdges = 0;
    }
  }
  plan->valid = (numTrees > 0 && maxDepth > 0);
}

// Build a single min-hop, ICN-only spanning tree for small messages (used when
// root cannot reach all ranks via direct ICN links).
// Expands layer by layer (d = 0, 1, ...): for each unvisited receiver v, looks
// back at all senders u in layer d and picks the direct ICN parent with the
// highest link multiplicity (cap[u][v] > 0).
static void buildSingleTree(
    int n, const int cap[maxTreeRanks][maxTreeRanks],
    int root, int myRank, struct treePlan* plan) {
  int parent[1][maxTreeRanks];
  int depth[1][maxTreeRanks];
  for (int v = 0; v < n; v++) {
    parent[0][v] = -1;
    depth[0][v] = -1;
  }
  depth[0][root] = 0;
  int visited = 1;

  // Layer-by-layer BFS: round d discovers all ranks at distance d + 1.
  for (int d = 0; d < n && visited < n; d++) {
    for (int v = 0; v < n; v++) {
      if (depth[0][v] != -1) continue; // already reached at a shallower hop
      // Pick the widest direct ICN parent u from layer d (cap == 0 is skipped).
      int bestU = -1;
      int bestCap = 0;
      for (int u = 0; u < n; u++) {
        if (depth[0][u] == d && cap[u][v] > bestCap) {
          bestCap = cap[u][v];
          bestU = u;
        }
      }
      if (bestU != -1) {
        parent[0][v] = bestU;
        depth[0][v] = d + 1; // eligible as a parent only in round d + 1
        visited++;
      }
    }
  }

  // Only populate plan if all ranks are reachable over ICN; otherwise plan->valid stays false.
  if (visited == n) {
    populateTreePlan(n, cap, root, myRank, 1, parent, depth, plan);
  }
}

static bool cspBacktrack(struct cspCtx* ctx, int rem) {
  if (++ctx->steps > ctx->maxSteps) return false;
  if (rem == 0) return true;

  int bestT = -1, bestV = -1;
  int bestKey0 = 1000000, bestKey1 = 1000000, bestKey2 = 1000000;
  int bestReadyCount = 0;
  int bestReadyU[maxTreeRanks];
  int bestReadyD[maxTreeRanks];
  int bestReadyCap[maxTreeRanks];

  for (int t = 0; t < ctx->M; t++) {
    for (int v = 0; v < ctx->n; v++) {
      if (v == ctx->root || ctx->parent[t][v] != -1) continue;
      int readyCount = 0;
      int potCount = 0;
      int minReadyD = 1000;
      int rU[maxTreeRanks];
      int rD[maxTreeRanks];
      int rCap[maxTreeRanks];
      for (int u = 0; u < ctx->n; u++) {
        int c = ctx->avail[u][v];
        if (c <= 0) continue;
        int du = ctx->depth[t][u];
        if (du >= 0 && du <= ctx->maxD - 1) {
          rU[readyCount] = u;
          rD[readyCount] = du;
          rCap[readyCount] = c;
          if (du < minReadyD) minReadyD = du;
          readyCount++;
        } else if (du == -1 && ctx->maxD >= 2) {
          potCount++;
        }
      }
      if (readyCount == 0 && potCount == 0) return false;
      if (readyCount > 0) {
        int k0 = readyCount + potCount;
        int k1 = readyCount;
        int k2 = minReadyD;
        if (bestT == -1 || k0 < bestKey0 ||
            (k0 == bestKey0 && (k1 < bestKey1 || (k1 == bestKey1 && k2 < bestKey2)))) {
          bestT = t;
          bestV = v;
          bestKey0 = k0;
          bestKey1 = k1;
          bestKey2 = k2;
          bestReadyCount = readyCount;
          for (int i = 0; i < readyCount; i++) {
            bestReadyU[i] = rU[i];
            bestReadyD[i] = rD[i];
            bestReadyCap[i] = rCap[i];
          }
          if (k0 == 1) goto picked;
        }
      }
    }
  }

picked:
  if (bestT == -1) return false;

  // Prefer shallowest parent depth, then highest remaining link multiplicity.
  int order[maxTreeRanks];
  for (int i = 0; i < bestReadyCount; i++) order[i] = i;
  std::sort(order, order + bestReadyCount, [&](int a, int b) {
    if (bestReadyD[a] != bestReadyD[b]) return bestReadyD[a] < bestReadyD[b];
    if (bestReadyCap[a] != bestReadyCap[b]) return bestReadyCap[a] > bestReadyCap[b];
    return bestReadyU[a] < bestReadyU[b];
  });

  for (int i = 0; i < bestReadyCount; i++) {
    int idx = order[i];
    int u = bestReadyU[idx];
    int du = bestReadyD[idx];
    ctx->avail[u][bestV]--;
    ctx->parent[bestT][bestV] = u;
    ctx->depth[bestT][bestV] = du + 1;
    if (cspBacktrack(ctx, rem - 1)) return true;
    ctx->avail[u][bestV]++;
    ctx->parent[bestT][bestV] = -1;
    ctx->depth[bestT][bestV] = -1;
  }
  return false;
}

// Pack M edge-disjoint directed spanning trees with minimum possible max depth H.
// Uses iterative deepening (d = 2 .. n - 1) so the first feasible solution is depth-optimal.
static bool buildMultiTree(int n, const int cap[maxTreeRanks][maxTreeRanks], int root, int myRank, int M, struct treePlan* plan) {
  struct cspCtx ctx;
  for (int d = 2; d <= n - 1; d++) {
    // Step 1: Reset search context and copy fresh link capacities for depth bound d.
    ctx.n = n;
    ctx.root = root;
    ctx.M = M;
    ctx.maxD = d;
    ctx.maxSteps = 20000;
    ctx.steps = 0;
    int rootOut = 0;
    for (int u = 0; u < n; u++) {
      for (int v = 0; v < n; v++) ctx.avail[u][v] = cap[u][v];
      rootOut += cap[root][u];
    }
    for (int t = 0; t < M; t++) {
      for (int v = 0; v < n; v++) {
        ctx.parent[t][v] = -1;
        ctx.depth[t][v] = -1;
      }
      ctx.depth[t][root] = 0;
    }
    // Step 2. Symmetry breaking: when root's total out-degree equals M, each tree must
    //         take exactly one distinct outgoing link from root; pre-assign them up front
    //         to eliminate M! equivalent tree-index permutations.
    int rem = M * (n - 1);
    if (M == rootOut) {
      int idx = 0;
      for (int v = 0; v < n; v++) {
        for (int c = 0; c < cap[root][v]; c++) {
          ctx.avail[root][v]--;
          ctx.parent[idx][v] = root;
          ctx.depth[idx][v] = 1;
          idx++;
          rem--;
        }
      }
    }
    // Step 3. Solve remaining slots and populate this rank's local edge plan on success.
    if (cspBacktrack(&ctx, rem)) {
      populateTreePlan(n, cap, root, myRank, M, ctx.parent, ctx.depth, plan);
      return plan->valid;
    }
  }
  return false;
}

#endif // PCCL_CE_COLL_DIRECT_TREE_H_
