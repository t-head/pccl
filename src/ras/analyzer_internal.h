/**************************************************************************
* SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
*
* SPDX-License-Identifier: Apache-2.0
*
* See LICENSE.txt for more license information
**************************************************************************/

#ifndef PCCL_ANALYZER_INTERNAL_H_
#define PCCL_ANALYZER_INTERNAL_H_

#include "ras_wire.h"
#include <vector>

#ifndef NCCL_DEVICE_H_
typedef enum { CONN_NORMAL=0, CONN_ICN, CONN_PCIE, CONN_SHM, CONN_GDRDMA,
               CONN_RDMA, CONN_SOCKET, CONN_NET_EXT, CONN_NUM } ncclConn_t;
#endif

// These indexes own only small descriptors. Channel/connection state stays in
// the caller's record array.
struct analyzerChannelView {
  int channelId;
  const rasDiagChannel* state;
  std::vector<const rasDiagPeer*> peers;
};
struct analyzerRankView {
  int commRank;
  int nChannels;
  std::vector<analyzerChannelView> channels;
};
struct analyzerRankEntry {
  int rank;
  const analyzerRankView* rh;
};

static const analyzerChannelView* findChannelInRank(const analyzerRankView* rank, int channelId) {
  for (const auto& channel : rank->channels) if (channel.channelId == channelId) return &channel;
  return nullptr;
}

static const rasDiagPeer* findPeerInChannel(const analyzerChannelView* channel, int peerRank,
                                           uint8_t direction, uint8_t connector) {
  for (const auto* peer : channel->peers)
    if (peer->peerRank == peerRank && peer->direction == direction && peer->connector == connector) return peer;
  return nullptr;
}

#endif // PCCL_ANALYZER_INTERNAL_H_
