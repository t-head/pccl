/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_RAS_DIAGNOSTICS_COMM_STATE_H_
#define PCCL_RAS_DIAGNOSTICS_COMM_STATE_H_

#include "ras_wire.h"

// Record layout version, independent of the rough text dump version.
#define RAS_DIAG_COMM_STATE_WIRE_VERSION 0x00020002u
#define RAS_DIAG_COMM_STATE_MAX_CONNS 2

enum rasDiagnosticsCommStateRecordType {
  RAS_DIAG_COMM_STATE_RANK,
  RAS_DIAG_COMM_STATE_CHANNEL,
  RAS_DIAG_COMM_STATE_CONNECTION,
};

enum rasDiagnosticsCommStateAvailability {
  RAS_DIAG_COMM_STATE_AVAILABLE = 0,
  RAS_DIAG_COMM_STATE_ABORTED = 2,
  RAS_DIAG_COMM_STATE_UNAVAILABLE = 3,
};

// Shared by the live collector, diagnostics transport and offline analyzer.
// A rank contributes one RANK plus its CHANNEL and CONNECTION records.
struct rasDiagnosticsCommStateRecord {
  struct rasDiagnosticsRankHeader rank;
  uint32_t type;
  int channelId; // -1 for RANK; channel identity for CHANNEL and CONNECTION.
  union {
    struct {
      uint32_t version;
      uint32_t availability;
      int nChannels;
      int hggcDev;
      int hgmlDev;
    } rankData;
    struct rasDiagChannel channel;
    struct rasDiagPeer connection;
  } value;
};

static_assert(offsetof(rasDiagnosticsCommStateRecord, rank) == 0, "diagnostics rank header must be first");
static_assert(sizeof(rasDiagnosticsCommStateRecord) % alignof(int64_t) == 0, "aligned CommState record stride");

#endif // PCCL_RAS_DIAGNOSTICS_COMM_STATE_H_
