/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NET_IB_CONNECT_H_
#define NET_IB_CONNECT_H_

#include "common.h"
#include "ibvwrap.h"

// Keep consecutive RTR transitions on a RoCE bond together across local proxy processes.
class pcclIbQpPathLock {
 public:
  pcclIbQpPathLock(int dev, int oooRq, bool shared);
  ~pcclIbQpPathLock();

 private:
  int fd = -1;
};

// Per-QP connection metadata
struct ncclIbQpInfo {
  uint32_t qpn;
  struct ibv_ece ece;
  int ece_supported;
};

// Connection metadata for the current single-device IB backend.
struct ncclIbConnectionMetadata {
  struct ncclIbQpInfo qpInfo[NCCL_IB_MAX_QPS];
  uint32_t lid;
  uint8_t ib_port;
  int tc;
  int sl;

  // For RoCE
  uint64_t spn;
  uint64_t iid;
  enum ibv_mtu mtu;

  // FIFO RDMA info
  uint32_t fifoRkey;
  uint64_t fifoAddr;

  // OOO RQ capability used by the peer during data QP setup.
  // TODO: Remove this compatibility field after porting NCCL's per-device metadata
  // exchange to PCCL; OOO RQ capability should then come from that metadata.
  uint32_t oooRqSize;
};

ncclResult_t ncclIbCreateQp(uint8_t ib_port, struct ncclIbNetCommDevBase* commDevBase, int access_flags,
                            int oooRq, struct ibv_qp** qp, void* qp_context);
ncclResult_t ncclIbRtrQp(ibv_qp* qp, uint32_t qpn, struct ncclIbConnectionMetadata* info, int localDev,
                         int tc, int sl, int maxDestRdAtomic = 1);
ncclResult_t ncclIbRtsQp(ibv_qp* qp, int maxRdAtomic = 1);

ncclResult_t ncclSendCheck(struct ncclIbSendComm* comm);
ncclResult_t ncclRecvCheck(struct ncclIbRecvComm* comm);

ncclResult_t pcclIbConnectForGin(int dev, void* opaqueHandle, void** sendComm);
// GIN data QPs also send bulk READ responses, so they must retain the data TC.
ncclResult_t pcclIbAcceptForGin(void* listenComm, void** recvComm, bool useFifoTc = false);
ncclResult_t pcclIbCancelConnect(void* handle);
ncclResult_t pcclIbCancelAccept(void* listenComm);

#endif //NET_IB_CONNECT_H_
