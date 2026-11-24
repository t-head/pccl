/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-HEAD (SHANGHAI) SEMICONDUCTOR CO., Ltd. All Rights Reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_KERNEL_ENABLE_H_
#define PCCL_KERNEL_ENABLE_H_

#include "pccl_common.h"

static_assert(NCCL_NUM_ALGORITHMS == 5,
  "kernelEnabled has exactly 5 algorithm rows (TREE/RING/COLLNET/FC/PAT); "
  "add the new rows and update this guard when the algorithm set changes");
static_assert(NCCL_NUM_PROTOCOLS == 7,
  "kernelEnabled has exactly 7 protocol columns; "
  "add the new columns and update this guard when the protocol set changes");

static constexpr int kernelEnabled[NCCL_NUM_FUNCTIONS][NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS] = {
#define PCCL_KERNEL_COLL(coll) {
#define PCCL_KERNEL_ALGO(algo, ll, ll128, simple, signal, simpleBulk, signalBulk, simpleBulkAR) \
  {ll, ll128, simple, signal, simpleBulk, signalBulk, simpleBulkAR},
#define PCCL_KERNEL_COLL_END() },
#define PCCL_KERNEL_P2P(ll, ll128, simple, signal, simpleBulk, signalBulk, simpleBulkAR)
#include "kernel_enable.def"
#undef PCCL_KERNEL_P2P
#undef PCCL_KERNEL_COLL_END
#undef PCCL_KERNEL_ALGO
#undef PCCL_KERNEL_COLL
};

static constexpr int p2pKernelEnabled[NCCL_NUM_PROTOCOLS] = {
#define PCCL_KERNEL_COLL(coll)
#define PCCL_KERNEL_ALGO(algo, ll, ll128, simple, signal, simpleBulk, signalBulk, simpleBulkAR)
#define PCCL_KERNEL_COLL_END()
#define PCCL_KERNEL_P2P(ll, ll128, simple, signal, simpleBulk, signalBulk, simpleBulkAR) \
  ll, ll128, simple, signal, simpleBulk, signalBulk, simpleBulkAR
#include "kernel_enable.def"
#undef PCCL_KERNEL_P2P
#undef PCCL_KERNEL_COLL_END
#undef PCCL_KERNEL_ALGO
#undef PCCL_KERNEL_COLL
};

#endif
