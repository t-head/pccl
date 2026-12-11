/*************************************************************************
 * SPDX-FileCopyrightText: Copyright 2019-2020 Alibaba Group Holding Limited and/or its affiliates.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-2-Clause AND Apache-2.0
 *
 * The libfic2 declarations are from ali-rdma-core v1.3.9, providers/fic2/fic2dv.h
 * (a5957b7d050ea6c9a79897a11210a0db0c7e7272). Upstream offers GPL-2.0 OR
 * BSD-2-Clause. See LICENSE.txt for the BSD terms used here.
 *************************************************************************/

#ifndef PCCLX_GIN_EIC_FIC2_ABI_H_
#define PCCLX_GIN_EIC_FIC2_ABI_H_

#include <stddef.h>

struct ibv_context;
struct ibv_cq;
struct ibv_comp_channel;

// libfic2 takes user-allocated GPU ring addresses and returns their doorbell
// registers. Keep these private declarations separate from PCCL's verbs shim.
enum pcclEicQueueAllocType {
  PCCL_EIC_ALLOC_DRIVER = 0,
  PCCL_EIC_ALLOC_GPU = 4,
};

struct pcclEicQpContext {
  int alloc_type;
  void* sq_addr;
  size_t sq_len;
  void* rq_addr;
  size_t rq_len;
  void* sq_tail_reg;
  void* rq_tail_reg;
};

struct pcclEicCqContext {
  int alloc_type;
  void* addr;
  size_t len;
  void* cq_tail_reg;
  int cq_id;
};

static_assert(sizeof(pcclEicQpContext) == 56, "libfic2 QP context ABI");
static_assert(sizeof(pcclEicCqContext) == 40, "libfic2 CQ context ABI");

struct pcclEicFunctionTable {
  struct ibv_cq* (*createCq)(struct ibv_context*, int,
                             struct pcclEicCqContext*,
                             struct ibv_comp_channel*, int);
};

#endif
