// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../fic2_abi.h"
#include <arpa/inet.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fic2dv.h>
#include <infiniband/verbs.h>
#include <linux/types.h>
#include <type_traits>
namespace original {
#include "fic2_hw.h"
}
namespace shipped {
#include "pccl_device/gin/eic/gin_eic_hw.h"
}
template <typename CQ>
using CreateCq = ibv_cq *(*)(ibv_context *, int, CQ *, ibv_comp_channel *, int);
static_assert(std::is_same<decltype(&eic_create_cq_custom),
                           CreateCq<eic_cq_context>>::value,
              "driver prototype");
static_assert(std::is_same<decltype(pcclEicFunctionTable::createCq),
                           CreateCq<pcclEicCqContext>>::value,
              "PCCL prototype");
static_assert(int(EIC_ALLOC_DRIVER) == int(PCCL_EIC_ALLOC_DRIVER) &&
                  int(EIC_ALLOC_GPU) == int(PCCL_EIC_ALLOC_GPU),
              "allocation selectors");
using QP = pcclEicQpContext;
using OQP = eic_qp_context;
using CQ = pcclEicCqContext;
using OCQ = eic_cq_context;
using S = shipped::fic2_soe_hw_sqe;
using OS = original::fic2_soe_hw_sqe;
using C = shipped::fic2_soe_hw_cqe;
using OC = original::fic2_soe_hw_cqe;
using R = shipped::fic2_soe_hw_rqe;
using ORQ = original::fic2_soe_hw_rqe;
#define SHAPE(a, b)                                                            \
  static_assert(sizeof(a) == sizeof(b) && alignof(a) == alignof(b),            \
                "size/alignment " #a)
#define OFF(a, b, f)                                                           \
  static_assert(offsetof(a, f) == offsetof(b, f), "offset " #f)
#define MEMBER(a, b, f)                                                        \
  OFF(a, b, f);                                                                \
  static_assert(std::is_same<decltype(a::f), decltype(b::f)>::value,           \
                "field type " #f)
SHAPE(QP, OQP);
SHAPE(CQ, OCQ);
SHAPE(S, OS);
SHAPE(C, OC);
SHAPE(R, ORQ);
SHAPE(shipped::fic2_soe_hw_sq_sge, original::fic2_soe_hw_sq_sge);
SHAPE(shipped::fic2_soe_hw_rq_sge, original::fic2_soe_hw_rq_sge);
MEMBER(QP, OQP, alloc_type);
MEMBER(QP, OQP, sq_addr);
MEMBER(QP, OQP, sq_len);
MEMBER(QP, OQP, rq_addr);
MEMBER(QP, OQP, rq_len);
MEMBER(QP, OQP, sq_tail_reg);
MEMBER(QP, OQP, rq_tail_reg);
MEMBER(CQ, OCQ, alloc_type);
MEMBER(CQ, OCQ, addr);
MEMBER(CQ, OCQ, len);
MEMBER(CQ, OCQ, cq_tail_reg);
MEMBER(CQ, OCQ, cq_id);
OFF(S, OS, req_id);
OFF(S, OS, opcode);
OFF(S, OS, inline_len);
OFF(S, OS, debug_order_id);
OFF(S, OS, data);
OFF(S, OS, sge);
OFF(S, OS, atomic.inline_mode.data.atomic_8B.swap_and);
OFF(S, OS, atomic.inline_mode.resp);
OFF(C, OC, req_id);
OFF(C, OC, opcode);
OFF(C, OC, own);
OFF(R, ORQ, sge);
static_assert(offsetof(S, data) == 32 &&
                  offsetof(S, atomic.inline_mode.resp) == 116 &&
                  offsetof(C, own) == 63,
              "published slot boundaries");
static_assert(int(shipped::FIC2_SOE_WR_WRITE) ==
                      int(original::FIC2_SOE_WR_WRITE) &&
                  int(shipped::FIC2_SOE_WR_READ) ==
                      int(original::FIC2_SOE_WR_READ) &&
                  int(shipped::FIC2_SOE_WR_NOFETCH_ADD) ==
                      int(original::FIC2_SOE_WR_NOFETCH_ADD) &&
                  int(shipped::EIC_SOE_CQE_SUCCESS) == int(EIC_SOE_CQE_SUCCESS),
              "protocol operations");
int main() {
  int fields = 0, vectors = 0;
#define BITS(our, drv, field, width)                                           \
  do {                                                                         \
    ++fields;                                                                  \
    for (unsigned i = 0; i < width; ++i) {                                     \
      our a;                                                                   \
      drv b;                                                                   \
      std::memset(&a, 0, sizeof(a));                                           \
      std::memset(&b, 0, sizeof(b));                                           \
      a.field = uint64_t{1} << i;                                              \
      b.field = uint64_t{1} << i;                                              \
      if (std::memcmp(&a, &b, sizeof(a))) {                                    \
        std::fprintf(stderr, "field mismatch %s %u\n", #field, i);             \
        return 1;                                                              \
      }                                                                        \
      ++vectors;                                                               \
    }                                                                          \
  } while (false)
  BITS(S, OS, opcode, 8);
  BITS(S, OS, inline_len, 8);
  BITS(S, OS, req_id, 16);
  BITS(S, OS, ctrl, 1);
  BITS(S, OS, rr, 1);
  BITS(S, OS, dscp_sel, 1);
  BITS(S, OS, osn_flag, 1);
  BITS(S, OS, local_cid, 24);
  BITS(S, OS, remote_vir_addr, 48);
  BITS(S, OS, osn, 16);
  BITS(S, OS, remote_mr_key, 24);
  BITS(S, OS, se, 8);
  BITS(S, OS, debug_order_id, 16);
  BITS(S, OS, sge[0].addr, 48);
  BITS(S, OS, sge[0].key_lo, 16);
  BITS(S, OS, sge[0].key_hi, 1);
  BITS(S, OS, sge[0].len, 31);
  BITS(S, OS, data[95], 8);
  BITS(S, OS, atomic.inline_mode.data.atomic_8B.swap_and, 64);
  BITS(S, OS, atomic.inline_mode.resp.addr, 48);
  BITS(S, OS, atomic.inline_mode.resp.key_lo, 16);
  BITS(S, OS, atomic.inline_mode.resp.key_hi, 1);
  BITS(S, OS, atomic.inline_mode.resp.len, 31);
  BITS(C, OC, status, 8);
  BITS(C, OC, qpid, 24);
  BITS(C, OC, req_id, 16);
  BITS(C, OC, opcode, 8);
  BITS(C, OC, sq_done, 1);
  BITS(C, OC, pcrc, 1);
  BITS(C, OC, own, 8);
  std::printf("ABI_PASS host QP %zu/%zu (sq_tail %zu rq_tail %zu), CQ %zu/%zu "
              "(cq_tail %zu id %zu), driver=%d GPU=%d, full CQ prototype\n",
              sizeof(QP), alignof(QP), offsetof(QP, sq_tail_reg),
              offsetof(QP, rq_tail_reg), sizeof(CQ), alignof(CQ),
              offsetof(CQ, cq_tail_reg), offsetof(CQ, cq_id),
              int(EIC_ALLOC_DRIVER), int(EIC_ALLOC_GPU));
  std::printf("BITFIELDS_PASS %d fields, %d one-bit inputs; SQE %zu/%zu inline "
              "%zu resp %zu, CQE %zu/%zu req_id %zu own %zu, RQE %zu\n",
              fields, vectors, sizeof(S), alignof(S), offsetof(S, data),
              offsetof(S, atomic.inline_mode.resp), sizeof(C), alignof(C),
              offsetof(C, req_id), offsetof(C, own), sizeof(R));
}
