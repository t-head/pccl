/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _PCCLX_DEVICE_KERNEL_DISPATCH_H_
#define _PCCLX_DEVICE_KERNEL_DISPATCH_H_

#include "pccl.h"
#include "utility.h"
#include <assert.h>
#include <stddef.h>

/* Per-kernel dispatch config for user-launched kernels (Device API).
 * Precedence: PCCL_* env > config > default.
 *
 * policy selects only the CU/CE mask source; strategy fields still apply
 * under every policy, including DRV_DEFAULT:
 *   - AUTO:        PCCL selects the CU/CE mask from available resources
 *   - DRV_DEFAULT: use the driver's default CU/CE mask
 *   - CUSTOM:      use the caller-provided masks
 */
typedef enum {
  PCCLX_KERNEL_DISPATCH_AUTO = 0,
  PCCLX_KERNEL_DISPATCH_DRV_DEFAULT = 1,
  PCCLX_KERNEL_DISPATCH_CUSTOM = 2,
  PCCLX_KERNEL_DISPATCH_POLICY_COUNT
} pcclxKernelCuMaskPolicy_t;

/* Initialize at declaration:
 *   - Use PCCLX_KERNEL_DISPATCH_CONFIG_INITIALIZER_SM80 or PCCLX_KERNEL_DISPATCH_CONFIG_INITIALIZER_SM89.
 *   - PCCLX_KERNEL_DISPATCH_CONFIG_INITIALIZER keeps the legacy Sm80/Sm89 fields.
 *   - Fields with a documented valid-value range: -1 selects the default;
 *     out-of-range values warn and fall back to the default.
 *   - Masks are read only under PCCLX_KERNEL_DISPATCH_CUSTOM.
 */
typedef struct pcclxKernelDispatchConfig {
  size_t size;
  pcclxKernelCuMaskPolicy_t policy;
  int oneBatchPerCe;     // Deprecated; use sm80.oneBatchPerCe or sm89.oneBatchPerCe.
  int tbPerCu;           // Deprecated; use sm80.tbPerCu or sm89.tbPerCu.
  uint64_t cuMask;       // Deprecated; use sm80.cuMask or sm89.cuMask.
  uint32_t ceMask;       // Deprecated; use sm80.ceMask.
  int d2dDispPingPongEn; // Deprecated; use sm89.d2dDispPingPongEn.

  union {
    int reserved[22];  // Legacy initializer zeros the entire payload, including padding in the typed views.
    struct {
      int sm;                 // Architecture tag for compCap validation
      int oneBatchPerCe;      // 0, 1; -1 uses default
      int tbPerCu;            // 1 ~ 8; -1 uses default
      uint64_t cuMask;
      uint32_t ceMask;
      int numBlocks;          // AUTO grid size in blocks; <= 0 uses the driver mask, < 0 warns
      int reserved[13];
    } sm80;
    struct {
      int sm;                 // Architecture tag for compCap validation
      int oneBatchPerCe;      // 0, 1; -1 uses default
      int tbPerCu;            // 1 ~ 8; -1 uses default
      uint64_t cuMask;
      int d2dDispPingPongEn;  // 0, 1; -1 uses default
      int reserved[14];
    } sm89;
  };
} pcclxKernelDispatchConfig_t;

#define PCCLX_KERNEL_DISPATCH_CONFIG_INITIALIZER \
  {sizeof(pcclxKernelDispatchConfig_t), PCCLX_KERNEL_DISPATCH_DRV_DEFAULT, 1, 1, 0, 0, 0, {{0}}}

// C++14/17 cannot select a non-first union member with a designated initializer.
#ifdef __cplusplus
#define PCCLX_KERNEL_DISPATCH_CONFIG_INIT(member, ...)                                    \
  [] {                                                                                    \
    pcclxKernelDispatchConfig_t cfg = PCCLX_KERNEL_DISPATCH_CONFIG_INITIALIZER;           \
    cfg.member = {__VA_ARGS__};                                                           \
    return cfg;                                                                           \
  }()
#else
#define PCCLX_KERNEL_DISPATCH_CONFIG_INIT(member, ...)                                    \
  {sizeof(pcclxKernelDispatchConfig_t), PCCLX_KERNEL_DISPATCH_DRV_DEFAULT, 1, 1, 0, 0, 0, \
   {.member = {__VA_ARGS__}}}
#endif

#define PCCLX_KERNEL_DISPATCH_CONFIG_INITIALIZER_SM80 \
  PCCLX_KERNEL_DISPATCH_CONFIG_INIT(sm80, 80, -1, -1, 0, 0, 0, {0})
#define PCCLX_KERNEL_DISPATCH_CONFIG_INITIALIZER_SM89 \
  PCCLX_KERNEL_DISPATCH_CONFIG_INIT(sm89, 89, -1, -1, 0, -1, {0})

static_assert(sizeof(pcclxKernelDispatchConfig_t) == 128, "config must stay 128 bytes.");

#ifndef __clang_llvm_bitcode_lib__

#include <hggc.h>

/* Configure by host symbol or driver handle. NULL config uses legacy defaults.
 * Both setters may return:
 *   - pcclInvalidArgument: invalid size or policy, mismatched SM tag, or nonzero payload with sm == 0.
 *   - pcclInvalidUsage: SM89 EIT attribute setter unavailable or kernel handle unresolved.
 */
PCCL_EXTERN_C __host__ pcclResult_t pcclxKernelSetDispatchConfig(
    const void* func, const pcclxKernelDispatchConfig_t* config);

/* Same, for a kernel known only by driver handle. */
PCCL_EXTERN_C __host__ pcclResult_t pcclxKernelSetDispatchConfigByHandle(
    HGfunction func, const pcclxKernelDispatchConfig_t* config);

#endif // __clang_llvm_bitcode_lib__

#endif // _PCCLX_DEVICE_KERNEL_DISPATCH_H_
