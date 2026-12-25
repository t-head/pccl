/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_RAS_DIAGNOSTICS_CHECKS_H_
#define NCCL_RAS_DIAGNOSTICS_CHECKS_H_

#include "diagnostics.h"

ncclResult_t rasDiagnosticsPpuModelCollectLocal(const struct rasDiagnosticsContext* ctx,
                                              struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsPpuModelSummarize(const struct rasDiagnosticsContext* ctx,
                                           const struct rasDiagnosticsReporter* reporter, const char* data, int nData);

ncclResult_t rasDiagnosticsHggcDriverVersionCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                       struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsHggcDriverVersionSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData);

ncclResult_t rasDiagnosticsIcnCollectLocal(const struct rasDiagnosticsContext* ctx,
                                          struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsIcnSummarize(const struct rasDiagnosticsContext* ctx,
                                       const struct rasDiagnosticsReporter* reporter, const char* data, int nData);

ncclResult_t rasDiagnosticsNcclEnvCollectLocal(const struct rasDiagnosticsContext* ctx,
                                            struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsNcclEnvSummarize(const struct rasDiagnosticsContext* ctx,
                                         const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
ncclResult_t rasDiagnosticsCommStateCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                 struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsCommStateSummarize(const struct rasDiagnosticsContext* ctx,
                                              const struct rasDiagnosticsReporter* reporter,
                                              const char* data, int nData);

ncclResult_t rasDiagnosticsSystemDriverVersionCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                         struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsSystemDriverVersionSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData);

ncclResult_t rasDiagnosticsHggcRuntimeVersionCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                       struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsHggcRuntimeVersionSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData);

ncclResult_t rasDiagnosticsPathsCollectLocal(const struct rasDiagnosticsContext* ctx,
                                             struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsPathsSummarize(const struct rasDiagnosticsContext* ctx,
                                          const struct rasDiagnosticsReporter* reporter, const char* data, int nData);

ncclResult_t rasDiagnosticsPpuSnapCollectLocal(const struct rasDiagnosticsContext* ctx,
                                               struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsPpuSnapSummarize(const struct rasDiagnosticsContext* ctx,
                                            const struct rasDiagnosticsReporter* reporter,
                                            const char* data, int nData);

#endif // NCCL_RAS_DIAGNOSTICS_CHECKS_H_
