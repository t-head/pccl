/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: BSD-3
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_INT_TUNER_H_
#define NCCL_INT_TUNER_H_

#include "pccl_tuner.h"

// Optional per-communicator tuner. A load or initialization failure leaves
// the internal tuner active.
void ncclTunerPluginLoad(ncclComm_t comm);
void ncclTunerPluginUnload(ncclComm_t comm);

#endif
