/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_RMA_PROXY_H_
#define PCCL_RMA_PROXY_H_

#include "gin/gin_host.h"

struct ncclRmaProxyState {
  // GIN plugin instance dedicated to the RMA proxy. The proxy connects its own
  // physical GIN communicators so it does not depend on the device GIN path.
  ncclGin_t* ncclGin;
};

#endif
