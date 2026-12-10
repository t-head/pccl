/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_NET_INTTERNAL_H_
#define PCCL_NET_INTTERNAL_H_

#include "pccl_net.h"
#include "pccl_internal.h"
#include <stdint.h>

#define NCCL_NET_HANDLE_MAXSIZE 128
#define NCCL_MAX_NET_SIZE_BYTES (1ULL << 40)
#define NCCL_NET_OPTIONAL_RECV_COMPLETION 0x1
#define NCCL_NET_MULTI_REQUEST 0x2
#define MAX_NET_SIZE (1UL << 30)
#define MAX_COLLNET_SIZE (1UL << 29)

#define NCCL_PTR_HOST 0x1
#define NCCL_PTR_HGGC 0x2
#define NCCL_PTR_DMABUF 0x4

#define NCCL_NET_MR_FLAG_FORCE_SO 0x1

#define NCCL_NET_SIGNAL_OP_INC 0x1
#define NCCL_NET_SIGNAL_OP_ADD 0x2
#define PCCLX_NET_SIGNAL_OP_SET 0x4

// Maximum number of requests per comm object
#define NCCL_NET_MAX_REQUESTS 32

typedef pcclNetProperties_v6_t ncclNetProperties_v6_t;
typedef pcclNet_v6_t ncclNet_v6_t;
typedef pcclNet_v7_t ncclNet_v7_t;
typedef pcclNetProperties_v7_t ncclNetProperties_v7_t;
typedef pcclNetDeviceHandle_v7_t ncclNetDeviceHandle_v7_t;
typedef pcclNet_v8_t ncclNet_v8_t;
typedef pcclNetProperties_v8_t ncclNetProperties_v8_t;
typedef pcclNetDeviceHandle_v8_t ncclNetDeviceHandle_v8_t;
typedef pcclNet_v9_t ncclNet_v9_t;
typedef pcclNetProperties_v9_t ncclNetProperties_v9_t;
typedef pcclNetDeviceHandle_v9_t ncclNetDeviceHandle_v9_t;
typedef pcclNet_v10_t ncclNet_v10_t;
typedef pcclNetProperties_v10_t ncclNetProperties_v10_t;
typedef pcclNetDeviceHandle_v10_t ncclNetDeviceHandle_v10_t;
typedef pcclNetVDeviceProps_v9_t ncclNetVDeviceProps_v9_t;
typedef pcclNetVDeviceProps_v10_t ncclNetVDeviceProps_v10_t;
typedef pcclNetCommConfig_v10_t ncclNetCommConfig_v10_t;
typedef pcclNet_v11_t ncclNet_v11_t;
typedef pcclNetProperties_v11_t ncclNetProperties_v11_t;
typedef pcclNetDeviceHandle_v11_t ncclNetDeviceHandle_v11_t;
typedef pcclNetVDeviceProps_v11_t ncclNetVDeviceProps_v11_t;
typedef pcclNetCommConfig_v11_t ncclNetCommConfig_v11_t;
typedef pcclNetCommAttr_v11_t ncclNetCommAttr_v11_t;
typedef pcclNetAttr_v11_t ncclNetAttr_v11_t;
typedef pcclNet_v12_t ncclNet_v12_t;
typedef pcclNetProperties_v12_t ncclNetProperties_v12_t;
typedef pcclNetDeviceHandle_v12_t ncclNetDeviceHandle_v12_t;
typedef pcclNetVDeviceProps_v12_t ncclNetVDeviceProps_v12_t;
typedef pcclNetCommConfig_v12_t ncclNetCommConfig_v12_t;
typedef pcclNetCommAttr_v12_t ncclNetCommAttr_v12_t;
typedef pcclNetAttr_v12_t ncclNetAttr_v12_t;
typedef ncclNet_v12_t ncclNet_t;
typedef ncclNetProperties_v12_t ncclNetProperties_t;
typedef ncclNetVDeviceProps_v12_t ncclNetVDeviceProps_t;
typedef ncclNetCommConfig_v12_t ncclNetCommConfig_t;
typedef ncclNetAttr_v12_t ncclNetAttr_t;
typedef pcclProfilerCallback_t ncclProfilerCallback_t;
#define NCCL_NET_DEVICE_INVALID_VERSION PCCL_NET_DEVICE_INVALID_VERSION
#define NCCL_NET_TRAFFIC_CLASS_UNDEF PCCL_NET_TRAFFIC_CLASS_UNDEF
#define NCCL_NET_MAX_DEVS_PER_NIC_V9 PCCL_NET_MAX_DEVS_PER_NIC_V9
#define NCCL_NET_MAX_DEVS_PER_NIC_V10 PCCL_NET_MAX_DEVS_PER_NIC_V10
#define NCCL_NET_MAX_DEVS_PER_NIC_V11 PCCL_NET_MAX_DEVS_PER_NIC_V11
#define NCCL_NET_MAX_DEVS_PER_NIC_V12 PCCL_NET_MAX_DEVS_PER_NIC_V12
#define NCCL_NET_MAX_DEVS_PER_NIC NCCL_NET_MAX_DEVS_PER_NIC_V12
#define NCCL_NET_ATTR_UNDEF PCCL_NET_ATTR_UNDEF
#define NCCL_NET_ATTR_INIT PCCL_NET_ATTR_INIT
#define NCCL_NET_ID_UNDEF PCCL_NET_ID_UNDEF
#define NCCL_NET_PLUGIN_SYMBOL pcclNetPlugin_v12
#define NCCL_PLUGIN_SYMBOL NCCL_NET_PLUGIN_SYMBOL

#endif // end include guard
