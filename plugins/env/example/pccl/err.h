/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#if !defined(PCCL_H_) && !defined(PCCL_RESULT_T_DEFINED)
#define PCCL_RESULT_T_DEFINED

typedef enum { pcclSuccess                 =  0,
               pcclUnhandledHggcError      =  1,
               pcclSystemError             =  2,
               pcclInternalError           =  3,
               pcclUnhandledLtOkiError     =  3,
               pcclInvalidArgument         =  4,
               pcclInvalidUsage            =  5,
               pcclRemoteError             =  6,
               pcclInProgress              =  7,
               pcclTimeout                 =  8,
               pcclNumResults              =  9 } pcclResult_t;

#endif
