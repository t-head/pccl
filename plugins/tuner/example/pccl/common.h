/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2023-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#if !defined(PCCL_COMMON_H_) && !defined(PCCL_DEBUG_LOGGER_TYPES_DEFINED)
#define PCCL_DEBUG_LOGGER_TYPES_DEFINED

typedef enum {
  PCCL_LOG_ERROR = 0,
  PCCL_LOG_VERSION = 1,
  PCCL_LOG_WARN = 2,
  PCCL_LOG_INFO = 3,
  PCCL_LOG_VERBOSE = 4,
  PCCL_LOG_ABORT = 5,
  PCCL_LOG_TRACE = 6
} pcclDebugLogLevel;

typedef enum {
  PCCL_INIT = 0x1,
  PCCL_COLL = 0x2,
  PCCL_P2P = 0x4,
  PCCL_SHM = 0x8,
  PCCL_NET = 0x10,
  PCCL_GRAPH = 0x20,
  PCCL_TUNING = 0x40,
  PCCL_ENV = 0x80,
  PCCL_DUMP = 0x100,
  PCCL_PROFILE = 0x200,
  PCCL_ALLOC = 0x400,
  PCCL_CALL = 0x800,
  PCCL_EXT = 0x1000,
  PCCL_PROXY = 0x2000,
  PCCL_REG = 0x4000,
  PCCL_RAS = 0x8000,
  PCCL_DESTROY = 0x10000,
  PCCL_BOOTSTRAP = 0x20000,
  PCCL_INSPECTOR = 0x100000,
  PCCL_ALL = ~0
} pcclDebugLogSubSys;

typedef void (*pcclDebugLogger_t)(pcclDebugLogLevel level, unsigned long flags, const char* file, int line,
                                 const char* fmt, ...);

#endif
