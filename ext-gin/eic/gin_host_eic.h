/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _PCCLX_GIN_HOST_EIC_H_
#define _PCCLX_GIN_HOST_EIC_H_

#include "transport/net_ib/gin.h"

struct EicMrHandle;

// The GIN transport owns the control connection. Each EIC connection
// retains scratch space for converging local GPU and verbs errors.
struct EicCollComm {
  struct ncclGinIbCollComm* net;
  struct PeerStatus {
    uint64_t size;
    uint32_t status;
    uint32_t reserved;
  };
  PeerStatus* peers;
  EicMrHandle* failedMrs;
};

ncclResult_t ncclGinEicLoad();
void ncclGinEicUnload();
ncclResult_t ncclGinEicCreateContext(void*, ncclGinConfig_t*, void**, ncclNetDeviceHandle_t**);
ncclResult_t ncclGinEicDestroyContext(void*);
ncclResult_t ncclGinEicRegMrSym(void*, void*, size_t, int, uint64_t, void**, void**);
ncclResult_t ncclGinEicDeregMrSym(void*, void*);
ncclResult_t ncclGinEicCloseColl(void*);
ncclResult_t ncclGinEicProgress(void*);
ncclResult_t ncclGinEicQueryLastError(void*, bool*);

#endif
