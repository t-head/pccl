/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "argcheck.h" // Need some checks here since we access comm
#include "collectives.h"
#include "enqueue.h"
#include "pccl.h"
#include "hgtx_payload_schemas.h"
#include "hgtx.h"

const char* ncclFuncToString(ncclFunc_t fn) {
  switch (fn) {
  case ncclFuncAllGather: return "AllGather";
  case ncclFuncAllReduce: return "AllReduce";
  case ncclFuncAlltoAll: return "AlltoAll";
  case ncclFuncBroadcast: return "Broadcast";
  case ncclFuncGather: return "Gather";
  case ncclFuncRecv: return "Recv";
  case ncclFuncReduce: return "Reduce";
  case ncclFuncReduceScatter: return "ReduceScatter";
  case ncclFuncScatter: return "Scatter";
  case ncclFuncSendRecv: return "SendRecv";
  case ncclFuncSend: return "Send";
  case ncclFuncPutSignal: return "PutSignal";
  case ncclFuncSignal: return "Signal";
  case ncclFuncWaitSignal: return "WaitSignal";
  default: return "Invalid";
  }
}

const char* ncclDatatypeToString(ncclDataType_t type) {
  switch (type) {
  case ncclInt8: return "pcclInt8";
  case ncclUint8: return "pcclUint8";
  case ncclInt32: return "pcclInt32";
  case ncclUint32: return "pcclUint32";
  case ncclInt64: return "pcclInt64";
  case ncclUint64: return "pcclUint64";
  case ncclFloat16: return "pcclFloat16";
  case ncclFloat32: return "pcclFloat32";
  case ncclFloat64: return "pcclFloat64";
  case ncclBfloat16: return "pcclBfloat16";
  case ncclFloat8e4m3: return "pcclFloat8e4m3";
  case ncclFloat8e5m2: return "pcclFloat8e5m2";
  default: return "Unknown";
  }
}

const char* ncclAlgoToString(int algo) {
  switch (algo) {
  case NCCL_ALGO_TREE: return "TREE";
  case NCCL_ALGO_RING: return "RING";
  case NCCL_ALGO_COLLNET: return "COLLNET"; // Reserved ID; execution is unsupported.
  case NCCL_ALGO_FC: return "FC";
  case NCCL_ALGO_PAT: return "PAT";
  case NCCL_ALGO_HIER2D: return "HIER2D";
  default: return "Unknown";
  }
}

const char* ncclProtoToString(int proto) {
  switch (proto) {
  case NCCL_PROTO_LL: return "LL";
  case NCCL_PROTO_LL128: return "LL128";
  case NCCL_PROTO_SIMPLE: return "SIMPLE";
  case NCCL_PROTO_SIGNAL: return "SIGNAL";
  case NCCL_PROTO_SIMPLE_BULK: return "SIMPLE_BULK";
  case NCCL_PROTO_SIGNAL_BULK: return "SIGNAL_BULK";
  case NCCL_PROTO_SIMPLE_BULK_AR: return "SIMPLE_BULK_AR";
  default: return "Unknown";
  }
}

NCCL_API(pcclResult_t, pcclAllGather, const void* sendbuff, void* recvbuff, size_t sendcount,
    pcclDataType_t datatype, pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount,
    pcclDataType_t datatype, pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(AllGather, PcclHgtxParamsAllGather,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, sendcount * ncclTypeSize(datatype)));
  struct ncclInfo info = { ncclFuncAllGather, "AllGather",
    sendbuff, recvbuff, sendcount, datatype, ncclSum, 0, comm, stream, /* Args */
    ALLGATHER_CHUNKSTEPS, ALLGATHER_SLICESTEPS };
  return ncclEnqueueCheck(&info);
}

NCCL_API(pcclResult_t, pcclAlltoAll, const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclAlltoAll(const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(AlltoAll, PcclHgtxParamsAlltoAll,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype)));
  struct ncclInfo info = { ncclFuncAlltoAll, "AlltoAll",
    sendbuff, recvbuff, count, datatype, ncclSum, 0, comm, stream, /* Args */
    ALLTOALL_CHUNKSTEPS, ALLTOALL_SLICESTEPS };
  return ncclEnqueueCheck(&info);
}

NCCL_API(pcclResult_t, pcclAllReduce, const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, pcclRedOp_t op, pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclAllReduce(const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, pcclRedOp_t op, pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(AllReduce, PcclHgtxParamsAllReduce,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), op));
  struct ncclInfo info = { ncclFuncAllReduce, "AllReduce",
    sendbuff, recvbuff, count, datatype, op, 0, comm, stream, /* Args */
    ALLREDUCE_CHUNKSTEPS, ALLREDUCE_SLICESTEPS };
  return ncclEnqueueCheck(&info);
}

NCCL_API(pcclResult_t, pcclBroadcast, const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, int root, pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclBroadcast(const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, int root, pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(Broadcast, PcclHgtxParamsBroadcast,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  struct ncclInfo info = { ncclFuncBroadcast, "Broadcast",
    sendbuff, recvbuff, count, datatype, ncclSum, root, comm, stream, /* Args */
    BROADCAST_CHUNKSTEPS, BROADCAST_SLICESTEPS };
  return ncclEnqueueCheck(&info);
}
/* Deprecated original "in place" function, similar to MPI */
NCCL_API(pcclResult_t, pcclBcast, void* buff, size_t count, pcclDataType_t datatype, int root,
    pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclBcast(void* buff, size_t count, pcclDataType_t datatype, int root,
    pcclComm_t comm, hggcStream_t stream) {
  return pcclBroadcast(buff, buff, count, datatype, root, comm, stream);
}

NCCL_API(pcclResult_t, pcclGather, const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, int root, pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclGather(const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, int root, pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(Gather, PcclHgtxParamsGather,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  struct ncclInfo info = { ncclFuncGather, "Gather",
    sendbuff, recvbuff, count, datatype, ncclSum, root, comm, stream, /* Args */
    GATHER_CHUNKSTEPS, GATHER_SLICESTEPS };
  return ncclEnqueueCheck(&info);
}

NCCL_API(pcclResult_t, pcclReduce, const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, pcclRedOp_t op, int root, pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclReduce(const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, pcclRedOp_t op, int root, pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(Reduce, PcclHgtxParamsReduce,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root, op));
  struct ncclInfo info = { ncclFuncReduce, "Reduce",
    sendbuff, recvbuff, count, datatype, op, root, comm, stream, /* Args */
    REDUCE_CHUNKSTEPS, REDUCE_SLICESTEPS };
  return ncclEnqueueCheck(&info);
}

NCCL_API(pcclResult_t, pcclReduceScatter, const void* sendbuff, void* recvbuff, size_t recvcount,
    pcclDataType_t datatype, pcclRedOp_t op, pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount,
    pcclDataType_t datatype, pcclRedOp_t op, pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(ReduceScatter, PcclHgtxParamsReduceScatter,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, recvcount * ncclTypeSize(datatype), op));
  struct ncclInfo info = { ncclFuncReduceScatter, "ReduceScatter",
    sendbuff, recvbuff, recvcount, datatype, op, 0, comm, stream, /* Args */
    REDUCESCATTER_CHUNKSTEPS, REDUCESCATTER_SLICESTEPS };
  return ncclEnqueueCheck(&info);
}

NCCL_API(pcclResult_t, pcclScatter, const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, int root, pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclScatter(const void* sendbuff, void* recvbuff, size_t count,
    pcclDataType_t datatype, int root, pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(Scatter, PcclHgtxParamsScatter,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  struct ncclInfo info = { ncclFuncScatter, "Scatter",
    sendbuff, recvbuff, count, datatype, ncclSum, root, comm, stream, /* Args */
    SCATTER_CHUNKSTEPS, SCATTER_SLICESTEPS };
  return ncclEnqueueCheck(&info);
}

NCCL_API(pcclResult_t, pcclSend, const void* sendbuff, size_t count, pcclDataType_t datatype, int peer,
    pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclSend(const void* sendbuff, size_t count, pcclDataType_t datatype, int peer,
    pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(Send, PcclHgtxParamsSendRecv,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), peer));
  struct ncclInfo info = { ncclFuncSend, "Send",
    NULL, (void*)sendbuff, count, datatype, ncclSum, peer, comm, stream, /* Args */
    1, 1 };
  ncclResult_t ret;
  NCCLCHECK(pcclGroupStart());
  ret = ncclEnqueueCheck(&info);
  NCCLCHECK(pcclGroupEnd());
  return ret;
}

NCCL_API(pcclResult_t, pcclRecv, void* recvbuff, size_t count, pcclDataType_t datatype, int peer,
    pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclRecv(void* recvbuff, size_t count, pcclDataType_t datatype, int peer,
    pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(Recv, PcclHgtxParamsSendRecv,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), peer));
  struct ncclInfo info = { ncclFuncRecv, "Recv",
    NULL, recvbuff, count, datatype, ncclSum, peer, comm, stream, /* Args */
    1, 1 };
  ncclResult_t ret;
  NCCLCHECK(pcclGroupStart());
  ret = ncclEnqueueCheck(&info);
  NCCLCHECK(pcclGroupEnd());
  return ret;
}

NCCL_API(pcclResult_t, pcclPutSignal, const void* localbuff, size_t count, pcclDataType_t datatype,
    int peer, pcclWindow_t peerWin, size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags,
    pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclPutSignal(const void* localbuff, size_t count, pcclDataType_t datatype,
    int peer, pcclWindow_t peerWin, size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags,
    pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(PutSignal, PcclHgtxParamsPutSignal,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), peer, ctx));
  struct ncclInfo info = { ncclFuncPutSignal, "PutSignal",
    localbuff, NULL, count, datatype, ncclSum, peer, comm, stream, /* Args */
    1, 1, /* chunkSteps, sliceSteps */
    peerWinOffset, peerWin, sigIdx, ctx, flags,
    0, NULL /* nDesc, signalDescs */ };
  return ncclEnqueueCheck(&info);
}

NCCL_API(pcclResult_t, pcclSignal, int peer, int sigIdx, int ctx, unsigned int flags,
    pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclSignal(int peer, int sigIdx, int ctx, unsigned int flags,
    pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(Signal, PcclHgtxParamsSignal,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, peer, ctx));
  struct ncclInfo info = { ncclFuncSignal, "Signal",
    NULL, NULL, 0, ncclInt8, ncclSum, peer, comm, stream, /* Args */
    1, 1, /* chunkSteps, sliceSteps */
    0, NULL, sigIdx, ctx, flags,
    0, NULL /* nDesc, signalDescs */ };
  return ncclEnqueueCheck(&info);
}

NCCL_API(pcclResult_t, pcclWaitSignal, int nDesc, pcclWaitSignalDesc_t* signalDescs,
    pcclComm_t comm, hggcStream_t stream);
pcclResult_t pcclWaitSignal(int nDesc, pcclWaitSignalDesc_t* signalDescs,
    pcclComm_t comm, hggcStream_t stream) {
  HGTX3_FUNC_WITH_PARAMS(WaitSignal, PcclHgtxParamsWaitSignal,
    HGTX3_PAYLOAD(comm ? comm->commHash : 0, nDesc, 0));
  struct ncclInfo info = { ncclFuncWaitSignal, "WaitSignal",
    NULL, NULL, 0, ncclInt32, ncclSum, 0, comm, stream, /* Args */
    1, 1, /* chunkSteps, sliceSteps */
    0, NULL, 0, 0, 0,
    nDesc, signalDescs /* nDesc, signalDescs */ };
  return ncclEnqueueCheck(&info);
}
