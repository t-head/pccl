/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NET_IB_COMMON_H_
#define NET_IB_COMMON_H_

#include "pccl_internal.h"
#include "core.h"
#include "socket.h"
#include "net.h"
#include "utils.h"
#include "param.h"

#include <assert.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>
#include <mutex>

#include "ibvwrap.h"
#include "mlx5/mlx5dvwrap.h"

#define MAXNAMESIZE 64
extern char ncclIbIfName[MAX_IF_NAME_SIZE+1];
extern union ncclSocketAddress ncclIbIfAddr;

struct ncclIbStats {
    int fatalErrorCount;
};

extern int ncclNIbDevs;
extern int ncclIbRelaxedOrderingEnabled;
enum ncclIbProvider {
  IB_PROVIDER_NONE = 0,
  IB_PROVIDER_MLX5 = 1,
  IB_PROVIDER_TROCE = 2,
  IB_PROVIDER_EIC = 3,
};
struct ncclIbMr {
    uintptr_t addr;
    size_t size;
    unsigned int flags;
    int type;
    int refs;
    struct ibv_mr* mr;
};

struct ncclIbMrCache {
    struct ncclIbMr* slots;
    size_t capacity;
    size_t population;
};

struct ncclIbDev {
    int device;
    uint64_t guid;
    uint8_t port;
    uint8_t link;
    int speed;
    ibv_context* context;
    char devName[MAXNAMESIZE];
    char ifName[MAX_IF_NAME_SIZE+1];
    char* pciPath;
    int realPort;
    int maxQp;
    int maxQpInitRdAtom;
    int maxQpRdAtom;
    int gidIndex;
    int ar;
    uint32_t oooRqSize;
    struct ncclIbStats stats;
    enum ncclIbProvider ibProvider;
    struct ibv_pd* pd;
    int pdRefs;
    std::mutex mutex;
    struct ncclIbMrCache mrCache;
    // -1 = not probed, 0 = probed and unsupported, 1 = probed and supported.
    int dmaBufSupported;
};

#define MAX_IB_DEVS 32
extern struct ncclIbDev ncclIbDevs[MAX_IB_DEVS];
extern int ncclGinIbGdakiDevIndexes[MAX_IB_DEVS];

#define NCCL_NET_IB_MAX_RECVS 8

#define NCCL_NET_IB_REQ_UNUSED 0
#define NCCL_NET_IB_REQ_SEND 1
#define NCCL_NET_IB_REQ_RECV 2
#define NCCL_NET_IB_REQ_FLUSH 3
#define NCCL_NET_IB_REQ_GIN_IPUT 4
#define NCCL_NET_IB_REQ_GIN_IGET 5

extern const char* ncclIbReqTypeStr[];

// Maximal number of QPs a communicator can have for data transfers
#define NCCL_IB_MAX_QPS 128

#define PCCL_IB_SL_DEFAULT 0
#define PCCL_IB_SL_MAX 15
#define PCCL_IB_TC_DEFAULT 0
#define PCCL_IB_TC_MAX 255

static inline int pcclIbResolveTrafficClass(int64_t envTc, int fallbackTrafficClass,
                                            int defaultTc = PCCL_IB_TC_DEFAULT) {
  if (envTc != -1) {
    if (envTc >= 0 && envTc <= PCCL_IB_TC_MAX) return static_cast<int>(envTc);
    WARN("NET/IB: Invalid IB_TC value %lld (valid range: -1 or 0..%d); using default %d",
         (long long)envTc, PCCL_IB_TC_MAX, defaultTc);
    return defaultTc;
  }
  if (fallbackTrafficClass == NCCL_NET_TRAFFIC_CLASS_UNDEF) return defaultTc;
  if (fallbackTrafficClass >= 0 && fallbackTrafficClass <= PCCL_IB_TC_MAX) {
    return fallbackTrafficClass;
  }
  WARN("NET/IB: Invalid trafficClass value %d (valid range: 0..%d); using default %d",
       fallbackTrafficClass, PCCL_IB_TC_MAX, defaultTc);
  return defaultTc;
}

static inline int pcclIbResolveServiceLevel(int64_t envSl, uint8_t linkLayer,
                                            int fallbackTrafficClass,
                                            int defaultSl = PCCL_IB_SL_DEFAULT) {
  if (envSl != -1) {
    if (envSl >= 0 && envSl <= PCCL_IB_SL_MAX) return static_cast<int>(envSl);
    WARN("NET/IB: Invalid IB_SL value %lld (valid range: -1 or 0..%d); using default %d",
         (long long)envSl, PCCL_IB_SL_MAX, defaultSl);
    return defaultSl;
  }
  if (linkLayer != IBV_LINK_LAYER_INFINIBAND ||
      fallbackTrafficClass == NCCL_NET_TRAFFIC_CLASS_UNDEF) {
    return defaultSl;
  }
  if (fallbackTrafficClass >= 0 && fallbackTrafficClass <= PCCL_IB_SL_MAX) {
    return fallbackTrafficClass;
  }
  WARN("NET/IB: trafficClass %d exceeds InfiniBand SL range 0..%d; using default SL %d",
       fallbackTrafficClass, PCCL_IB_SL_MAX, defaultSl);
  return defaultSl;
}

static inline int pcclIbResolveFifoTrafficClass(int64_t envFifoTc, int fallbackTc) {
  if (envFifoTc == -1) return fallbackTc;
  if (envFifoTc >= 0 && envFifoTc <= PCCL_IB_TC_MAX) return static_cast<int>(envFifoTc);
  WARN("NET/IB: Invalid IB_FIFO_TC value %lld (valid range: -1 or 0..%d); using traffic class %d",
       (long long)envFifoTc, PCCL_IB_TC_MAX, fallbackTc);
  return fallbackTc;
}

static inline bool pcclIbParseGlobalTrafficClass(const char* line, uint8_t* trafficClass) {
  static constexpr char prefix[] = "Global tclass=";
  if (line == nullptr || trafficClass == nullptr ||
      strncmp(line, prefix, sizeof(prefix) - 1) != 0) {
    return false;
  }
  const char* valueBegin = line + sizeof(prefix) - 1;
  char* valueEnd = nullptr;
  errno = 0;
  long parsedValue = strtol(valueBegin, &valueEnd, 10);
  if (valueEnd == valueBegin || errno == ERANGE) return false;
  while (*valueEnd != '\0' && isspace(static_cast<unsigned char>(*valueEnd))) ++valueEnd;
  if (*valueEnd != '\0' || parsedValue < 0 || parsedValue > PCCL_IB_TC_MAX) return false;
  *trafficClass = static_cast<uint8_t>(parsedValue);
  return true;
}

static inline bool pcclIbQueryGlobalTrafficClass(const char* devName, uint8_t portNum,
                                                 uint8_t* globalTc) {
  if (devName == nullptr || devName[0] == '\0' || portNum == 0 || globalTc == nullptr) {
    return false;
  }
  char path[PATH_MAX];
  int len = snprintf(path, sizeof(path), "/sys/class/infiniband/%s/tc/%u/traffic_class",
                     devName, static_cast<unsigned>(portNum));
  if (len < 0 || static_cast<size_t>(len) >= sizeof(path)) return false;

  FILE* file = fopen(path, "r");
  if (file == nullptr) {
    if (errno != ENOENT && errno != EACCES && errno != EPERM) {
      WARN("NET/IB: Failed to open %s: %s", path, strerror(errno));
    }
    return false;
  }

  bool found = false;
  uint8_t parsed = 0;
  char line[256];
  while (fgets(line, sizeof(line), file) != nullptr) {
    if (pcclIbParseGlobalTrafficClass(line, &parsed)) {
      found = true;
      break;
    }
  }
  if (!found && ferror(file)) {
    WARN("NET/IB: Failed to read %s", path);
  }
  fclose(file);
  if (found) *globalTc = parsed;
  return found;
}

struct ncclIbRequest {
  struct ncclIbNetCommBase* base;
  int type;
  int events;
  struct ncclIbNetCommDevBase* devBase;
  struct ncclSocket* sock;
  int nreqs;
  union {
    struct {
    int size;
    void* data;
    uint32_t lkey;
    size_t offset;
    } send;
    struct {
      int sizes[NCCL_NET_IB_MAX_RECVS];
    } recv;
  };
  // GIN proxy bookkeeping (used only for GIN iput/iget/iflush requests).
  void* ginProxyCtx;
  uint32_t ginPeerRank;
};

static inline void ncclIbAddEvent(struct ncclIbRequest* req, int /*devIndex*/) {
  req->events++;
}

struct ncclIbNetCommDevBase {
  int ibDevN;
    struct ibv_pd* pd;
    struct ibv_cq* cq;
};

enum ncclIbCommState {
    ncclIbCommStateStart = 0,
    ncclIbCommStateConnect = 1,
    ncclIbCommStateAccept = 3,
    ncclIbCommStateSend = 4,
    ncclIbCommStateRecv = 5,
    ncclIbCommStateConnected = 6,
};

enum ncclIbRecvMatchingScheme {
  BY_INDEX = 0,
  BY_ID = 1,
};

struct ncclIbCommStage {
    enum ncclIbCommState state;
    int offset;
    void* buffer;
    void* comm;
};

struct ncclIbListenComm {
  int dev;
  struct ncclSocket sock;
  struct ncclIbCommStage stage;
};

struct ncclIbSendFifo {
    uint64_t addr;
    int      size;
    uint32_t rkey;
    // TODO: Match the upstream NCCL CTS FIFO layout after porting its shared
    // logical request-ID generation and request completion records. Those
    // features remove the need for reqIdx/reserved and these narrowed fields.
    uint8_t  nreqs;
    uint8_t  reqIdx;
    uint16_t reserved;
    uint32_t tag;
    uint64_t idx;
};

// A per-dev struct for netIbSendComm
struct alignas(8) ncclIbSendCommDev {
    struct ncclIbNetCommDevBase base;
    // Scratchpad MR used as the local SGE of FETCH_AND_ADD atomic ops issued
    // by the GIN proxy iputSignal path.
    struct ibv_mr* putSignalScratchpadMr;
};

// We need to support NCCL_NET_MAX_REQUESTS for each concurrent receive
#define NET_IB_MAX_REQUESTS (NCCL_NET_MAX_REQUESTS * NCCL_NET_IB_MAX_RECVS)
static_assert(NET_IB_MAX_REQUESTS <= 256, "request id are encoded in wr_id and we need up to 8 requests ids per completion");

struct alignas(32) ncclIbNetCommBase {
    bool isSend;
    struct ncclIbRequest reqs[NET_IB_MAX_REQUESTS];
    struct ibv_qp* qps[NCCL_IB_MAX_QPS];
    uint64_t fifoHead;
    int nqps;
    int qpIndex;
    int splitDataOnQps;
    struct ncclSocket sock;
    int ready;
    uint32_t remOooRqSize;
    int oooRq;
    int recvMatchingScheme;
    // statistics about the comm
    struct ncclIbStats stats;
};

struct ncclIbNetCommDevBase* ncclIbGetNetCommDevBase(ncclIbNetCommBase* base, int devIndex);

int64_t ncclParamIbSplitSizeThreshold();

// Both peers use the maximum receive capacity advertised in CTS, not the
// actual send lengths. Split and threshold settings must match on both peers.
static inline int ncclIbCommBaseGetNqpsPerRequest(struct ncclIbNetCommBase* baseComm, int maxRecvSize) {
  if (baseComm->nqps <= 0) {
    ERROR("NET/IB: %s: Invalid nqps=%d (comm=%p)", __func__, baseComm->nqps, baseComm);
    return ncclInternalError;
  }
  if (!baseComm->splitDataOnQps) return 1;
  const int64_t threshold = ncclParamIbSplitSizeThreshold();
  return threshold > 0 && maxRecvSize <= threshold ? 1 : baseComm->nqps;
}

struct ncclIbSendComm {
    struct ncclIbNetCommBase base;
    // Start with CTS FIFO and ibv structs as they have alignment restrictions

    // CTS FIFO from which the sender reads the Clear-to-Send (CTS) messages that
    // are written by the receiver (The receiver side writes into it upon
    // issuing a (multi-)receive request). Each row in the 2D array corresponds
    // to a single CTS message but can describe multiple recv-requests issued
    // on the receiver side.
    struct ncclIbSendFifo ctsFifo[NET_IB_MAX_REQUESTS][NCCL_NET_IB_MAX_RECVS];
    struct ibv_sge sges[NCCL_NET_IB_MAX_RECVS];
    struct ibv_send_wr wrs[NCCL_NET_IB_MAX_RECVS + 1];

    struct ncclIbSendCommDev dev;
    // Array of pointers to store the send requests for faster access. The
    // pointers are pointing into requests stored in ncclIbNetCommBase::reqs[]
    // array. The requests are inserted to this array based on the "slot" they
    // are associated with.
    struct ncclIbRequest* fifoReqs[NET_IB_MAX_REQUESTS][NCCL_NET_IB_MAX_RECVS];

    struct ibv_mr* fifoMr;
    int netDev;
    int ar; // Use adaptive routing when enabled on the selected device
    // Local scratchpad target for the GIN proxy iputSignal atomic FETCH_AND_ADD.
    uint64_t putSignalScratchpad;
};
// The SendFifo needs to be 32-byte aligned and each element needs
// to be a 32-byte multiple, so that an entry does not get split and
// written out of order when IB Relaxed Ordering is enabled
static_assert((sizeof(struct ncclIbNetCommBase) % 32) == 0, "ncclIbNetCommBase size must be 32-byte multiple to ensure ctsFifo is at proper offset");
static_assert((offsetof(struct ncclIbSendComm, ctsFifo) % 32) == 0, "ncclIbSendComm ctsFifo must be 32-byte aligned");
static_assert(NCCL_NET_IB_MAX_RECVS <= UINT8_MAX, "nreqs must fit in ncclIbSendFifo::nreqs");
static_assert(NET_IB_MAX_REQUESTS <= UINT8_MAX + 1, "request index must fit in ncclIbSendFifo::reqIdx");
static_assert(sizeof(struct ncclIbSendFifo) == 32, "ncclIbSendFifo element size must be 32 bytes");
static_assert((offsetof(struct ncclIbSendComm, sges) % 32) == 0, "sges must be 32-byte aligned");
static_assert((offsetof(struct ncclIbSendComm, wrs) % 32) == 0, "wrs must be 32-byte aligned");

struct ncclIbGpuFlush {
    int enabled;
    int useWrite;  // 1 = use RDMA Write when the NIC does not support RDMA Read
    int hostMem;
    struct ibv_mr* hostMr;
    struct ibv_sge sge;
    struct ibv_qp* qp;
};

// This structure describes the FIFO which the receiver uses when it sends CTS
// messages to the sender.
struct ncclIbRemCtsFifo {
    // A "shadow" structure of the sender's CTS FIFO in which the receiver tracks
    // the CTS FIFO locally on its side. Receiver uses this memory to place the
    // CTS messages and populates the RDMA message "gather address" with the
    // memory of the CTS message that is sent.
    struct ncclIbSendFifo elems[NET_IB_MAX_REQUESTS][NCCL_NET_IB_MAX_RECVS];
    uint64_t fifoTail;
    uint64_t addr;
    uint32_t rkey;
    uint32_t tail;
    uint32_t flags;
    struct ibv_mr* mr;
    struct ibv_sge sge;
};

struct alignas(16) ncclIbRecvCommDev {
    struct ncclIbNetCommDevBase base;
};

struct ncclIbRecvComm {
    struct ncclIbNetCommBase base;
    struct ncclIbRecvCommDev dev;
    // Structure to hold all the related structures regarding the CTS FIFO
    // structure.
    struct ncclIbRemCtsFifo remCtsFifo;
    struct ibv_recv_wr ibRecvWorkRequest;
    struct ncclIbRequest* recvReqs[NET_IB_MAX_REQUESTS];
    struct ncclIbGpuFlush gpuFlush;
};
static_assert((offsetof(struct ncclIbRecvComm, remCtsFifo) % 32) == 0, "ncclIbSendComm fifo must be 32-byte aligned");

ncclResult_t ncclIbBaseCommInit(struct ncclIbNetCommBase* baseComm, bool isSend);
ncclResult_t ncclIbRecvCommInit(struct ncclIbRecvComm* recvComm);
ncclResult_t ncclIbSendCommInit(struct ncclIbSendComm* sendComm);

static ncclResult_t ncclIbStatsInit(struct ncclIbStats* stat) {
  __atomic_store_n(&stat->fatalErrorCount, 0, std::memory_order_relaxed);
  return ncclSuccess;
}
static void ncclIbStatsFatalError(struct ncclIbStats* stat){
  __atomic_fetch_add(&stat->fatalErrorCount, 1, std::memory_order_relaxed);
}
static void ncclIbQpFatalError(struct ibv_qp* qp) {
  ncclIbStatsFatalError((struct ncclIbStats*)qp->qp_context);
}
static void ncclIbCqFatalError(struct ibv_cq* cq) {
  ncclIbStatsFatalError((struct ncclIbStats*)cq->cq_context);
}
static void ncclIbDevFatalError(struct ncclIbDev* dev) {
  ncclIbStatsFatalError(&dev->stats);
}
ncclResult_t ncclIbStatsCheckFatalCount(struct ncclIbStats* stat, const char* funcName);

extern pthread_t ncclIbAsyncThread;
void* ncclIbAsyncThreadMain(void* args);

ncclResult_t ncclIbGdrSupport();
ncclResult_t ncclIbPeerMemSupport();
ncclResult_t ncclIbDmaBufSupport(int dev);

// GIN bridge entry points (wrappers around the existing IB transport surface).
ncclResult_t ncclIbInitDevices(ncclDebugLogger_t logFunction, void* config);
ncclResult_t ncclIbFinalizeDevices();
ncclResult_t ncclIbSetTrafficClass(void* ctx, int trafficClass);
ncclResult_t ncclIbGetPhysProperties(int dev, ncclNetProperties_t* props);
ncclResult_t ncclIbRegMrDmaBufInternal(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, uint64_t mrFlags, void** mhandle);

ncclResult_t ncclIbGetGidIndex(struct ibv_context *context, uint8_t portNum, const struct ibv_port_attr* portAttr, int *gidIndex);
int ncclIbGidIndexFromDevice(int netDev);
ncclResult_t ncclIbGetRequest(struct ncclIbNetCommBase* base, struct ncclIbRequest** req);
ncclResult_t ncclIbFreeRequest(struct ncclIbRequest* r);


// Net IB plugin entry functions.
ncclResult_t ncclIbInit(void** ctx, uint64_t commId, ncclNetCommConfig_t* config, ncclDebugLogger_t logFunction, ncclProfilerCallback_t profFunction);
ncclResult_t ncclIbFinalize(void* ctx);
ncclResult_t ncclIbDevices(int* ndev);
ncclResult_t ncclIbGetProperties(int dev, ncclNetProperties_t* props);
ncclResult_t ncclIbListen(void* ctx, int dev, void* opaqueHandle, void** listenComm);
ncclResult_t ncclIbConnect(void* ctx, int dev, void* opaqueHandle, void** sendComm, ncclNetDeviceHandle_t** sendDevComm);
ncclResult_t ncclIbAccept(void* listenComm, void** recvComm, ncclNetDeviceHandle_t** recvDevComm);
ncclResult_t ncclIbRegMr(void* comm, void* data, size_t size, int type, void** mhandle);
ncclResult_t ncclIbRegMrInternal(void* comm, void* data, size_t size, int type, uint64_t mrFlags,
                                 void** mhandle);
ncclResult_t ncclIbDeregMr(void* comm, void* mhandle);
ncclResult_t ncclIbIsend(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* phandle, void** request);
ncclResult_t ncclIbIrecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** phandles, void** request);
ncclResult_t ncclIbIflush(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request);
ncclResult_t ncclIbTest(void* request, int* done, int* sizes);
ncclResult_t ncclIbCloseSend(void* sendComm);
ncclResult_t ncclIbCloseRecv(void* recvComm);
ncclResult_t ncclIbCloseListen(void* listenComm);


#endif
