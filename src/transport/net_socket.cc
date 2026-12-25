/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "core.h"
#include "socket.h"
#include "net.h"
#include "param.h"
#ifdef NCCL_ENABLE_NET_PROFILING
#include "pccl_profiler.h"
#include "profiler/net_socket_v1.h"
#endif

#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <poll.h>
#include <limits.h>
#include <fcntl.h>
#include <mutex>

/* Init functions */
static int ncclNetIfs = -1;
struct ncclNetSocketDev {
  union ncclSocketAddress addr;
  char devName[MAX_IF_NAME_SIZE];
  char* pciPath;
};
static struct ncclNetSocketDev ncclNetSocketDevs[MAX_IFS];

static std::mutex ncclNetSocketMutex;
static int netRefCount;

static ncclProfilerCallback_t ncclProfilerFunction;

static ncclResult_t ncclNetSocketGetPciPath(char* devName, char** pciPath) {
  char devicePath[PATH_MAX];
  snprintf(devicePath, PATH_MAX, "/sys/class/net/%s/device", devName);
  // May return NULL if the file doesn't exist.
  *pciPath = realpath(devicePath, NULL);
  return ncclSuccess;
}

ncclResult_t ncclNetSocketInit(void** ctx, uint64_t /*commId*/, ncclNetCommConfig_t* /*config*/,
                               ncclDebugLogger_t logFunction, ncclProfilerCallback_t profFunction) {
  *ctx = NULL;
  std::lock_guard<std::mutex> lock(ncclNetSocketMutex);
  if (netRefCount == 0) {
    ncclProfilerFunction = profFunction;
    if (ncclNetIfs == -1) {
      char names[MAX_IF_NAME_SIZE*MAX_IFS];
      union ncclSocketAddress addrs[MAX_IFS];
      int nIfs = 0;
      ncclResult_t ret = ncclFindInterfaces(names, addrs, MAX_IF_NAME_SIZE, MAX_IFS, &nIfs);
      if (ret != ncclSuccess || nIfs <= 0) {
        ERROR("NET/Socket : no interface found");
        return (ret != ncclSuccess) ? ret : ncclInternalError;
      } else {
        ncclNetIfs = nIfs;
        #define MAX_LINE_LEN (2047)
        char line[MAX_LINE_LEN+1];
        char addrline[SOCKET_NAME_MAXLEN+1];
        line[0] = '\0';
        addrline[SOCKET_NAME_MAXLEN] = '\0';
        for (int i=0; i<ncclNetIfs; i++) {
          strcpy(ncclNetSocketDevs[i].devName, names+i*MAX_IF_NAME_SIZE);
          memcpy(&ncclNetSocketDevs[i].addr, addrs+i, sizeof(union ncclSocketAddress));
          NCCLCHECK(ncclNetSocketGetPciPath(ncclNetSocketDevs[i].devName, &ncclNetSocketDevs[i].pciPath));
          snprintf(line+strlen(line), MAX_LINE_LEN-strlen(line), " [%d]%s:%s", i, names+i*MAX_IF_NAME_SIZE,
              ncclSocketToString(&addrs[i], addrline));
        }
        line[MAX_LINE_LEN] = '\0';
        INFO(NCCL_INIT|NCCL_NET,"NET/Socket : Using%s", line);
      }
    }
  }
  netRefCount++;
  return ncclSuccess;
}

ncclResult_t ncclNetSocketDevices(int* ndev) {
  *ndev = ncclNetIfs;
  return ncclSuccess;
}

static ncclResult_t ncclNetSocketGetSpeed(char* devName, int* speed) {
  *speed = 0;
  char speedPath[PATH_MAX];
  sprintf(speedPath, "/sys/class/net/%s/speed", devName);
  int fd = open(speedPath, O_RDONLY);
  if (fd != -1) {
    char speedStr[] = "        ";
    if (read(fd, speedStr, sizeof(speedStr)-1) > 0) {
      speedStr[sizeof(speedStr)-1] = '\0';
      *speed = strtol(speedStr, NULL, 0);
    }
    close(fd);
  }
  if (*speed <= 0) {
    INFO(NCCL_NET, "Could not get speed from %s. Defaulting to 10 Gbps.", speedPath);
    *speed = 10000;
  }
  return ncclSuccess;
}

ncclResult_t ncclNetSocketGetProperties(int dev, ncclNetProperties_t* props) {
  props->netDeviceType = NCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  props->maxP2pBytes = MAX_NET_SIZE;
  props->maxCollBytes = MAX_COLLNET_SIZE;
  props->maxMultiRequestSize = 1;
  props->railId = NCCL_NET_ID_UNDEF;
  props->planeId = NCCL_NET_ID_UNDEF;
  props->name = ncclNetSocketDevs[dev].devName;
  props->pciPath = ncclNetSocketDevs[dev].pciPath;
  props->guid = dev;
  props->ptrSupport = NCCL_PTR_HOST;
  props->regIsGlobal = 0;
  props->forceFlush = 0;
  NCCLCHECK(ncclNetSocketGetSpeed(props->name, &props->speed));
  props->latency = 0; // Not set
  props->port = 0;
  props->maxComms = 65536;
  props->maxRecvs = 1;
  return ncclSuccess;
}

/* Communication functions */

#define MAX_SOCKETS 64
#define MAX_THREADS 16
#define MAX_REQUESTS NCCL_NET_MAX_REQUESTS
#define SOCKET_CTRL_SIZE ((int)sizeof(int))

NCCL_PARAM(SocketInlineSize, "SOCKET_INLINE", /*128 B=*/1 << 7);
NCCL_PARAM(SocketMinTaskSize, "SOCKET_MIN_TASKSIZE", /*64 KiB=*/1 << 16);
NCCL_PARAM(SocketNsocksPerThread, "NSOCKS_PERTHREAD", -2);
NCCL_PARAM(SocketNthreads, "SOCKET_NTHREADS", -2);

enum ncclNetSocketCommState {
  ncclNetSocketCommStateStart = 0,
  ncclNetSocketCommStateConnect = 1,
  ncclNetSocketCommStateAccept = 3,
  ncclNetSocketCommStateSend = 4,
  ncclNetSocketCommStateRecv = 5,
};

struct ncclNetSocketCommStage {
  enum ncclNetSocketCommState state;
  uint8_t iteration;
  struct ncclSocket* sock;
  struct ncclNetSocketComm* comm;
};

struct ncclNetSocketHandle {
  union ncclSocketAddress connectAddr;
  uint64_t magic; // random number to help debugging
  int nSocks;
  int nThreads;
  struct ncclNetSocketCommStage stage;
};

#ifdef NCCL_ENABLE_NET_PROFILING
struct ncclProfilerInfo {
  void* eHandle;
  void* pHandle;
};
#endif

struct ncclNetSocketTask {
  int op;
  void* data;
  int size;
  struct ncclSocket* sock;
  int offset;
  int used;
  ncclResult_t result;
#ifdef NCCL_ENABLE_NET_PROFILING
  struct ncclProfilerInfo* pInfo;
#endif
};

struct ncclNetSocketRequest {
  int op;
  void* data;
  int size;
  void* inlineData;
  struct ncclSocket* ctrlSock;
  int offset;
  int used;
  struct ncclNetSocketComm* comm;
  struct ncclNetSocketTask* tasks[MAX_SOCKETS];
  int nSubs;
#ifdef NCCL_ENABLE_NET_PROFILING
  struct ncclProfilerInfo pInfo;
#endif
};

struct ncclNetSocketTaskQueue {
  int next;
  int len;
  struct ncclNetSocketTask* tasks;
};

struct ncclNetSocketThreadResources {
  struct ncclNetSocketTaskQueue threadTaskQueue;
  int stop;
  struct ncclNetSocketComm* comm;
  pthread_mutex_t threadLock;
  pthread_cond_t  threadCond;
};

struct ncclNetSocketListenComm {
  struct ncclSocket sock;
  struct ncclNetSocketCommStage stage;
  int nSocks;
  int nThreads;
  int dev;
};

struct ncclNetSocketComm {
  struct ncclSocket ctrlSock;
  struct ncclSocket socks[MAX_SOCKETS];
  int dev;
  int hggcDev;
  int nSocks;
  int nThreads;
  int nextSock;
  int inlineSize;
  int minTaskSize;
  void* inlineData;
  struct ncclNetSocketRequest requests[MAX_REQUESTS];
  pthread_t helperThread[MAX_THREADS];
  struct ncclNetSocketThreadResources threadResources[MAX_THREADS];
};

static ncclResult_t ncclNetSocketInitInlineData(struct ncclNetSocketComm* comm) {
  int64_t inlineSize = ncclParamSocketInlineSize();
  int64_t minTaskSize = ncclParamSocketMinTaskSize();
  if (inlineSize < 0 || inlineSize > INT_MAX - SOCKET_CTRL_SIZE || minTaskSize < 0 || minTaskSize > INT_MAX) {
    ERROR("NET/Socket : invalid PCCL_SOCKET_INLINE or PCCL_SOCKET_MIN_TASKSIZE");
    return ncclInvalidArgument;
  }
  // Keep the buffer stride and task partitioning fixed for the lifetime of this connection.
  comm->inlineSize = (int)inlineSize;
  comm->minTaskSize = (int)minTaskSize;
  NCCLCHECK(ncclCalloc(&comm->inlineData, MAX_REQUESTS * (SOCKET_CTRL_SIZE + (size_t)comm->inlineSize)));
  return ncclSuccess;
}

void* persistentSocketThread(void *args_) {
  struct ncclNetSocketThreadResources* resource = (struct ncclNetSocketThreadResources*)args_;
  struct ncclNetSocketComm* comm = resource->comm;
  struct ncclNetSocketTaskQueue* myQueue = &resource->threadTaskQueue;
  int nSocksPerThread = comm->nSocks / comm->nThreads;
#ifdef NCCL_ENABLE_NET_PROFILING
  void* eHandle[MAX_REQUESTS * MAX_SOCKETS] = {0};
#endif
  while (1) {
    int idle = 1;
    int mark = myQueue->next; // mark newest task seen
    for (int i=0; i<myQueue->len; i+=nSocksPerThread) {
      int repeat;
      do {
        repeat = 0;
        for (int j=0; j<nSocksPerThread; j++) {
          struct ncclNetSocketTask* r = myQueue->tasks+i+j;
#ifdef NCCL_ENABLE_NET_PROFILING
          if (__atomic_load_n(&r->pInfo, __ATOMIC_ACQUIRE) == NULL) continue;
#endif
          if (r != NULL && r->used == 1 && r->offset < r->size) {
#ifdef NCCL_ENABLE_NET_PROFILING
            if (!eHandle[i+j] && r->pInfo->pHandle && ncclProfilerFunction) {
              ncclProfilerNetSockDescr_v1_t data;
              data.type = ncclProfileSocket;
              data.sock.fd = r->sock->fd;
              data.sock.op = r->op;
              data.sock.length = r->size;
              NCCLVERIFY(ncclProfilerFunction(&eHandle[i+j], ncclProfilerNetEventStart, r->pInfo->pHandle,
                                              NCCL_PROFILER_NET_TYPE_SOCK | NCCL_PROFILER_NET_SOCKET_VER, &data));
            }
#endif
            r->result = ncclSocketProgress(r->op, r->sock, r->data, r->size, &r->offset);
#ifdef NCCL_ENABLE_NET_PROFILING
            if ((r->result != ncclSuccess || r->offset == r->size) && eHandle[i+j]) {
              NCCLVERIFY(ncclProfilerFunction(&eHandle[i+j], ncclProfilerNetEventStop, NULL, 0, NULL));
              eHandle[i+j] = NULL;
            }
#endif
            if (r->result != ncclSuccess) {
#ifdef NCCL_ENABLE_NET_PROFILING
              __atomic_store_n(&r->pInfo, nullptr, __ATOMIC_RELEASE);
#endif
              WARN("NET/Socket : socket progress error");
              return NULL;
            }
            idle = 0;
            if (r->offset < r->size) repeat = 1;
#ifdef NCCL_ENABLE_NET_PROFILING
            else __atomic_store_n(&r->pInfo, nullptr, __ATOMIC_RELEASE);
#endif
          }
        }
      } while (repeat);
    }
    if (idle) {
      pthread_mutex_lock(&resource->threadLock);
      while (mark == myQueue->next && resource->stop == 0) { // no new tasks, wait
        pthread_cond_wait(&resource->threadCond, &resource->threadLock);
      }
      pthread_mutex_unlock(&resource->threadLock);
    }
    if (resource->stop) return NULL;
  }
}

ncclResult_t ncclNetSocketGetNsockNthread(int dev, int* ns, int* nt) {
  int nSocksPerThread = ncclParamSocketNsocksPerThread();
  int nThreads = ncclParamSocketNthreads();
  int fd = -1;
  if (nThreads > MAX_THREADS) {
    WARN("NET/Socket : PCCL_SOCKET_NTHREADS is greater than the maximum allowed, setting to %d", MAX_THREADS);
    nThreads = MAX_THREADS;
  }
  if (nThreads == -2 || nSocksPerThread == -2) {
    ncclResult_t res = ncclSuccess;
    // Auto-detection
    int autoNt=0, autoNs=1; // By default, we only use the main thread and do not spawn extra threads
    char vendorPath[PATH_MAX];
    snprintf(vendorPath, PATH_MAX, "/sys/class/net/%s/device/vendor", ncclNetSocketDevs[dev].devName);
    char* rPath = realpath(vendorPath, NULL);
    if (!rPath) {
      TRACE(NCCL_NET, "realpath of %s failed : %s\n", vendorPath, strerror(errno));
      goto end;
    }
    fd = open(rPath, O_RDONLY);
    NCCLCHECK(ncclFree(rPath));
    if (fd == -1) {
      // Could not find device vendor. This is handled silently so
      // we don't want to print an INFO error.
      TRACE(NCCL_NET, "Open of %s failed : %s", vendorPath, strerror(errno));
      goto end;
    }
    char vendor[7];
    strncpy(vendor, "0x0000", 7);
    SYSCHECKGOTO(read(fd, vendor, 6), "read", res, end);
    vendor[6] = '\0';
    if (strcmp(vendor, "0x1d0f") == 0) { // AWS
      autoNt = 2;
      autoNs = 8;
    } else if (strcmp(vendor, "0x1ae0") == 0) { // GCP
      autoNt = 4;
      autoNs = 1;
    }
end:
    if (fd >= 0) SYSCHECK(close(fd), "close");
    if (res != ncclSuccess) return res;
    if (nThreads == -2) nThreads = autoNt;
    if (nSocksPerThread == -2) nSocksPerThread = autoNs;
  }
  int nSocks = nSocksPerThread * nThreads;
  if (nSocks > MAX_SOCKETS) {
    nSocksPerThread = MAX_SOCKETS/nThreads;
    WARN("NET/Socket : the total number of sockets is greater than the maximum allowed, setting PCCL_NSOCKS_PERTHREAD to %d", nSocksPerThread);
    nSocks = nSocksPerThread * nThreads;
  }
  *ns = nSocks;
  *nt = nThreads;
  if (nSocks > 0) INFO(NCCL_INIT, "NET/Socket: Using %d threads and %d sockets per thread", nThreads, nSocksPerThread);
  return ncclSuccess;
}

ncclResult_t ncclNetSocketListen(void* /*ctx*/, int dev, void* opaqueHandle, void** listenComm) {
  if (dev < 0 || dev >= ncclNetIfs) { // data transfer socket is based on specified dev
    return ncclInternalError;
  }
  ncclResult_t res = ncclSuccess;
  struct ncclNetSocketHandle* handle = (struct ncclNetSocketHandle*) opaqueHandle;
  memset(handle, 0, sizeof(struct ncclNetSocketHandle));
  static_assert(sizeof(struct ncclNetSocketHandle) <= NCCL_NET_HANDLE_MAXSIZE, "ncclNetSocketHandle size too large");
  struct ncclNetSocketListenComm* comm = NULL;
  NCCLCHECKGOTO(ncclCalloc(&comm, 1), res, fail);
  handle->magic = NCCL_SOCKET_MAGIC;
  NCCLCHECKGOTO(ncclSocketInit(&comm->sock, &ncclNetSocketDevs[dev].addr, handle->magic, ncclSocketTypeNetSocket, NULL, 1), res, fail);
  NCCLCHECKGOTO(ncclSocketListen(&comm->sock), res, fail);
  NCCLCHECKGOTO(ncclSocketGetAddr(&comm->sock, &handle->connectAddr), res, fail);
  NCCLCHECKGOTO(ncclNetSocketGetNsockNthread(dev, &comm->nSocks, &comm->nThreads), res, fail);
  handle->nSocks = comm->nSocks;
  handle->nThreads = comm->nThreads;
  comm->dev = dev;
  *listenComm = comm;
exit:
  return res;
fail:
  if (comm) {
    ncclSocketClose(&comm->sock);
    NCCLCHECK(ncclFree(comm));
  }
  *listenComm = NULL;
  goto exit;
}

ncclResult_t ncclNetSocketConnect(void* /*ctx*/, int dev, void* opaqueHandle, void** sendComm, ncclNetDeviceHandle_t** /*sendDevComm*/) {
  if (dev < 0 || dev >= ncclNetIfs) { // data transfer socket is based on specified dev
    return ncclInternalError;
  }
  ncclResult_t res = ncclSuccess;
  int ready;
  struct ncclNetSocketHandle* handle = (struct ncclNetSocketHandle*) opaqueHandle;
  struct ncclNetSocketCommStage* stage = &handle->stage;
  struct ncclNetSocketComm* comm = stage->comm;
  uint8_t i = stage->iteration;
  struct ncclSocket* sock = stage->sock;
  *sendComm = NULL;

  if (stage->state == ncclNetSocketCommStateConnect) goto socket_connect_check;
  if (stage->state == ncclNetSocketCommStateSend) goto socket_send;

  NCCLCHECKGOTO(ncclCalloc(&comm, 1), res, fail);
  stage->comm = comm;
  comm->nSocks = handle->nSocks;
  comm->nThreads = handle->nThreads;
  comm->dev = dev;
  HGGCCHECK(hggcGetDevice(&comm->hggcDev));
  for (; i<comm->nSocks+1; i++) {
    sock = (i == comm->nSocks) ? &comm->ctrlSock : comm->socks+i;
    NCCLCHECKGOTO(ncclSocketInit(sock, &handle->connectAddr, handle->magic, ncclSocketTypeNetSocket, NULL, 1), res, fail);

    stage->sock = sock;
    stage->state = ncclNetSocketCommStateConnect;
    stage->iteration = i;
    NCCLCHECKGOTO(ncclSocketConnect(sock), res, fail);

socket_connect_check:
    NCCLCHECK(ncclSocketReady(sock, &ready));
    if (!ready) return ncclSuccess;
    stage->state = ncclNetSocketCommStateSend;

socket_send:
    int done = 0;
    NCCLCHECKGOTO(ncclSocketProgress(NCCL_SOCKET_SEND, sock, &i, sizeof(uint8_t), &done), res, fail);
    if (done == 0) return ncclSuccess;
  }
  NCCLCHECKGOTO(ncclNetSocketInitInlineData(comm), res, fail);
  *sendComm = comm;
exit:
  return res;
fail:
  if (comm) {
    ncclSocketClose(&comm->ctrlSock);
    for (int i=0; i<comm->nSocks; i++) {
      ncclSocketClose(&comm->socks[i]);
    }
    NCCLCHECK(ncclFree(comm->inlineData));
    NCCLCHECK(ncclFree(comm));
  }
  *sendComm = NULL;
  goto exit;
}

ncclResult_t ncclNetSocketAccept(void* listenComm, void** recvComm, ncclNetDeviceHandle_t** /*recvDevComm*/) {
  ncclResult_t res = ncclSuccess;
  struct ncclNetSocketListenComm* lComm = (struct ncclNetSocketListenComm*)listenComm;
  struct ncclNetSocketCommStage* stage = &lComm->stage;
  struct ncclNetSocketComm* rComm = stage->comm;
  uint8_t i = stage->iteration;
  struct ncclSocket* sock = stage->sock;
  int ready;

  *recvComm = NULL;
  if (stage->state == ncclNetSocketCommStateAccept) goto socket_accept_check;
  if (stage->state == ncclNetSocketCommStateRecv) goto socket_recv;

  NCCLCHECKGOTO(ncclCalloc(&rComm, 1), res, fail);
  stage->comm = rComm;
  rComm->nSocks = lComm->nSocks;
  rComm->nThreads = lComm->nThreads;
  rComm->dev = lComm->dev;
  HGGCCHECK(hggcGetDevice(&rComm->hggcDev));
  for (; i<rComm->nSocks+1; i++) {
    uint8_t sendSockIdx;

    NCCLCHECKGOTO(ncclCalloc(&sock, 1), res, fail);
    NCCLCHECKGOTO(ncclSocketInit(sock), res, fail);
    stage->sock = sock;
    stage->state = ncclNetSocketCommStateAccept;
    stage->iteration = i;
    NCCLCHECKGOTO(ncclSocketAccept(sock, &lComm->sock), res, fail);

socket_accept_check:
    NCCLCHECKGOTO(ncclSocketReady(sock, &ready), res, fail);
    if (!ready) return ncclSuccess;

    stage->state = ncclNetSocketCommStateRecv;
socket_recv:
    int done = 0;
    NCCLCHECKGOTO(ncclSocketProgress(NCCL_SOCKET_RECV, sock, &sendSockIdx, sizeof(uint8_t), &done), res, fail);
    if (done == 0) return ncclSuccess;

    if (sendSockIdx == rComm->nSocks) memcpy(&rComm->ctrlSock, sock, sizeof(struct ncclSocket));
    else memcpy(rComm->socks+sendSockIdx, sock, sizeof(struct ncclSocket));
    NCCLCHECKGOTO(ncclFree(sock), res, fail);
  }
  NCCLCHECKGOTO(ncclNetSocketInitInlineData(rComm), res, fail);
  *recvComm = rComm;

  /* reset lComm state */
  stage->state = ncclNetSocketCommStateStart;
  stage->iteration = 0;
  stage->sock = NULL;
  stage->comm = NULL;
exit:
  return res;
fail:
  if (rComm) {
    ncclSocketClose(&rComm->ctrlSock);
    for (int i=0; i<rComm->nSocks; i++) {
      ncclSocketClose(&rComm->socks[i]);
    }
    NCCLCHECK(ncclFree(rComm->inlineData));
    NCCLCHECK(ncclFree(rComm));
  }
  ncclFree(sock);
  *recvComm = NULL;
  goto exit;
}

ncclResult_t ncclNetSocketGetRequest(struct ncclNetSocketComm* comm, int op, void* data, int size, struct ncclNetSocketRequest** req) {
  for (int i=0; i<MAX_REQUESTS; i++) {
    struct ncclNetSocketRequest* r = comm->requests+i;
    if (r->used == 0) {
      r->op = op;
      r->data = data;
      r->size = size;
      r->inlineData = (uint8_t*)comm->inlineData + i * (SOCKET_CTRL_SIZE + (size_t)comm->inlineSize);
      r->ctrlSock = &comm->ctrlSock;
      r->offset = 0;
      r->used = 1;
      r->comm = comm;
      r->nSubs = 0;
      *req = r;
      return ncclSuccess;
    }
  }
  ERROR("NET/Socket : unable to allocate requests");
  return ncclInternalError;
}

ncclResult_t ncclNetSocketGetTask(struct ncclNetSocketComm* comm,
#ifdef NCCL_ENABLE_NET_PROFILING
                                  struct ncclProfilerInfo* pInfo,
#endif
                                  int op, void* data, int size, struct ncclNetSocketTask** req) {
  int tid = comm->nextSock % comm->nThreads;
  struct ncclNetSocketThreadResources* res = comm->threadResources+tid;
  struct ncclNetSocketTaskQueue* queue = &res->threadTaskQueue;
  // create helper threads and prepare per-thread task queue
  if (queue->tasks == NULL) {
    // each request can be divided up to nSocks tasks, and
    // these tasks are distributed to nThreads threads,
    // we need to make sure each thread queue has enough slots for MAX_REQUESTS
    queue->len = MAX_REQUESTS * DIVUP(comm->nSocks, comm->nThreads);
    NCCLCHECK(ncclCalloc(&queue->tasks, queue->len));
    queue->next = 0;
    res->comm = comm;
    pthread_mutex_init(&res->threadLock, NULL);
    pthread_cond_init(&res->threadCond, NULL);
    pthread_create(comm->helperThread+tid, NULL, persistentSocketThread, res);
    ncclSetThreadName(comm->helperThread[tid], "PCCL Sock%c%1u%2u%2u", op == NCCL_SOCKET_SEND ? 'S' : 'R', comm->dev, tid, comm->hggcDev);
  }
  struct ncclNetSocketTask* r = queue->tasks+queue->next;
  if (r->used == 0) {
    r->op = op;
    r->data = data;
    r->size = size;
    r->sock = comm->socks + comm->nextSock;
    r->offset = 0;
    r->result = ncclSuccess;
    comm->nextSock = (comm->nextSock + 1) % comm->nSocks;
    r->used = 1;
#ifdef NCCL_ENABLE_NET_PROFILING
    // Each queued task borrows its own request's pInfo, even when the parent handle is null.
    __atomic_store_n(&r->pInfo, pInfo, __ATOMIC_RELEASE);
#endif
    *req = r;
    pthread_mutex_lock(&res->threadLock);
    queue->next = (queue->next+1)%queue->len;
    pthread_cond_signal(&res->threadCond);
    pthread_mutex_unlock(&res->threadLock);
    return ncclSuccess;
  }
  ERROR("NET/Socket : unable to allocate subtasks");
  return ncclInternalError;
}

// Inline complete messages only, so larger transfers avoid an extra payload copy.
static int ncclNetSocketInlineSize(struct ncclNetSocketRequest* r) {
  return r->size <= r->comm->inlineSize ? r->size : 0;
}

ncclResult_t ncclNetSocketTest(void* request, int* done, int* size) {
  *done = 0;
  struct ncclNetSocketRequest *r = (struct ncclNetSocketRequest*)request;
  if (r == NULL) {
    ERROR("NET/Socket : test called with NULL request");
    return ncclInternalError;
  }
  if (r->used == 1) { /* try to send/recv size and inline data */
    // Keep the entire control-message offset across polls, including gaps between header and payload.
    int inlineSize;
    if (r->op == NCCL_SOCKET_SEND) {
      inlineSize = ncclNetSocketInlineSize(r);
      if (r->offset == 0) {
        memcpy(r->inlineData, &r->size, SOCKET_CTRL_SIZE);
        if (inlineSize > 0) memcpy((char*)r->inlineData + SOCKET_CTRL_SIZE, r->data, inlineSize);
      }
      int msgSize = SOCKET_CTRL_SIZE + inlineSize;
      NCCLCHECK(ncclSocketProgress(r->op, r->ctrlSock, r->inlineData, msgSize, &r->offset));
      if (r->offset < msgSize) return ncclSuccess;
    } else {
      // Receive only the header until the sender's actual size is known.
      if (r->offset < SOCKET_CTRL_SIZE) {
        NCCLCHECK(ncclSocketProgress(r->op, r->ctrlSock, r->inlineData, SOCKET_CTRL_SIZE, &r->offset));
        if (r->offset < SOCKET_CTRL_SIZE) return ncclSuccess;
        int senderSize;
        memcpy(&senderSize, r->inlineData, SOCKET_CTRL_SIZE);
        if (senderSize < 0 || senderSize > r->size) {
          char line[SOCKET_NAME_MAXLEN+1];
          union ncclSocketAddress addr;
          NCCLCHECK(ncclSocketGetAddr(r->ctrlSock, &addr));
          ERROR("NET/Socket : peer %s message truncated or invalid : receiving %d bytes instead of %d. "
                "Check collective sizes and environment settings (e.g. PCCL_PROTO, PCCL_ALGO) between ranks",
                ncclSocketToString(&addr, line), senderSize, r->size);
          return ncclInvalidUsage;
        }
        r->size = senderSize;
      }
      inlineSize = ncclNetSocketInlineSize(r);
      int offset = r->offset - SOCKET_CTRL_SIZE;
      if (offset < inlineSize) {
        NCCLCHECK(ncclSocketProgress(r->op, r->ctrlSock, r->data, inlineSize, &offset));
        r->offset = SOCKET_CTRL_SIZE + offset;
        if (offset < inlineSize) return ncclSuccess;
      }
    }
    r->used = 2;
    r->offset = inlineSize;
    int chunkOffset = r->offset, i = 0;
    if (r->comm->nSocks > 0) {
      // Each request can be divided into at most nSocks tasks, excluding inline data.
      int remaining = r->size - r->offset;
      int taskSize = std::max(r->comm->minTaskSize, remaining / r->comm->nSocks + (remaining % r->comm->nSocks != 0));
      while (chunkOffset < r->size) {
        int chunkSize = std::min(taskSize, r->size-chunkOffset);
#ifdef NCCL_ENABLE_NET_PROFILING
        NCCLCHECK(ncclNetSocketGetTask(r->comm, &r->pInfo, r->op, (char*)r->data + chunkOffset, chunkSize,
                                       r->tasks + i++));
#else
        NCCLCHECK(ncclNetSocketGetTask(r->comm, r->op, (char*)(r->data)+chunkOffset, chunkSize, r->tasks+i++));
#endif
        chunkOffset += chunkSize;
      }
    }
    r->nSubs = i;
  }
  if (r->used == 2) { // already exchanged size
    if (r->nSubs > 0) {
      int nCompleted = 0;
      for (int i=0; i<r->nSubs; i++) {
        struct ncclNetSocketTask* sub = r->tasks[i];
#ifdef NCCL_ENABLE_NET_PROFILING
        // The helper releases the request only after its socket event has stopped.
        if (__atomic_load_n(&sub->pInfo, __ATOMIC_ACQUIRE)) continue;
#endif
        if (sub->result != ncclSuccess) return sub->result;
        if (sub->offset == sub->size) nCompleted++;
      }
      if (nCompleted == r->nSubs) {
        if (size) *size = r->size;
        *done = 1;
        r->used = 0;
        for (int i=0; i<r->nSubs; i++) {
          struct ncclNetSocketTask* sub = r->tasks[i];
          sub->used = 0;
        }
      }
    } else { // progress request using main thread
#ifdef NCCL_ENABLE_NET_PROFILING
      if (r->pInfo.pHandle && ncclProfilerFunction) {
        ncclProfilerNetSockDescr_v1_t data;
        data.type = ncclProfileSocket;
        data.sock.fd = r->ctrlSock->fd;
        data.sock.op = r->op;
        data.sock.length = r->size;
        NCCLVERIFY(ncclProfilerFunction(&r->pInfo.eHandle, ncclProfilerNetEventStart, r->pInfo.pHandle,
                                        NCCL_PROFILER_NET_TYPE_SOCK | NCCL_PROFILER_NET_SOCKET_VER, &data));
        r->pInfo.pHandle = NULL;
      }
      ncclResult_t ret = ncclSuccess;
      if (r->offset < r->size) ret = ncclSocketProgress(r->op, r->ctrlSock, r->data, r->size, &r->offset);
      if ((ret != ncclSuccess || r->offset == r->size) && r->pInfo.eHandle) {
        NCCLVERIFY(ncclProfilerFunction(&r->pInfo.eHandle, ncclProfilerNetEventStop, NULL, 0, NULL));
        r->pInfo.eHandle = NULL;
      }
      NCCLCHECK(ret);
#else
      if (r->offset < r->size) {
        NCCLCHECK(ncclSocketProgress(r->op, r->ctrlSock, r->data, r->size, &r->offset));
      }
#endif
      if (r->offset == r->size) {
        if (size) *size = r->size;
        *done = 1;
        r->used = 0;
      }
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclNetSocketRegMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  return (type != NCCL_PTR_HOST) ? ncclInternalError : ncclSuccess;
}
ncclResult_t ncclNetSocketDeregMr(void* comm, void* mhandle) { return ncclSuccess; }

ncclResult_t ncclNetSocketIsend(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* phandle, void** request) {
  struct ncclNetSocketComm* comm = (struct ncclNetSocketComm*)sendComm;
  NCCLCHECK(ncclNetSocketGetRequest(comm, NCCL_SOCKET_SEND, data, (int)size, (struct ncclNetSocketRequest**)request));
#ifdef NCCL_ENABLE_NET_PROFILING
  struct ncclNetSocketRequest* req = *(struct ncclNetSocketRequest**)request;
  req->pInfo = {NULL, phandle};
#endif
  return ncclSuccess;
}

ncclResult_t ncclNetSocketIrecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** phandles, void** request) {
  struct ncclNetSocketComm* comm = (struct ncclNetSocketComm*)recvComm;
  if (n != 1) return ncclInternalError;
  NCCLCHECK(ncclNetSocketGetRequest(comm, NCCL_SOCKET_RECV, data[0], (int)sizes[0], (struct ncclNetSocketRequest**)request));
#ifdef NCCL_ENABLE_NET_PROFILING
  struct ncclNetSocketRequest* req = *(struct ncclNetSocketRequest**)request;
  req->pInfo = {NULL, phandles ? phandles[0] : NULL};
#endif
  return ncclSuccess;
}

ncclResult_t ncclNetSocketIflush(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request) {
  // We don't support hggc pointers, so we don't need a flush operation
  return ncclInternalError;
}

ncclResult_t ncclNetSocketCloseListen(void* opaqueComm) {
  struct ncclNetSocketListenComm* comm = (struct ncclNetSocketListenComm*)opaqueComm;
  if (comm) {
    int ready;
    NCCLCHECK(ncclSocketReady(&comm->sock, &ready));
    if (ready) NCCLCHECK(ncclSocketClose(&comm->sock));
    NCCLCHECK(ncclFree(comm));
  }
  return ncclSuccess;
}

ncclResult_t ncclNetSocketClose(void* opaqueComm) {
  struct ncclNetSocketComm* comm = (struct ncclNetSocketComm*)opaqueComm;
  if (comm) {
    for (int i=0; i<comm->nThreads; i++) {
      struct ncclNetSocketThreadResources* res = comm->threadResources+i;
      if (comm->helperThread[i]) {
        pthread_mutex_lock(&res->threadLock);
        res->stop = 1;
        pthread_cond_signal(&res->threadCond);
        pthread_mutex_unlock(&res->threadLock);
        pthread_join(comm->helperThread[i], NULL);
      }
      struct ncclNetSocketTaskQueue* queue = &res->threadTaskQueue;
      NCCLCHECK(ncclFree(queue->tasks));
    }
    int ready;
    NCCLCHECK(ncclSocketReady(&comm->ctrlSock, &ready));
    if (ready) NCCLCHECK(ncclSocketClose(&comm->ctrlSock));
    for (int i=0; i<comm->nSocks; i++) {
      NCCLCHECK(ncclSocketReady(&comm->socks[i], &ready));
      if (ready) NCCLCHECK(ncclSocketClose(&comm->socks[i]));
    }
    NCCLCHECK(ncclFree(comm->inlineData));
    NCCLCHECK(ncclFree(comm));
  }
  return ncclSuccess;
}

ncclResult_t ncclNetSocketFinalize(void* /*ctx*/) {
  std::lock_guard<std::mutex> lock(ncclNetSocketMutex);
  netRefCount--;
  return ncclSuccess;
}

ncclNet_t ncclNetSocket = {
  "Socket",
  ncclNetSocketInit,
  ncclNetSocketDevices,
  ncclNetSocketGetProperties,
  ncclNetSocketListen,
  ncclNetSocketConnect,
  ncclNetSocketAccept,
  ncclNetSocketRegMr,
  NULL, // No DMA-BUF support
  ncclNetSocketDeregMr,
  ncclNetSocketIsend,
  ncclNetSocketIrecv,
  ncclNetSocketIflush,
  ncclNetSocketTest,
  ncclNetSocketClose,
  ncclNetSocketClose,
  ncclNetSocketCloseListen,
  NULL,
  NULL,
  NULL,
  ncclNetSocketFinalize,
  NULL
};
