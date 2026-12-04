/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PCCL_NET_H_
#define PCCL_NET_H_

#include "pccl.h"
#include "pccl_common.h"
#include <stdint.h>
#include <stddef.h>
#include "pccl_device/net_device.h"

#define PCCL_NET_HANDLE_MAXSIZE 128
#define PCCL_MAX_NET_SIZE_BYTES (1ULL << 40)
#define PCCL_NET_OPTIONAL_RECV_COMPLETION 0x1
#define PCCL_NET_MULTI_REQUEST 0x2
#define PCCL_MAX_NET_SIZE (1UL << 30)
#define PCCL_MAX_COLLNET_SIZE (1UL << 29)

#define PCCL_PTR_HOST 0x1
#define PCCL_PTR_HGGC 0x2
#define PCCL_PTR_DMABUF 0x4

// Maximum number of requests per comm object
#define PCCL_NET_MAX_REQUESTS 32

typedef struct {
  char* name;     // Used mostly for logging.
  char* pciPath;  // Path to the PCI device in /sys.
  uint64_t guid;  // Unique identifier for the NIC chip. Important for
                  // cards with multiple PCI functions (Physical or virtual).
  int ptrSupport; // [PCCL_PTR_HOST|PCCL_PTR_HGGC|PCCL_PTR_DMABUF]
  int speed;      // Port speed in Mbps.
  int port;       // Port number.
  float latency;  // Network latency
  int maxComms;   // Maximum number of comms we can create
  int maxRecvs;   // Maximum number of grouped receives.
} pcclNetProperties_v6_t;

typedef struct {
  // Name of the network (mainly for logs)
  const char* name;
  // Initialize the network.
  pcclResult_t (*init)(pcclDebugLogger_t logFunction);
  // Return the number of adapters.
  pcclResult_t (*devices)(int* ndev);
  // Get various device properties.
  pcclResult_t (*getProperties)(int dev, pcclNetProperties_v6_t* props);
  // Create a receiving object and provide a handle to connect to it. The
  // handle can be up to PCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged
  // between ranks to create a connection.
  pcclResult_t (*listen)(int dev, void* handle, void** listenComm);
  // Connect to a handle and return a sending comm object for that peer.
  // This call must not block for the connection to be established, and instead
  // should return successfully with sendComm == NULL with the expectation that
  // it will be called again until sendComm != NULL.
  pcclResult_t (*connect)(int dev, void* handle, void** sendComm);
  // Finalize connection establishment after remote peer has called connect.
  // This call must not block for the connection to be established, and instead
  // should return successfully with recvComm == NULL with the expectation that
  // it will be called again until recvComm != NULL.
  pcclResult_t (*accept)(void* listenComm, void** recvComm);
  // Register/Deregister memory. Comm can be either a sendComm or a recvComm.
  // Type is either PCCL_PTR_HOST or PCCL_PTR_HGGC.
  pcclResult_t (*regMr)(void* comm, void* data, int size, int type, void** mhandle);
  /* DMA-BUF support */
  pcclResult_t (*regMrDmaBuf)(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle);
  pcclResult_t (*deregMr)(void* comm, void* mhandle);
  // Asynchronous send to a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*isend)(void* sendComm, void* data, int size, int tag, void* mhandle, void** request);
  // Asynchronous recv from a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*irecv)(void* recvComm, int n, void** data, int* sizes, int* tags, void** mhandles, void** request);
  // Perform a flush/fence to make sure all data received with PCCL_PTR_HGGC is
  // visible to the GPU
  pcclResult_t (*iflush)(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request);
  // Test whether a request is complete. If size is not NULL, it returns the
  // number of bytes sent/received.
  pcclResult_t (*test)(void* request, int* done, int* sizes);
  // Close and free send/recv comm objects
  pcclResult_t (*closeSend)(void* sendComm);
  pcclResult_t (*closeRecv)(void* recvComm);
  pcclResult_t (*closeListen)(void* listenComm);
} pcclNet_v6_t;

typedef pcclResult_t (*pcclProfilerCallback_t)(void** eHandle, int type, void* pHandle, int64_t pluginId, void* extData);

typedef struct {
  char* name;                      // Used mostly for logging.
  char* pciPath;                   // Path to the PCI device in /sys.
  uint64_t guid;                   // Unique identifier for the NIC chip. Important for
                                   // cards with multiple PCI functions (Physical or virtual).
  int ptrSupport;                  // [PCCL_PTR_HOST|PCCL_PTR_HGGC|PCCL_PTR_DMABUF]
  int speed;                       // Port speed in Mbps.
  int port;                        // Port number.
  float latency;                   // Network latency
  int maxComms;                    // Maximum number of comms we can create
  int maxRecvs;                    // Maximum number of grouped receives.
  pcclNetDeviceType netDeviceType; // Network offload type
  int netDeviceVersion;            // Version number for network offload
} pcclNetProperties_v7_t;

typedef struct {
  // Name of the network (mainly for logs)
  const char* name;
  // Initialize the network.
  pcclResult_t (*init)(pcclDebugLogger_t logFunction);
  // Return the number of adapters.
  pcclResult_t (*devices)(int* ndev);
  // Get various device properties.
  pcclResult_t (*getProperties)(int dev, pcclNetProperties_v7_t* props);
  // Create a receiving object and provide a handle to connect to it. The
  // handle can be up to PCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged
  // between ranks to create a connection.
  pcclResult_t (*listen)(int dev, void* handle, void** listenComm);
  // Connect to a handle and return a sending comm object for that peer.
  // This call must not block for the connection to be established, and instead
  // should return successfully with sendComm == NULL with the expectation that
  // it will be called again until sendComm != NULL.
  // If *sendDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*connect)(int dev, void* handle, void** sendComm, pcclNetDeviceHandle_v7_t** sendDevComm);
  // Finalize connection establishment after remote peer has called connect.
  // This call must not block for the connection to be established, and instead
  // should return successfully with recvComm == NULL with the expectation that
  // it will be called again until recvComm != NULL.
  // If *recvDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*accept)(void* listenComm, void** recvComm, pcclNetDeviceHandle_v7_t** recvDevComm);
  // Register/Deregister memory. Comm can be either a sendComm or a recvComm.
  // Type is either PCCL_PTR_HOST or PCCL_PTR_HGGC.
  pcclResult_t (*regMr)(void* comm, void* data, int size, int type, void** mhandle);
  /* DMA-BUF support */
  pcclResult_t (*regMrDmaBuf)(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle);
  pcclResult_t (*deregMr)(void* comm, void* mhandle);
  // Asynchronous send to a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*isend)(void* sendComm, void* data, int size, int tag, void* mhandle, void** request);
  // Asynchronous recv from a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*irecv)(void* recvComm, int n, void** data, int* sizes, int* tags, void** mhandles, void** request);
  // Perform a flush/fence to make sure all data received with PCCL_PTR_HGGC is
  // visible to the GPU
  pcclResult_t (*iflush)(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request);
  // Test whether a request is complete. If size is not NULL, it returns the
  // number of bytes sent/received.
  pcclResult_t (*test)(void* request, int* done, int* sizes);
  // Close and free send/recv comm objects
  pcclResult_t (*closeSend)(void* sendComm);
  pcclResult_t (*closeRecv)(void* recvComm);
  pcclResult_t (*closeListen)(void* listenComm);

  // Copy the given mhandle to a dptr in a format usable by this plugin's device code
  pcclResult_t (*getDeviceMr)(void* comm, void* mhandle, void** dptr_mhandle);

  // Notify the plugin that a recv has completed by the device
  pcclResult_t (*irecvConsumed)(void* recvComm, int n, void* request);
} pcclNet_v7_t;

typedef struct {
  char* name;                      // Used mostly for logging.
  char* pciPath;                   // Path to the PCI device in /sys.
  uint64_t guid;                   // Unique identifier for the NIC chip. Important for
                                   // cards with multiple PCI functions (Physical or virtual).
  int ptrSupport;                  // [PCCL_PTR_HOST|PCCL_PTR_HGGC|PCCL_PTR_DMABUF]
  int regIsGlobal;                 // regMr is not tied to a particular comm
  int speed;                       // Port speed in Mbps.
  int port;                        // Port number.
  float latency;                   // Network latency
  int maxComms;                    // Maximum number of comms we can create
  int maxRecvs;                    // Maximum number of grouped receives.
  pcclNetDeviceType netDeviceType; // Network offload type
  int netDeviceVersion;            // Version number for network offload
} pcclNetProperties_v8_t;

typedef struct {
  // Name of the network (mainly for logs)
  const char* name;
  // Initialize the network.
  pcclResult_t (*init)(pcclDebugLogger_t logFunction);
  // Return the number of adapters.
  pcclResult_t (*devices)(int* ndev);
  // Get various device properties.
  pcclResult_t (*getProperties)(int dev, pcclNetProperties_v8_t* props);
  // Create a receiving object and provide a handle to connect to it. The
  // handle can be up to PCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged
  // between ranks to create a connection.
  pcclResult_t (*listen)(int dev, void* handle, void** listenComm);
  // Connect to a handle and return a sending comm object for that peer.
  // This call must not block for the connection to be established, and instead
  // should return successfully with sendComm == NULL with the expectation that
  // it will be called again until sendComm != NULL.
  // If *sendDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*connect)(int dev, void* handle, void** sendComm, pcclNetDeviceHandle_v8_t** sendDevComm);
  // Finalize connection establishment after remote peer has called connect.
  // This call must not block for the connection to be established, and instead
  // should return successfully with recvComm == NULL with the expectation that
  // it will be called again until recvComm != NULL.
  // If *recvDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*accept)(void* listenComm, void** recvComm, pcclNetDeviceHandle_v8_t** recvDevComm);
  // Register/Deregister memory. Comm can be either a sendComm or a recvComm.
  // Type is either PCCL_PTR_HOST or PCCL_PTR_HGGC.
  pcclResult_t (*regMr)(void* comm, void* data, size_t size, int type, void** mhandle);
  /* DMA-BUF support */
  pcclResult_t (*regMrDmaBuf)(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle);
  pcclResult_t (*deregMr)(void* comm, void* mhandle);
  // Asynchronous send to a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*isend)(void* sendComm, void* data, int size, int tag, void* mhandle, void** request);
  // Asynchronous recv from a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*irecv)(void* recvComm, int n, void** data, int* sizes, int* tags, void** mhandles, void** request);
  // Perform a flush/fence to make sure all data received with PCCL_PTR_HGGC is
  // visible to the GPU
  pcclResult_t (*iflush)(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request);
  // Test whether a request is complete. If size is not NULL, it returns the
  // number of bytes sent/received.
  pcclResult_t (*test)(void* request, int* done, int* sizes);
  // Close and free send/recv comm objects
  pcclResult_t (*closeSend)(void* sendComm);
  pcclResult_t (*closeRecv)(void* recvComm);
  pcclResult_t (*closeListen)(void* listenComm);

  // Copy the given mhandle to a dptr in a format usable by this plugin's device code
  pcclResult_t (*getDeviceMr)(void* comm, void* mhandle, void** dptr_mhandle);

  // Notify the plugin that a recv has completed by the device
  pcclResult_t (*irecvConsumed)(void* recvComm, int n, void* request);
} pcclNet_v8_t;
#define PCCL_NET_MAX_DEVS_PER_NIC_V9 4

typedef struct {
  int ndevs;
  int devs[PCCL_NET_MAX_DEVS_PER_NIC_V9];
} pcclNetVDeviceProps_v9_t;

typedef struct {
  char* name;                      // Used mostly for logging.
  char* pciPath;                   // Path to the PCI device in /sys.
  uint64_t guid;                   // Unique identifier for the NIC chip. Important for
                                   // cards with multiple PCI functions (Physical or virtual).
  int ptrSupport;                  // [PCCL_PTR_HOST|PCCL_PTR_HGGC|PCCL_PTR_DMABUF]
  int regIsGlobal;                 // regMr is not tied to a particular comm
  int forceFlush;                  // Force a flush on receives
  int speed;                       // Port speed in Mbps.
  int port;                        // Port number.
  float latency;                   // Network latency
  int maxComms;                    // Maximum number of comms we can create
  int maxRecvs;                    // Maximum number of grouped receives.
  pcclNetDeviceType netDeviceType; // Network offload type
  int netDeviceVersion;            // Version number for network offload
  pcclNetVDeviceProps_v9_t vProps;
  size_t maxP2pBytes;              // Max transfer size for point-to-point operations
  size_t maxCollBytes;             // Max transfer size for collective operations
} pcclNetProperties_v9_t;

typedef struct {
  // Name of the network (mainly for logs)
  const char* name;
  // Initialize the network.
  pcclResult_t (*init)(pcclDebugLogger_t logFunction);
  // Return the number of adapters.
  pcclResult_t (*devices)(int* ndev);
  // Get various device properties.
  pcclResult_t (*getProperties)(int dev, pcclNetProperties_v9_t* props);
  // Create a receiving object and provide a handle to connect to it. The
  // handle can be up to PCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged
  // between ranks to create a connection.
  pcclResult_t (*listen)(int dev, void* handle, void** listenComm);
  // Connect to a handle and return a sending comm object for that peer.
  // This call must not block for the connection to be established, and instead
  // should return successfully with sendComm == NULL with the expectation that
  // it will be called again until sendComm != NULL.
  // If *sendDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*connect)(int dev, void* handle, void** sendComm, pcclNetDeviceHandle_v9_t** sendDevComm);
  // Finalize connection establishment after remote peer has called connect.
  // This call must not block for the connection to be established, and instead
  // should return successfully with recvComm == NULL with the expectation that
  // it will be called again until recvComm != NULL.
  // If *recvDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*accept)(void* listenComm, void** recvComm, pcclNetDeviceHandle_v9_t** recvDevComm);
  // Register/Deregister memory. Comm can be either a sendComm or a recvComm.
  // Type is either PCCL_PTR_HOST or PCCL_PTR_HGGC.
  pcclResult_t (*regMr)(void* comm, void* data, size_t size, int type, void** mhandle);
  /* DMA-BUF support */
  pcclResult_t (*regMrDmaBuf)(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle);
  pcclResult_t (*deregMr)(void* comm, void* mhandle);
  // Asynchronous send to a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*isend)(void* sendComm, void* data, size_t size, int tag, void* mhandle, void** request);
  // Asynchronous recv from a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*irecv)(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** request);
  // Perform a flush/fence to make sure all data received with PCCL_PTR_HGGC is
  // visible to the GPU
  pcclResult_t (*iflush)(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request);
  // Test whether a request is complete. If size is not NULL, it returns the
  // number of bytes sent/received.
  pcclResult_t (*test)(void* request, int* done, int* sizes);
  // Close and free send/recv comm objects
  pcclResult_t (*closeSend)(void* sendComm);
  pcclResult_t (*closeRecv)(void* recvComm);
  pcclResult_t (*closeListen)(void* listenComm);

  // Copy the given mhandle to a dptr in a format usable by this plugin's device code
  pcclResult_t (*getDeviceMr)(void* comm, void* mhandle, void** dptr_mhandle);

  // Notify the plugin that a recv has completed by the device
  pcclResult_t (*irecvConsumed)(void* recvComm, int n, void* request);

  // Virtual NIC APIs. makeVDevice will create a virtual NIC given the specified properties, and tell the caller
  // what index this new vNIC exists at
  pcclResult_t (*makeVDevice)(int* d, pcclNetVDeviceProps_v9_t* props);
} pcclNet_v9_t;
#define PCCL_NET_MAX_DEVS_PER_NIC_V10 4

typedef struct {
  int ndevs;
  int devs[PCCL_NET_MAX_DEVS_PER_NIC_V10];
} pcclNetVDeviceProps_v10_t;

#define PCCL_NET_TRAFFIC_CLASS_UNDEF -1

typedef struct {
  // Plugin-specific TC value
  int trafficClass;
} pcclNetCommConfig_v10_t;


typedef struct {
  char* name;                      // Used mostly for logging.
  char* pciPath;                   // Path to the PCI device in /sys.
  uint64_t guid;                   // Unique identifier for the NIC chip. Important for
                                   // cards with multiple PCI functions (Physical or virtual).
  int ptrSupport;                  // [PCCL_PTR_HOST|PCCL_PTR_HGGC|PCCL_PTR_DMABUF]
  int regIsGlobal;                 // regMr is not tied to a particular comm
  int forceFlush;                  // Force a flush on receives
  int speed;                       // Port speed in Mbps.
  int port;                        // Port number.
  float latency;                   // Network latency
  int maxComms;                    // Maximum number of comms we can create
  int maxRecvs;                    // Maximum number of grouped receives.
  pcclNetDeviceType netDeviceType; // Network offload type
  int netDeviceVersion;            // Version number for network offload
  pcclNetVDeviceProps_v10_t vProps;
  size_t maxP2pBytes;              // Max transfer size for point-to-point operations
  size_t maxCollBytes;             // Max transfer size for collective operations
} pcclNetProperties_v10_t;

typedef struct {
  // Name of the network (mainly for logs)
  const char* name;
  // Initialize the network.
  pcclResult_t (*init)(pcclDebugLogger_t logFunction, pcclProfilerCallback_t profFunction);
  // Return the number of adapters.
  pcclResult_t (*devices)(int* ndev);
  // Get various device properties.
  pcclResult_t (*getProperties)(int dev, pcclNetProperties_v10_t* props);
  // Create a receiving object and provide a handle to connect to it. The
  // handle can be up to PCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged
  // between ranks to create a connection.
  pcclResult_t (*listen)(int dev, void* handle, void** listenComm);
  // Connect to a handle and return a sending comm object for that peer.
  // This call must not block for the connection to be established, and instead
  // should return successfully with sendComm == NULL with the expectation that
  // it will be called again until sendComm != NULL.
  // If *sendDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*connect)(int dev, pcclNetCommConfig_v10_t* config, void* handle, void** sendComm,
    pcclNetDeviceHandle_v10_t** sendDevComm);
  // Finalize connection establishment after remote peer has called connect.
  // This call must not block for the connection to be established, and instead
  // should return successfully with recvComm == NULL with the expectation that
  // it will be called again until recvComm != NULL.
  // If *recvDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*accept)(void* listenComm, void** recvComm, pcclNetDeviceHandle_v10_t** recvDevComm);
  // Register/Deregister memory. Comm can be either a sendComm or a recvComm.
  // Type is either PCCL_PTR_HOST or PCCL_PTR_HGGC.
  pcclResult_t (*regMr)(void* comm, void* data, size_t size, int type, void** mhandle);
  /* DMA-BUF support */
  pcclResult_t (*regMrDmaBuf)(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle);
  pcclResult_t (*deregMr)(void* comm, void* mhandle);
  // Asynchronous send to a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*isend)(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* phandle, void** request);
  // Asynchronous recv from a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*irecv)(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
    void** phandles, void** request);
  // Perform a flush/fence to make sure all data received with PCCL_PTR_HGGC is
  // visible to the GPU
  pcclResult_t (*iflush)(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request);
  // Test whether a request is complete. If size is not NULL, it returns the
  // number of bytes sent/received.
  pcclResult_t (*test)(void* request, int* done, int* sizes);
  // Close and free send/recv comm objects
  pcclResult_t (*closeSend)(void* sendComm);
  pcclResult_t (*closeRecv)(void* recvComm);
  pcclResult_t (*closeListen)(void* listenComm);

  // Copy the given mhandle to a dptr in a format usable by this plugin's device code
  pcclResult_t (*getDeviceMr)(void* comm, void* mhandle, void** dptr_mhandle);

  // Notify the plugin that a recv has completed by the device
  pcclResult_t (*irecvConsumed)(void* recvComm, int n, void* request);

  // Virtual NIC APIs. makeVDevice will create a virtual NIC given the specified properties, and tell the caller
  // what index this new vNIC exists at
  pcclResult_t (*makeVDevice)(int* d, pcclNetVDeviceProps_v10_t* props);
} pcclNet_v10_t;

#define PCCL_NET_MAX_DEVS_PER_NIC_V11 4

typedef struct {
  int ndevs;
  int devs[PCCL_NET_MAX_DEVS_PER_NIC_V11];
} pcclNetVDeviceProps_v11_t;

typedef struct {
  // Plugin-specific TC value
  int trafficClass;
} pcclNetCommConfig_v11_t;

typedef struct {
  char* name;                      // Used mostly for logging.
  char* pciPath;                   // Path to the PCI device in /sys.
  uint64_t guid;                   // Unique identifier for the NIC chip. Important for
                                   // cards with multiple PCI functions (Physical or virtual).
  int ptrSupport;                  // [PCCL_PTR_HOST|PCCL_PTR_HGGC|PCCL_PTR_DMABUF]
  int regIsGlobal;                 // regMr is not tied to a particular comm
  int forceFlush;                  // Force a flush on receives
  int speed;                       // Port speed in Mbps.
  int port;                        // Port number.
  float latency;                   // Network latency
  int maxComms;                    // Maximum number of comms we can create
  int maxRecvs;                    // Maximum number of grouped receives.
  pcclNetDeviceType netDeviceType; // Network offload type
  int netDeviceVersion;            // Version number for network offload
  pcclNetVDeviceProps_v11_t vProps;
  size_t maxP2pBytes;              // Max transfer size for point-to-point operations
  size_t maxCollBytes;             // Max transfer size for collective operations
  int maxMultiRequestSize;         // Maximum number of requests supported in a single multi-request.
} pcclNetProperties_v11_t;

#define PCCL_NET_ATTR_UNDEF -1

#define PCCL_NET_ATTR_INIT \
  { \
    {PCCL_NET_ATTR_UNDEF, PCCL_NET_ATTR_UNDEF, PCCL_NET_ATTR_UNDEF, PCCL_NET_ATTR_UNDEF}, /* sendCommAttr */ \
    {PCCL_NET_ATTR_UNDEF, PCCL_NET_ATTR_UNDEF, PCCL_NET_ATTR_UNDEF, PCCL_NET_ATTR_UNDEF}, /* recvCommAttr */ \
    (uint32_t)PCCL_NET_ATTR_UNDEF, /* op */ \
    (uint32_t)PCCL_NET_ATTR_UNDEF, /* algo */ \
    (uint32_t)PCCL_NET_ATTR_UNDEF, /* proto */ \
  }

typedef struct {
  int32_t maxConcurrentPeers;
  int32_t minConcurrentPeers;
  int32_t maxFlowsPerPeer;
  int32_t minFlowsPerPeer;
} pcclNetCommAttr_v11_t;

typedef struct {
  pcclNetCommAttr_v11_t sendCommAttr;
  pcclNetCommAttr_v11_t recvCommAttr;
  uint32_t op;
  uint32_t algo;
  uint32_t proto;
} pcclNetAttr_v11_t;

typedef struct {
  // Name of the network (mainly for logs)
  const char* name;
  // Initialize the network.
  pcclResult_t (*init)(void** ctx, uint64_t commId, pcclNetCommConfig_v11_t* config, pcclDebugLogger_t logFunction,
                       pcclProfilerCallback_t profFunction);
  // Return the number of adapters.
  pcclResult_t (*devices)(int* ndev);
  // Get various device properties.
  pcclResult_t (*getProperties)(int dev, pcclNetProperties_v11_t* props);
  // Create a receiving object and provide a handle to connect to it. The
  // handle can be up to PCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged
  // between ranks to create a connection.
  pcclResult_t (*listen)(void* ctx, int dev, void* handle, void** listenComm);
  // Connect to a handle and return a sending comm object for that peer.
  // This call must not block for the connection to be established, and instead
  // should return successfully with sendComm == NULL with the expectation that
  // it will be called again until sendComm != NULL.
  // If *sendDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*connect)(void* ctx, int dev, void* handle, void** sendComm, pcclNetDeviceHandle_v11_t** sendDevComm);
  // Finalize connection establishment after remote peer has called connect.
  // This call must not block for the connection to be established, and instead
  // should return successfully with recvComm == NULL with the expectation that
  // it will be called again until recvComm != NULL.
  // If *recvDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*accept)(void* listenComm, void** recvComm, pcclNetDeviceHandle_v11_t** recvDevComm);
  // Register/Deregister memory. Comm can be either a sendComm or a recvComm.
  // Type is either PCCL_PTR_HOST or PCCL_PTR_HGGC.
  pcclResult_t (*regMr)(void* comm, void* data, size_t size, int type, void** mhandle);
  /* DMA-BUF support */
  pcclResult_t (*regMrDmaBuf)(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle);
  pcclResult_t (*deregMr)(void* comm, void* mhandle);
  // Asynchronous send to a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*isend)(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* phandle, void** request);
  // Asynchronous recv from a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*irecv)(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** phandles,
                        void** request);
  // Perform a flush/fence to make sure all data received with PCCL_PTR_HGGC is
  // visible to the GPU
  pcclResult_t (*iflush)(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request);
  // Test whether a request is complete. If size is not NULL, it returns the
  // number of bytes sent/received.
  pcclResult_t (*test)(void* request, int* done, int* sizes);
  // Close and free send/recv comm objects
  pcclResult_t (*closeSend)(void* sendComm);
  pcclResult_t (*closeRecv)(void* recvComm);
  pcclResult_t (*closeListen)(void* listenComm);

  // Copy the given mhandle to a dptr in a format usable by this plugin's device code
  pcclResult_t (*getDeviceMr)(void* comm, void* mhandle, void** dptr_mhandle);

  // Notify the plugin that a recv has completed by the device
  pcclResult_t (*irecvConsumed)(void* recvComm, int n, void* request);

  // Virtual NIC APIs. makeVDevice will create a virtual NIC given the specified properties, and tell the caller
  // what index this new vNIC exists at
  pcclResult_t (*makeVDevice)(int* d, pcclNetVDeviceProps_v11_t* props);
  // Finalize the network.
  pcclResult_t (*finalize)(void* ctx);

  pcclResult_t (*setNetAttr)(void* ctx, pcclNetAttr_v11_t* netAttr);
} pcclNet_v11_t;

#define PCCL_NET_MAX_DEVS_PER_NIC_V12 8

typedef struct {
  int ndevs;
  int devs[PCCL_NET_MAX_DEVS_PER_NIC_V12];
} pcclNetVDeviceProps_v12_t;

typedef struct {
  // Plugin-specific TC value
  int trafficClass;
} pcclNetCommConfig_v12_t;

typedef struct {
  char* name;                      // Used mostly for logging.
  char* pciPath;                   // Path to the PCI device in /sys.
  uint64_t guid;                   // Unique identifier for the NIC chip. Important for
                                   // cards with multiple PCI functions (Physical or virtual).
  int ptrSupport;                  // [PCCL_PTR_HOST|PCCL_PTR_HGGC|PCCL_PTR_DMABUF]
  int regIsGlobal;                 // regMr is not tied to a particular comm
  int forceFlush;                  // Force a flush on receives
  int speed;                       // Port speed in Mbps.
  int port;                        // Port number.
  float latency;                   // Network latency
  int maxComms;                    // Maximum number of comms we can create
  int maxRecvs;                    // Maximum number of grouped receives.
  pcclNetDeviceType netDeviceType; // Network offload type
  int netDeviceVersion;            // Version number for network offload
  pcclNetVDeviceProps_v12_t vProps;
  size_t maxP2pBytes;              // Max transfer size for point-to-point operations
  size_t maxCollBytes;             // Max transfer size for collective operations
  int maxMultiRequestSize;         // Maximum number of requests supported in a single multi-request.
  int16_t railId;                  // rail ID associated with the netdev
  int16_t planeId;                 //  plane ID associated with the netdev
} pcclNetProperties_v12_t;

#define PCCL_NET_ID_UNDEF -1

typedef struct {
  int32_t maxConcurrentPeers;
  int32_t minConcurrentPeers;
  int32_t maxFlowsPerPeer;
  int32_t minFlowsPerPeer;
} pcclNetCommAttr_v12_t;

typedef struct {
  pcclNetCommAttr_v12_t sendCommAttr;
  pcclNetCommAttr_v12_t recvCommAttr;
  uint32_t op;
  uint32_t algo;
  uint32_t proto;
} pcclNetAttr_v12_t;

typedef struct {
  // Name of the network (mainly for logs)
  const char* name;
  // Initialize the network.
  pcclResult_t (*init)(void** ctx, uint64_t commId, pcclNetCommConfig_v12_t* config, pcclDebugLogger_t logFunction, pcclProfilerCallback_t profFunction);
  // Return the number of adapters.
  pcclResult_t (*devices)(int* ndev);
  // Get various device properties.
  pcclResult_t (*getProperties)(int dev, pcclNetProperties_v12_t* props);
  // Create a receiving object and provide a handle to connect to it. The
  // handle can be up to PCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged
  // between ranks to create a connection.
  pcclResult_t (*listen)(void* ctx, int dev, void* handle, void** listenComm);
  // Connect to a handle and return a sending comm object for that peer.
  // This call must not block for the connection to be established, and instead
  // should return successfully with sendComm == NULL with the expectation that
  // it will be called again until sendComm != NULL.
  // If *sendDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*connect)(void* ctx, int dev, void* handle, void** sendComm, pcclNetDeviceHandle_v12_t** sendDevComm);
  // Finalize connection establishment after remote peer has called connect.
  // This call must not block for the connection to be established, and instead
  // should return successfully with recvComm == NULL with the expectation that
  // it will be called again until recvComm != NULL.
  // If *recvDevComm points to a valid object, then PCCL is requesting device offload for this connection
  pcclResult_t (*accept)(void* listenComm, void** recvComm, pcclNetDeviceHandle_v12_t** recvDevComm);
  // Register/Deregister memory. Comm can be either a sendComm or a recvComm.
  // Type is either PCCL_PTR_HOST or PCCL_PTR_HGGC.
  pcclResult_t (*regMr)(void* comm, void* data, size_t size, int type, void** mhandle);
  /* DMA-BUF support */
  pcclResult_t (*regMrDmaBuf)(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle);
  pcclResult_t (*deregMr)(void* comm, void* mhandle);
  // Asynchronous send to a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*isend)(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* phandle, void** request);
  // Asynchronous recv from a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  pcclResult_t (*irecv)(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** phandles, void** request);
  // Perform a flush/fence to make sure all data received with PCCL_PTR_HGGC is
  // visible to the GPU
  pcclResult_t (*iflush)(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request);
  // Test whether a request is complete. If size is not NULL, it returns the
  // number of bytes sent/received.
  pcclResult_t (*test)(void* request, int* done, int* sizes);
  // Close and free send/recv comm objects
  pcclResult_t (*closeSend)(void* sendComm);
  pcclResult_t (*closeRecv)(void* recvComm);
  pcclResult_t (*closeListen)(void* listenComm);

  // Copy the given mhandle to a dptr in a format usable by this plugin's device code
  pcclResult_t (*getDeviceMr)(void* comm, void* mhandle, void** dptr_mhandle);

  // Notify the plugin that a recv has completed by the device
  pcclResult_t (*irecvConsumed)(void* recvComm, int n, void* request);

  // Virtual NIC APIs. makeVDevice will create a virtual NIC given the specified properties, and tell the caller
  // what index this new vNIC exists at
  pcclResult_t (*makeVDevice)(int* d, pcclNetVDeviceProps_v12_t* props);
  // Finalize the network.
  pcclResult_t (*finalize)(void* ctx);

  pcclResult_t (*setNetAttr)(void* ctx, pcclNetAttr_v12_t* netAttr);
} pcclNet_v12_t;

typedef pcclNet_v12_t pcclNet_t;
typedef pcclNetProperties_v12_t pcclNetProperties_t;
typedef pcclNetVDeviceProps_v12_t pcclNetVDeviceProps_t;
typedef pcclNetCommConfig_v12_t pcclNetCommConfig_t;
typedef pcclNetAttr_v12_t pcclNetAttr_t;

#define PCCL_NET_MAX_DEVS_PER_NIC PCCL_NET_MAX_DEVS_PER_NIC_V12
#define PCCL_NET_PLUGIN_SYMBOL pcclNetPlugin_v12
#define PCCL_PLUGIN_SYMBOL PCCL_NET_PLUGIN_SYMBOL

#endif // end include guard
