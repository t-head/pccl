/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2020-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_ALLOC_H_
#define NCCL_ALLOC_H_

#include "pccl_internal.h"
#include "checks.h"
#include "bitops.h"
#include "param.h"
#include "u2mm.h"
#include "drv_extension.h"
#include <hggc.h>
#include "cudawrap.h"
#include "mem_manager.h"

#include "assert.h"
#include <unistd.h>
#include <stdio.h>
#include <sys/mman.h>
#include <iostream>

template<typename T>
constexpr size_t ncclSizeOfT() { return sizeof(T); }
template<>
constexpr size_t ncclSizeOfT<void>() { return 1; }

#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 3, 0)
static inline ncclResult_t ncclHgMemHostAlloc(void** ptr, HGmemGenericAllocationHandle* handlep, size_t size, uint64_t* pPinnedMemUsed) {
  ncclResult_t result = ncclSuccess;
  size_t granularity = 0;
  HGdevice currentDev;
  HGmemAllocationProp prop = {};
  HGmemAccessDesc accessDesc = {};
  HGmemGenericAllocationHandle handle;
  int hggcDev;
  int cpuNumaNodeId = -1;
  HGmemAllocationHandleType type = HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  bool addressReserved = false;
  bool mapped = false;

  HGGCCHECK(hggcGetDevice(&hggcDev));
  HGCHECK(hgDeviceGet(&currentDev, hggcDev));
  HGCHECK(hgDeviceGetAttribute(&cpuNumaNodeId, HG_DEVICE_ATTRIBUTE_HOST_NUMA_ID, currentDev));
  if (cpuNumaNodeId < 0) cpuNumaNodeId = 0;
  prop.location.type = HG_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = type;
  prop.location.id = cpuNumaNodeId;
  HGCHECK(hgMemGetAllocationGranularity(&granularity, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM));
  ALIGN_SIZE(size, granularity);
  HGCHECK(hgMemCreate(&handle, size, &prop, 0));
  HGCHECKGOTO(hgMemAddressReserve((HGdeviceptr*)ptr, size, granularity, 0, 0), result, fail);
  addressReserved = true;
  HGCHECKGOTO(hgMemMap((HGdeviceptr)*ptr, size, 0, handle, 0), result, fail);
  mapped = true;
  accessDesc.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = hggcDev;
  accessDesc.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
  HGCHECKGOTO(hgMemSetAccess((HGdeviceptr)*ptr, size, &accessDesc, 1), result, fail);

  accessDesc.location.type = HG_MEM_LOCATION_TYPE_HOST_NUMA;
  accessDesc.location.id = cpuNumaNodeId;
  accessDesc.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
  HGCHECKGOTO(hgMemSetAccess((HGdeviceptr)*ptr, size, &accessDesc, 1), result, fail);

  if (handlep) *handlep = handle;
  if (result == ncclSuccess && pPinnedMemUsed) *pPinnedMemUsed += size;
  INFO(NCCL_ALLOC, "HGMEM Host Alloc Size %zi pointer %p handle %llx numa %d dev %d granularity %zu", size, *ptr, handle, cpuNumaNodeId, hggcDev, granularity);
ret:
  return result;
fail:
  if (mapped) HGCHECKIGNORE(hgMemUnmap((HGdeviceptr)*ptr, size));
  if (addressReserved) HGCHECKIGNORE(hgMemAddressFree((HGdeviceptr)*ptr, size));
  HGCHECKIGNORE(hgMemRelease(handle));
  goto ret;
}

static inline ncclResult_t ncclHgMemHostFree(void* ptr) {
  if (ptr == NULL) return ncclSuccess;
  ncclResult_t result = ncclSuccess;
  HGmemGenericAllocationHandle handle;
  size_t size = 0;

  HGCHECK(hgMemRetainAllocationHandle(&handle, ptr));
  HGCHECK(hgMemRelease(handle));
  HGCHECK(hgMemGetAddressRange(NULL, &size, (HGdeviceptr)ptr));
  TRACE(NCCL_ALLOC, "HGMEM Host Free Size %zi pointer %p handle %llx", size, ptr, handle);
  HGCHECK(hgMemUnmap((HGdeviceptr)ptr, size));
  HGCHECKGOTO(hgMemRelease(handle), result, fail);
  HGCHECK(hgMemAddressFree((HGdeviceptr)ptr, size));
ret:
  return result;
fail:
  HGCHECKIGNORE(hgMemAddressFree((HGdeviceptr)ptr, size));
  goto ret;
}
#else
static inline ncclResult_t ncclHgMemHostAlloc(void** ptr, void* handlep, size_t size, uint64_t* pPinnedMemUsed) {
  (void)ptr;
  (void)handlep;
  (void)size;
  (void)pPinnedMemUsed;
  ERROR("HGMEM Host is not supported prior to T-Head SAIL SDK 2.3.0");
  return ncclInternalError;
}

static inline ncclResult_t ncclHgMemHostFree(void* ptr) {
  (void)ptr;
  ERROR("HGMEM Host is not supported prior to T-Head SAIL SDK 2.3.0");
  return ncclInternalError;
}
#endif

enum {
  MEM_NORMAL = 0,       // normal ppu mem alloc & free mode.
  MEM_U2MM = 1,         // u2mm mem alloc & free mode.
  MEM_ALIGN_2M = 2,     // u2mm host mem alloc for old rund arch
  MEM_U2MM_DIRECT = 3,  // direct alloc u2mm cuda mem
  MEM_LEGACY = 4        // runtime device allocation; caller initializes memory
};

// use allocFlag to check if we need other memory allocation method like u2mm alloc
template <typename T>
static ncclResult_t ncclHggcHostCallocU2mmDebug(T** ptr, size_t nelem, uint64_t* pPinnedMemUsed, int memMode,
                                             int dev, ncclNet_t* net, const char *filefunc, int line) {
  ncclResult_t result = ncclSuccess;
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));

  if (memMode == MEM_U2MM_DIRECT) {
    ERROR("Unsupported to alloc u2mm direct host memory.");
    result = ncclInternalError;
    goto finish;
  }

  if (memMode == MEM_U2MM) {
    NCCLCHECKGOTO(nccl_u2mm_host_calloc(ptr, nelem, dev, net), result, finish);
    goto finish;
  }

  if (memMode == MEM_ALIGN_2M) {
#define PAGE_SIZE_2M (1 << 21)
    if (posix_memalign((void **)ptr, PAGE_SIZE_2M, ROUNDUP(nelem * sizeof(T), PAGE_SIZE_2M))) {
#undef PAGE_SIZE_2M
      ERROR("Failed to alloc %zu host memory.", nelem * sizeof(T));
      result = ncclInternalError;
      goto finish;
    }
    if (hggcHostRegister(*ptr, nelem * sizeof(T), hggcHostRegisterMapped) != hggcSuccess) {
      ERROR("Failed to register: %p size: %zu.", *ptr, nelem * sizeof(T));
      free(*ptr);
      *ptr = NULL;
      result = ncclInternalError;
      goto finish;
    }
    VERBOSE(NCCL_ALLOC, "Alloc host memory pointer: %p, size: %zu.", *ptr, nelem * sizeof(T));
    memset(*ptr, 0, nelem * sizeof(T));
  } else {
    VERBOSE(NCCL_ALLOC, "hggcHostAlloc(ptr=%p)", *ptr);
    HGGCCHECKGOTO(hggcHostAlloc(ptr, nelem*sizeof(T), hggcHostAllocMapped), result, finish);
    memset(*ptr, 0, nelem*sizeof(T));
    VERBOSE(NCCL_ALLOC, "%s:%d Hggc Host Alloc Size %ld pointer %p", filefunc, line, nelem*ncclSizeOfT<T>(), *ptr);
  }

finish:
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  if (result == ncclSuccess && pPinnedMemUsed) *pPinnedMemUsed += nelem * sizeof(T);
  return result;
}

#define ncclHggcHostCallocU2mm(...) ncclHggcHostCallocU2mmDebug(__VA_ARGS__, __FILENAME__, __LINE__)

template <typename T>
static ncclResult_t ncclHggcHostCallocDebug(T** ptr, size_t nelem, uint64_t* pPinnedMemUsed, const char *filefunc, int line) {
  return ncclHggcHostCallocU2mmDebug(ptr, nelem, pPinnedMemUsed, MEM_NORMAL, 0, nullptr, filefunc, line);
}

#define ncclHggcHostCalloc(...) ncclHggcHostCallocDebug(__VA_ARGS__, __FILENAME__, __LINE__)

// ncclHgMemAllocAddr takes memory handle and size and returns the mapped address pointer
static inline ncclResult_t ncclHgMemAllocAddr(void **ptr, HGmemGenericAllocationHandle *handleIn, size_t size, int* rootDev, size_t* reservationSize = nullptr) {
  ncclResult_t result = ncclSuccess;
  size_t granularityVir = 0;
  size_t granularityPhy = 0;
  size_t sizeAlignedVir = 0;
  size_t sizeAlignedPhy = 0;
  HGmemAllocationProp prop = {};
  HGmemAccessDesc accessDesc = {};
  int hggcDev = -1;
  VERBOSE(NCCL_ALLOC, "pcclHgMemAllocAddr(ptr=%p, handle=%llx, size=%zu)", ptr, *handleIn, size);
  HGGCCHECK(hggcGetDevice(&hggcDev));
  HGCHECK(hgMemGetAllocationPropertiesFromHandle(&prop, *handleIn));
  HGCHECK(hgMemGetAllocationGranularity(&granularityVir, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM));
  HGCHECK(hggcEitInterface::getInstance().wrapHgMemGetAllocationGranularityEx(&granularityPhy, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM));
  ALIGN_SIZE_WITH_RTN(size, granularityPhy, sizeAlignedPhy);
  ALIGN_SIZE_WITH_RTN(size, granularityVir, sizeAlignedVir);
  /* Reserve a virtual address range */
  HGCHECK(hgMemAddressReserve((HGdeviceptr *)ptr, sizeAlignedVir, granularityVir, 0, 0));
  /* Map the virtual address range to the physical allocation */
  HGCHECK(hgMemMap((HGdeviceptr)*ptr, sizeAlignedPhy, 0, *handleIn, 0));
  /* Now allow RW access to the newly mapped memory */
  accessDesc.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = hggcDev;
  accessDesc.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
  HGCHECK(hgMemSetAccess((HGdeviceptr)*ptr, sizeAlignedPhy, &accessDesc, 1));

  if (reservationSize) *reservationSize = sizeAlignedVir;
  VERBOSE(NCCL_ALLOC, "HgMem Map Size %zu pointer %p handle %llx", size, *ptr, *handleIn);
  return result;
}

// Remap an already reserved virtual address range onto a new physical allocation and
// grant RW access to the given device. Used to restore suspended memory in place, so
// the virtual address stays valid for callers holding the pointer.
static inline ncclResult_t ncclHgMemMapAndSetAccess(void *ptr, size_t size, HGmemGenericAllocationHandle handle, int hggcDev, bool* mapped) {
  *mapped = false;
  ncclResult_t result = ncclSuccess;
  size_t granularityPhy = 0;
  size_t sizeAlignedPhy = 0;
  HGdevice currentDev;
  HGmemAllocationProp prop = {};
  HGmemAccessDesc accessDesc = {};

  if (ptr == NULL) return ncclInvalidArgument;
  VERBOSE(NCCL_ALLOC, "pcclHgMemMapAndSetAccess(ptr=%p, size=%zu, handle=%llx, dev=%d)", ptr, size, handle, hggcDev);
  HGCHECK(hgDeviceGet(&currentDev, hggcDev));
  HGCHECK(hgMemGetAllocationPropertiesFromHandle(&prop, handle));
  HGCHECK(hggcEitInterface::getInstance().wrapHgMemGetAllocationGranularityEx(&granularityPhy, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM));
  ALIGN_SIZE_WITH_RTN(size, granularityPhy, sizeAlignedPhy);
  /* Map the existing virtual address range to the physical allocation */
  HGCHECK(hgMemMap((HGdeviceptr)ptr, sizeAlignedPhy, 0, handle, 0));
  *mapped = true;
  /* Now allow RW access to the newly mapped memory */
  accessDesc.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = currentDev;
  accessDesc.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
  HGCHECK(hgMemSetAccess((HGdeviceptr)ptr, sizeAlignedPhy, &accessDesc, 1));

  VERBOSE(NCCL_ALLOC, "HgMem Remap Size %zu sizeAlignedPhy %zu pointer %p handle %llx dev %d", size, sizeAlignedPhy, ptr, handle, hggcDev);
  return result;
}

// Note: pccl's own allocations use a special hggc driver API that keeps physical memory usage
//       as low as possible: VA is aligned to 8MB, while PA is allocated in 2MB chunks.
//       With multiple segments, one 8MB VA range cannot be mapped to several non-contiguous
//       2MB PA chunks. That mapping fails, and the release logic below can't handle it either.
//       User sendbuff/recvbuff passed to register/unregister are assumed to come from the
//       standard hggc allocation APIs. Their PA is also 8MB-aligned, so this case can't happen.
static inline ncclResult_t ncclHgMemFreeAddr(void *ptr, struct ncclMemManager* manager = nullptr,
    int numSegments = 1) {
  if (ptr == NULL) return ncclSuccess;
  ncclResult_t result = ncclSuccess;
  size_t sizeAlignedVir = 0;
  size_t totalSize = 0;
  size_t maxGranularity = 0;
  ncclMemUntrackInfo info = {};
  if (manager) NCCLCHECKGOTO(ncclMemUntrack(manager, ptr, 0, &info), result, fail);

  if (info.memType != ncclMemPersist && info.dynMemState == ncclDynMemStateReleased) {
    sizeAlignedVir = info.reservationSize;
  } else {
    for (int segment = 0; segment < numSegments; segment++) {
      HGmemGenericAllocationHandle handle;
      size_t sizeAlignedPhy = 0;
      size_t granularityVir = 0;
      HGmemAllocationProp prop = {};
      HGCHECKGOTO(hgMemRetainAllocationHandle(&handle, (void*)((char*)ptr + totalSize)), result, fail);
      HGCHECKGOTO(hgMemRelease(handle), result, fail);
      HGCHECKGOTO(hgMemGetAllocationPropertiesFromHandle(&prop, handle), result, fail);
      HGCHECKGOTO(hgMemGetAllocationGranularity(&granularityVir, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM), result, fail);
      HGCHECKGOTO(hgMemGetAddressRange(NULL, &sizeAlignedPhy, (HGdeviceptr)ptr + totalSize), result, fail);
      // Internal PCCL allocations always use numSegments == 1.
      // For IPC registration, a single segment may have different physical and
      // virtual allocation granularities. With multiple segments, each segment's
      // sizeAlignedPhy must be a multiple of granularityVir.
      if (numSegments > 1 && sizeAlignedPhy % granularityVir != 0)  {
        ERROR("Invalid multi-segment mapping: physical segment size %zu is not a multiple of virtual granularity %zu (numSegments=%d)",
              sizeAlignedPhy, granularityVir, numSegments);
        result = ncclInternalError;
        goto fail;
      }
      maxGranularity = std::max(maxGranularity, granularityVir);
      ALIGN_SIZE_WITH_RTN(totalSize + sizeAlignedPhy, maxGranularity, sizeAlignedVir);
      HGCHECKGOTO(hgMemUnmap((HGdeviceptr)ptr + totalSize, sizeAlignedPhy), result, fail);
      totalSize += sizeAlignedPhy;
    }
  }
fail:
  HGCHECK(hgMemAddressFree((HGdeviceptr)ptr, sizeAlignedVir));
  return result;
}

static inline ncclResult_t ncclHgMemAlloc(void **ptr, HGmemGenericAllocationHandle *handlep, HGmemAllocationHandleType type, size_t size,
  uint64_t *pDevMemUsed, size_t *pSizeAlignedPhy, int memMode = MEM_NORMAL,
  struct ncclMemManager* manager = nullptr, ncclMemType_t memType = ncclMemPersist) {
  ncclResult_t result = ncclSuccess;
  size_t granularityVir = 0;
  size_t granularityPhy = 0;
  size_t sizeAlignedVir = 0;
  size_t sizeAlignedPhy = 0;
  HGdevice currentDev;
  HGmemAllocationProp prop = {};
  HGmemAccessDesc accessDesc = {};
  HGmemGenericAllocationHandle handle;
  int hggcDev;
  int flag = 0;
  VERBOSE(NCCL_ALLOC, "pcclHgMemAlloc(ptr=%p, size=%zu)", ptr, size);
  HGGCCHECK(hggcGetDevice(&hggcDev));
  HGCHECK(hgDeviceGet(&currentDev, hggcDev));
  prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
  prop.requestedHandleTypes = type;
  prop.location.id = currentDev;
  // Query device to see if RDMA support is available
  HGCHECK(hgDeviceGetAttribute(&flag, HG_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED, currentDev));
  if (flag) prop.allocFlags.gpuDirectRDMACapable = 1;
  HGCHECK(hgMemGetAllocationGranularity(&granularityVir, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM));
  HGCHECK(hggcEitInterface::getInstance().wrapHgMemGetAllocationGranularityEx(&granularityPhy, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM));
  ALIGN_SIZE_WITH_RTN(size, granularityPhy, sizeAlignedPhy);
  ALIGN_SIZE_WITH_RTN(size, granularityVir, sizeAlignedVir);
  /* Allocate the physical memory on the device */
  HGCHECK(hggcEitInterface::getInstance().wrapHgMemCreateEx(&handle, sizeAlignedPhy, &prop, HG_MEM_CREATE_MINI_GRANULARITY));
  /* Reserve a virtual address range */
  HGCHECK(hgMemAddressReserve((HGdeviceptr *)ptr, sizeAlignedVir, 0, 0, 0));
  /* Map the virtual address range to the physical allocation */
  HGCHECK(hgMemMap((HGdeviceptr)*ptr, sizeAlignedPhy, 0, handle, 0));
  /* Now allow RW access to the newly mapped memory */
  accessDesc.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = currentDev;
  accessDesc.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
  HGCHECK(hgMemSetAccess((HGdeviceptr)*ptr, sizeAlignedPhy, &accessDesc, 1));
  if (handlep) *handlep = handle;
  if (result == ncclSuccess && pDevMemUsed) *pDevMemUsed += sizeAlignedPhy;
  if (pSizeAlignedPhy) *pSizeAlignedPhy = sizeAlignedPhy;
  /* Track allocation in memory manager */
  if (manager != nullptr) {
    NCCLCHECK(ncclMemTrack(manager, *ptr, sizeAlignedPhy, handle, type, memType, sizeAlignedVir));
  }
  VERBOSE(NCCL_ALLOC, "HgMem Alloc Size %zi sizeAlignedPhy %zi sizeAlignedVir %zi pointer %p handle %llx", size, sizeAlignedPhy, sizeAlignedVir, *ptr, handle);
  return result;
}

static inline ncclResult_t ncclHgMemFree(void *ptr, struct ncclMemManager* manager = nullptr,
    int numSegments = 1) {
  if (ptr == NULL) return ncclSuccess;
  ncclResult_t result = ncclSuccess;
  size_t sizeAlignedVir = 0;
  size_t totalSize = 0;
  size_t maxGranularity = 0;
  ncclMemUntrackInfo info = {};
  if (manager) NCCLCHECKGOTO(ncclMemUntrack(manager, ptr, 0, &info), result, fail);

  if (info.memType != ncclMemPersist && info.dynMemState == ncclDynMemStateReleased) {
    sizeAlignedVir = info.reservationSize;
  } else {
    for (int segment = 0; segment < numSegments; segment++) {
      HGmemGenericAllocationHandle handle;
      size_t sizeAlignedPhy = 0;
      size_t granularityVir = 0;
      HGmemAllocationProp prop = {};
      HGCHECKGOTO(hgMemRetainAllocationHandle(&handle, (void*)((char*)ptr + totalSize)), result, fail);
      HGCHECKGOTO(hgMemRelease(handle), result, fail);
      HGCHECKGOTO(hgMemGetAllocationPropertiesFromHandle(&prop, handle), result, fail);
      HGCHECKGOTO(hgMemGetAllocationGranularity(&granularityVir, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM), result, fail);
      HGCHECKGOTO(hgMemGetAddressRange(NULL, &sizeAlignedPhy, (HGdeviceptr)ptr + totalSize), result, fail);
      if (numSegments > 1 && sizeAlignedPhy % granularityVir != 0)  {
        ERROR("Invalid multi-segment mapping: physical segment size %zu is not a multiple of virtual granularity %zu (numSegments=%d)",
              sizeAlignedPhy, granularityVir, numSegments);
        result = ncclInternalError;
        goto fail;
      }
      maxGranularity = std::max(maxGranularity, granularityVir);
      ALIGN_SIZE_WITH_RTN(totalSize + sizeAlignedPhy, maxGranularity, sizeAlignedVir);
      HGCHECKGOTO(hgMemUnmap((HGdeviceptr)ptr + totalSize, sizeAlignedPhy), result, fail);
      HGCHECKGOTO(hgMemRelease(handle), result, fail);
      totalSize += sizeAlignedPhy;
    }
  }
fail:
  HGCHECK(hgMemAddressFree((HGdeviceptr)ptr, sizeAlignedVir));
  return result;
}

#if PCCL_HGGC_VERSION >= PCCL_HGGC_DRIVER_VERSION(2, 3, 0)
static inline ncclResult_t ncclHgMemHostAlloc(void **ptr, size_t size, size_t *pSizeAligned,
                                              HGmemGenericAllocationHandle *pHandle) {
  ncclResult_t result = ncclSuccess;
  size_t granularity = 0;
  size_t sizeAligned = 0;
  HGdevice currentDev;
  HGmemAllocationProp prop = {};
  HGmemAccessDesc accessDesc = {};
  HGmemGenericAllocationHandle handle;
  int hggcDev;
  int cpuNumaNodeId = -1;

  HGGCCHECK(hggcGetDevice(&hggcDev));
  HGCHECK(hgDeviceGet(&currentDev, hggcDev));
  HGCHECK(hgDeviceGetAttribute(&cpuNumaNodeId, HG_DEVICE_ATTRIBUTE_HOST_NUMA_ID, currentDev));
  if (cpuNumaNodeId < 0) cpuNumaNodeId = 0;
  prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = HG_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.location.id = cpuNumaNodeId;
  HGCHECK(hgMemGetAllocationGranularity(&granularity, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM));
  // hgMemCreate only accepts sizes that are a multiple of the granularity.
  sizeAligned = ROUNDUP(size, granularity);
  /* Allocate the physical memory on the host NUMA node */
  HGCHECKGOTO(hgMemCreate(&handle, sizeAligned, &prop, 0), result, fail);
  /* Reserve a virtual address range */
  HGCHECKGOTO(hgMemAddressReserve((HGdeviceptr *)ptr, sizeAligned, granularity, 0, 0), result, fail_create);
  /* Map the virtual address range to the physical allocation */
  HGCHECKGOTO(hgMemMap((HGdeviceptr)*ptr, sizeAligned, 0, handle, 0), result, fail_reserve);
  /* Now allow RW access to the newly mapped memory for the local GPU */
  accessDesc.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = currentDev;
  accessDesc.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
  HGCHECKGOTO(hgMemSetAccess((HGdeviceptr)*ptr, sizeAligned, &accessDesc, 1), result, fail_map);
  /* Now allow RW access to the newly mapped memory from the CPU */
  accessDesc.location.type = HG_MEM_LOCATION_TYPE_HOST_NUMA;
  accessDesc.location.id = cpuNumaNodeId;
  accessDesc.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
  HGCHECKGOTO(hgMemSetAccess((HGdeviceptr)*ptr, sizeAligned, &accessDesc, 1), result, fail_map);
  memset(*ptr, 0, sizeAligned);
  if (pHandle == nullptr) {
    HGCHECK(hgMemRelease(handle));
  }
  if (pSizeAligned != nullptr) *pSizeAligned = sizeAligned;
  if (pHandle != nullptr) *pHandle = handle;
  VERBOSE(NCCL_ALLOC, "HgMem Host Alloc Size %zi sizeAligned %zi pointer %p handle %llx numa %d dev %d", size,
          sizeAligned, *ptr, handle, cpuNumaNodeId, hggcDev);
  return result;

fail_map:
  HGCHECK(hgMemUnmap((HGdeviceptr)*ptr, sizeAligned));
fail_reserve:
  HGCHECK(hgMemAddressFree((HGdeviceptr)*ptr, sizeAligned));
fail_create:
  HGCHECK(hgMemRelease(handle));
fail:
  *ptr = nullptr;
  return result;
}
#else
static inline ncclResult_t ncclHgMemHostAlloc(void **ptr, size_t size, size_t *pSizeAligned,
                                              HGmemGenericAllocationHandle *pHandle) {
  (void)ptr;
  (void)size;
  (void)pSizeAligned;
  (void)pHandle;
  ERROR("HGMEM Host is not supported prior to T-Head SAIL SDK 2.3.0");
  return ncclInternalError;
}
#endif

extern int pcclParamNoMemsetFlag;

template <typename T>
ncclResult_t ncclHggcCallocAsyncDebug(const char *filefunc, int line, T** ptr, size_t nelem, uint64_t* pDevMemUsed, hggcStream_t stream, struct ncclMemManager* manager = nullptr, ncclMemType_t memType = ncclMemPersist) {
  ncclResult_t result = ncclSuccess;
  size_t sizeAligned = nelem * sizeof(T);
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  *ptr = nullptr;
  VERBOSE(NCCL_ALLOC, "pcclHggcCallocAsync(ptr=%p, nelem=%zu, stream=%p)", ptr, nelem, stream);
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  if (ncclCuMemEnable()) {
    NCCLCHECKGOTO(ncclHgMemAlloc((void **)ptr, NULL, ncclHgMemHandleType, nelem*sizeof(T), nullptr, &sizeAligned, MEM_NORMAL, manager, memType), result, finish);
  } else {
    HGGCCHECKGOTO(hggcMalloc(ptr, nelem*sizeof(T)), result, finish);
  }
  if (pcclParamNoMemsetFlag == 0) HGGCCHECKGOTO(hggcMemsetAsync(*ptr, 0, nelem*sizeof(T), stream), result, finish);
finish:
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr) ERROR("Failed to HGGC calloc async %ld bytes", nelem*sizeof(T));
  if (result == ncclSuccess && pDevMemUsed) *pDevMemUsed += sizeAligned;
  VERBOSE(NCCL_ALLOC, "%s:%d Hggc Alloc Size %zi sizeAligned %zi pointer %p", filefunc, line, nelem*sizeof(T), sizeAligned, *ptr);
  return result;
}
#define ncclHggcCallocAsync(...) ncclHggcCallocAsyncDebug(__FILENAME__, __LINE__, __VA_ARGS__)


static ncclResult_t ncclHggcHostFree(void* ptr, int memMode=MEM_NORMAL) {
  ncclResult_t result = ncclSuccess;
  if (ptr == NULL) return result;
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  VERBOSE(NCCL_ALLOC, "Hggc Host Free pointer %p", ptr);
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));

  if (memMode == MEM_U2MM_DIRECT) {
    ERROR("Unsupported to free u2mm direct host memory.");
    result = ncclInternalError;
    goto finish;
  }

  if (memMode == MEM_U2MM) {
    NCCLCHECKGOTO(nccl_u2mm_host_free(ptr), result, finish);
  } else if (memMode == MEM_ALIGN_2M) {
    if (hggcHostUnregister(ptr) != hggcSuccess) {
      ERROR("Failed to hggc host unregister: %p", ptr);
      free(ptr);
      ptr = NULL;
      result = ncclInternalError;
      goto finish;
    }
    free(ptr);
    ptr = NULL;
  } else {
    HGGCCHECKGOTO(hggcFreeHost(ptr), result, finish);
    ptr = NULL;
  }

finish:
  if (result != ncclSuccess) WARN("%s: free %p failed", __func__, ptr);
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  return result;
}

template <typename T>
ncclResult_t ncclCallocDebug(T** ptr, size_t nelem, const char *filefunc, int line) {
  if (nelem > 0) {
    void* p = malloc(nelem*ncclSizeOfT<T>());
    if (p == NULL) {
      WARN("Failed to malloc %ld bytes", nelem*ncclSizeOfT<T>());
      return ncclSystemError;
    }
    //TRACE(NCCL_ALLOC, "%s:%d malloc Size %ld pointer %p", filefunc, line, nelem*ncclSizeOfT<T>(), p);
    memset(p, 0, nelem*ncclSizeOfT<T>());
    *ptr = (T*)p;
  } else {
    *ptr = NULL;
  }
  return ncclSuccess;
}
#define ncclCalloc(...) ncclCallocDebug(__VA_ARGS__, __FILENAME__, __LINE__)

template <typename T>
static ncclResult_t ncclMemset(T* ptr, size_t nelem) {
  void* p = ptr;
  if (p == NULL) {
    ERROR("Failed to memset %ld bytes", nelem*sizeof(T));
    return ncclSystemError;
  }
  memset(p, 0, nelem*sizeof(T));
  return ncclSuccess;
}

template <typename T>
static ncclResult_t ncclFree(T*& ptr) {
  if(ptr != NULL) free(ptr);
  ptr = NULL;
  return ncclSuccess;
}

template <typename T>
static ncclResult_t ncclHggcCallocOrigin(T** ptr, size_t nelem, size_t *sizeAligned, int memMode, struct ncclMemManager* manager = nullptr, ncclMemType_t memType = ncclMemPersist) {
  if (nelem == 0) {
    return ncclSuccess;
  }
  if (memMode == MEM_U2MM || memMode == MEM_U2MM_DIRECT) {
    NCCLCHECK(nccl_u2mm_gpu_calloc(ptr, nelem, memMode == MEM_U2MM_DIRECT));
    if (manager && *ptr) NCCLCHECK(ncclMemTrack(manager, *ptr, nelem*sizeof(T), 0, ncclHgMemHandleType, ncclMemPersist));
    return ncclSuccess;
  }

  VERBOSE(NCCL_ALLOC, "pcclHggcCallocOrigin(ptr=%p, nelem=%zu)", ptr, nelem);
  if (ncclCuMemEnable()) {
    NCCLCHECK(ncclHgMemAlloc((void **)ptr, NULL, ncclHgMemHandleType, nelem*sizeof(T), nullptr, sizeAligned, memMode, manager, memType));
  } else {
    HGGCCHECK(hggcMalloc(ptr, nelem*sizeof(T)));
  }
  if (pcclParamNoMemsetFlag == 0) {
    hggcStream_t stream;
    HGGCCHECK(hggcEitInterface::getInstance().wrapHggcStreamCreateForCopyEngine(&stream));
    HGGCCHECK(hggcMemsetAsync(*ptr, 0, nelem*ncclSizeOfT<T>(), stream));
    HGGCCHECK(hggcStreamSynchronize(stream));
    HGGCCHECK(hggcStreamDestroy(stream));
  }
  return ncclSuccess;
}

template <typename T>
static ncclResult_t ncclRealloc(T** ptr, size_t oldNelem, size_t nelem) {
  if (nelem < oldNelem) return ncclInternalError;
  if (nelem == oldNelem) return ncclSuccess;

  T* oldp = *ptr;
  T* p = (T*)malloc(nelem*sizeof(T));
  if (p == NULL) {
    WARN("Failed to malloc %ld bytes", nelem*sizeof(T));
    return ncclSystemError;
  }
  memcpy(p, oldp, oldNelem*sizeof(T));
  NCCLCHECK(ncclFree(oldp));
  memset(p+oldNelem, 0, (nelem-oldNelem)*sizeof(T));
  *ptr = (T*)p;
  //VERBOSE(NCCL_ALLOC, "Mem Realloc old size %ld, new size %ld pointer %p", oldNelem*sizeof(T), nelem*sizeof(T), *ptr);
  return ncclSuccess;
}

template <typename T>
static ncclResult_t ncclHggcCallocU2mmDebug(const char *filefunc, int line, T** ptr, size_t nelem, uint64_t* pDevMemUsed, int memMode, struct ncclMemManager* manager = nullptr, ncclMemType_t memType = ncclMemPersist) {
  ncclResult_t result = ncclSuccess;
  size_t sizeAligned = nelem * sizeof(T);
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));

  if (memMode == MEM_LEGACY) {
    HGGCCHECKGOTO(hggcMalloc(ptr, nelem*sizeof(T)), result, finish);
  } else {
    // use memMode to specify other kinds of memory alloc
    NCCLCHECKGOTO(ncclHggcCallocOrigin(ptr, nelem, &sizeAligned, memMode, manager, memType), result, finish);
  }

finish:
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  if (result == ncclSuccess && pDevMemUsed) *pDevMemUsed += sizeAligned;
  VERBOSE(NCCL_ALLOC, "%s:%d Hggc Alloc Size %ld pointer %p", filefunc, line, nelem*ncclSizeOfT<T>(), *ptr);
  return result;
}

#define ncclHggcCallocU2mm(...) ncclHggcCallocU2mmDebug(__FILENAME__, __LINE__, __VA_ARGS__)

template <typename T>
static ncclResult_t ncclHggcCallocDebug(const char *filefunc, int line, T** ptr, size_t nelem, uint64_t* pDevMemUsed, struct ncclMemManager* manager = nullptr, ncclMemType_t memType = ncclMemPersist) {
  return ncclHggcCallocU2mmDebug(filefunc, line, ptr, nelem, pDevMemUsed, MEM_NORMAL, manager, memType);
}

#define ncclHggcCalloc(...) ncclHggcCallocDebug(__FILENAME__, __LINE__, __VA_ARGS__)

template <typename T>
static ncclResult_t ncclHggcMemcpy(T* dst, T* src, size_t nelem) {
  ncclResult_t result = ncclSuccess;
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));

  HGGCCHECKGOTO(hggcMemcpy(dst, src, nelem*sizeof(T), hggcMemcpyDefault), result, finish);

finish:
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  return result;
}

template <typename T>
static ncclResult_t ncclHggcMemset(T* ptr, int val, size_t nelem) {
  ncclResult_t result = ncclSuccess;
  hggcStream_t stream;
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  VERBOSE(NCCL_ALLOC, "pcclHggcMemset(ptr=%p, nelem=%zu)", ptr, nelem);
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));

  // use memMode to specify other kinds of memory alloc
  HGGCCHECKGOTO(hggcEitInterface::getInstance().wrapHggcStreamCreateForCopyEngine(&stream), result, finish);
  HGGCCHECKGOTO(hggcMemsetAsync(ptr, val, nelem*ncclSizeOfT<T>(), stream), result, finish);
  HGGCCHECKGOTO(hggcStreamSynchronize(stream), result, finish);
  HGGCCHECKGOTO(hggcStreamDestroy(stream), result, finish);

finish:
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  return result;
}

template <typename T, int needSwitchCaptureMode=1>
ncclResult_t ncclHggcMemcpyAsync(T* dst, T* src, size_t nelem, hggcStream_t stream) {
  ncclResult_t result = ncclSuccess;
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  VERBOSE(NCCL_ALLOC, "pcclHggcMemcpyAsync(dst=%p, src=%p, stream=%p)", dst, src, stream);
  if (needSwitchCaptureMode) HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  HGGCCHECKGOTO(hggcMemcpyAsync(dst, src, nelem*ncclSizeOfT<T>(), hggcMemcpyDefault, stream), result, finish);
finish:
  if (needSwitchCaptureMode) HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  return result;
}

template <typename T, int needSwitchCaptureMode=1>
static ncclResult_t ncclHggcMemsetAsync(T* ptr, int val, size_t nelem, hggcStream_t stream) {
  ncclResult_t result = ncclSuccess;
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  VERBOSE(NCCL_ALLOC, "pcclHggcMemsetAsync(ptr=%p, nelem=%zu, stream=%p)", ptr, nelem, stream);
  if (needSwitchCaptureMode) HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));

  // use memMode to specify other kinds of memory alloc
  HGGCCHECKGOTO(hggcMemsetAsync(ptr, val, nelem*ncclSizeOfT<T>(), stream), result, finish);

finish:
  if (needSwitchCaptureMode) HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  return result;
}

template <typename T>
static ncclResult_t ncclHggcFreeDebug(const char *filefunc, int line, T* ptr, int memMode=MEM_NORMAL,
    struct ncclMemManager* manager = nullptr, int numSegments = 1) {
  if (!ptr) return ncclSuccess;
  ncclResult_t result = ncclSuccess;
  bool untracked = false;
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  VERBOSE(NCCL_ALLOC, "%s:%d Hggc Free pointer %p", filefunc, line, ptr);
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));

  if (memMode == MEM_LEGACY) {
    HGGCCHECKGOTO(hggcFree(ptr), result, finish);
  } else if (memMode == MEM_U2MM) {
    NCCLCHECKGOTO(nccl_u2mm_gpu_free(ptr), result, finish);
  } else {
    if (ncclCuMemEnable()) {
      NCCLCHECKGOTO(ncclHgMemFree((void *)ptr, manager, numSegments), result, finish);
      untracked = true;
    } else {
      if (numSegments > 1) {
        result = ncclUnhandledHggcError;
        goto finish;
      }
      HGGCCHECKGOTO(hggcFree(ptr), result, finish);
    }
  }
  if (manager && memMode != MEM_LEGACY && !untracked)
    NCCLCHECKGOTO(ncclMemUntrack(manager, (void*)ptr, 0), result, finish);
  ptr = NULL;

finish:
  if (result != ncclSuccess) WARN("%s: free %p failed", __func__, ptr);
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  return result;
}

#define ncclHggcFree(...) ncclHggcFreeDebug(__FILENAME__, __LINE__, __VA_ARGS__)

// Allocate memory to be potentially ibv_reg_mr'd. This needs to be
// allocated on separate pages as those pages will be marked DONTFORK
// and if they are shared, that could cause a crash in a child process
static ncclResult_t ncclIbMallocDebug(void** ptr, size_t size, const char *filefunc, int line) {
  size_t page_size = sysconf(_SC_PAGESIZE);
  void* p;
  int size_aligned = ROUNDUP(size, page_size);
  int ret = posix_memalign(&p, page_size, size_aligned);
  if (ret != 0) return ncclSystemError;
  memset(p, 0, size);
  *ptr = p;

  VERBOSE(NCCL_ALLOC, "%s:%d Ib Alloc Size %ld pointer %p", filefunc, line, size, *ptr);
  return ncclSuccess;
}

#define ncclIbMalloc(...) ncclIbMallocDebug(__VA_ARGS__, __FILENAME__, __LINE__)

// hggc hggcGraphRetainUserObject hack
#define HGGC_GRAPH_HACK
#ifdef HGGC_GRAPH_HACK
template <typename T>
static ncclResult_t ncclHggcCallocOriginLegacy(T** ptr, size_t nelem) {
  if (nelem == 0) {
    return ncclSuccess;
  }

  VERBOSE(NCCL_ALLOC, "pcclHggcCallocOriginLegacy(ptr=%p, nelem=%zu)", ptr, nelem);
  HGGCCHECK(hggcMalloc(ptr, nelem*sizeof(T)));

  if (pcclParamNoMemsetFlag == 0) {
    HGGCCHECK(hggcMemset(*ptr, 0, nelem*ncclSizeOfT<T>()));
    HGGCCHECK(hggcStreamSynchronize(0));
  }
  return ncclSuccess;
}

template <typename T>
static ncclResult_t ncclHggcCallocDebugLegacy(T** ptr, size_t nelem, uint64_t* pDevMemUsed, struct ncclMemManager* manager, const char *filefunc, int line) {
  ncclResult_t result = ncclSuccess;
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));

  NCCLCHECKGOTO(ncclHggcCallocOriginLegacy(ptr, nelem), result, finish);

  if (manager && *ptr) NCCLCHECK(ncclMemTrack(manager, *ptr, nelem*sizeof(T), 0, ncclHgMemHandleType, ncclMemPersist, nelem*sizeof(T)));

finish:
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  if (result == ncclSuccess && pDevMemUsed) *pDevMemUsed += nelem * sizeof(T);
  VERBOSE(NCCL_ALLOC, "%s:%d Hggc Alloc Size %ld pointer %p", filefunc, line, nelem*ncclSizeOfT<T>(), *ptr);
  return result;
}

#define ncclHggcCallocLegacy(...) ncclHggcCallocDebugLegacy(__VA_ARGS__, __FILENAME__, __LINE__)

template <typename T>
ncclResult_t ncclHggcCallocAsyncDebugLegacy(T** ptr, size_t nelem, uint64_t* pDevMemUsed, hggcStream_t stream, struct ncclMemManager* manager, const char *filefunc, int line) {
  ncclResult_t result = ncclSuccess;
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  *ptr = nullptr;
  VERBOSE(NCCL_ALLOC, "pcclHggcCallocAsyncLegacy(ptr=%p, nelem=%zu, stream=%p)", ptr, nelem, stream);
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  HGGCCHECKGOTO(hggcMalloc(ptr, nelem*sizeof(T)), result, finish);
  if (pcclParamNoMemsetFlag == 0) HGGCCHECKGOTO(hggcMemsetAsync(*ptr, 0, nelem*sizeof(T), stream), result, finish);
  if (manager && *ptr) NCCLCHECKGOTO(ncclMemTrack(manager, *ptr, nelem*sizeof(T), 0, ncclHgMemHandleType, ncclMemPersist, nelem*sizeof(T)), result, finish);
finish:
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr) ERROR("Failed to HGGC calloc async %ld bytes", nelem*sizeof(T));
  if (result == ncclSuccess && pDevMemUsed) *pDevMemUsed += nelem * sizeof(T);
  INFO(NCCL_ALLOC, "%s:%d Hggc Alloc Size %ld pointer %p", filefunc, line, nelem*sizeof(T), *ptr);
  return result;
}
#define ncclHggcCallocAsyncLegacy(...) ncclHggcCallocAsyncDebugLegacy(__VA_ARGS__, __FILENAME__, __LINE__)

template <typename T>
static ncclResult_t ncclHggcFreeDebugLegacy(const char *filefunc, int line, T* ptr, int memMode = MEM_NORMAL, struct ncclMemManager* manager = nullptr) {
  ncclResult_t result = ncclSuccess;
  hggcStreamCaptureMode mode = hggcStreamCaptureModeRelaxed;
  VERBOSE(NCCL_ALLOC, "%s:%d Hggc Free pointer %p", filefunc, line, ptr);
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));

  if (manager && ptr) NCCLCHECKGOTO(ncclMemUntrack(manager, (void*)ptr, 0, nullptr), result, finish);
  HGGCCHECKGOTO(hggcFree(ptr), result, finish);
  ptr = NULL;

finish:
  if (result != ncclSuccess) WARN("%s: free %p failed", __func__, ptr);
  HGGCCHECK(hggcThreadExchangeStreamCaptureMode(&mode));
  return result;
}

#define ncclHggcFreeLegacy(...) ncclHggcFreeDebugLegacy(__FILENAME__, __LINE__, __VA_ARGS__)

// Walks all physical segments backing a virtual address range, returning
// the base address, total mapped size, segment count, and whether any
// segment is host-resident.
static inline ncclResult_t ncclHgMemGetAddressRange(
    HGdeviceptr userBuff, size_t userBuffSize,
    HGdeviceptr* mappedPtrBase, size_t* totalMappedBufferSize,
    int* numSegments, bool* hasSysmemSegment = nullptr
  ) {
  *totalMappedBufferSize = 0;
  *mappedPtrBase = 0;
  if (numSegments) *numSegments = 0;
  HGdeviceptr userBuffStart = userBuff;
  HGdeviceptr userBuffEnd = userBuffStart + userBuffSize;
  HGdeviceptr mappedPtrEnd = userBuffStart;
  HGdeviceptr baseSend = 0;
  size_t baseSendSize = 0;

  if (hasSysmemSegment != nullptr) {
    *hasSysmemSegment = false;
  }

  while (mappedPtrEnd < userBuffEnd) {
    HGCHECK(hgMemGetAddressRange(&baseSend, &baseSendSize, mappedPtrEnd));

    if (hasSysmemSegment != nullptr && *hasSysmemSegment == false) {
      HGmemGenericAllocationHandle handle;
      HGmemAllocationProp prop;
      HGCHECK(hgMemRetainAllocationHandle(&handle, (void*)mappedPtrEnd));
      HGCHECK(hgMemGetAllocationPropertiesFromHandle(&prop, handle));
      if (prop.location.type == HG_MEM_LOCATION_TYPE_HOST_NUMA) {
        *hasSysmemSegment = true;
      }
      HGCHECK(hgMemRelease(handle));
    }

    if (*totalMappedBufferSize == 0) {
      if (baseSend == 0) {
        *mappedPtrBase = userBuffStart;
      } else {
        *mappedPtrBase = baseSend;
      }
    }
    *totalMappedBufferSize += baseSendSize;
    if (baseSend == 0) {
      mappedPtrEnd = mappedPtrEnd + baseSendSize;
    } else {
      mappedPtrEnd = baseSend + baseSendSize;
    }

    if (numSegments) *numSegments = *numSegments + 1;
  }
  return ncclSuccess;
}

#endif
#undef HGGC_GRAPH_HACK

#endif
