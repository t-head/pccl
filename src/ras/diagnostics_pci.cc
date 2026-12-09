/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "alloc.h"
#include "checks.h"
#include "comm.h"
#include "diagnostics_checks.h"
#include "diagnostics_checks_common.h"
#include "graph/topo.h"
#include "transport.h"
#include "utils.h"

#define RAS_DIAG_PCI_MAX_PPU_NIC_PAIRS 16
#define RAS_DIAG_PCI_BDF_BYTES sizeof("00000000:00:00.0")

enum rasDiagnosticsIommuMode : uint8_t {
  RAS_DIAG_IOMMU_MODE_OFF = 0,
  RAS_DIAG_IOMMU_MODE_PASSTHROUGH = 1,
  RAS_DIAG_IOMMU_MODE_ON = 2,
  RAS_DIAG_IOMMU_MODE_UNAVAILABLE = 3,
};

enum rasDiagnosticsIommuGroupState : uint8_t {
  RAS_DIAG_IOMMU_GROUP_NONE = 0,
  RAS_DIAG_IOMMU_GROUP_AVAILABLE = 1,
  RAS_DIAG_IOMMU_GROUP_UNAVAILABLE = 2,
};

enum rasDiagnosticsPciNetState : uint8_t {
  RAS_DIAG_PCI_NET_UNAVAILABLE = 0,
  RAS_DIAG_PCI_NET_NO_NICS = 1,
  RAS_DIAG_PCI_NET_AVAILABLE = 2,
  RAS_DIAG_PCI_NET_TOPOLOGY_NOT_READY = 3,
};

enum rasDiagnosticsPciFallbackState : uint8_t {
  RAS_DIAG_PCI_FALLBACK_SKIPPED = 0,
  RAS_DIAG_PCI_FALLBACK_COLLECTED = 1,
  RAS_DIAG_PCI_FALLBACK_NO_NICS = 2,
  RAS_DIAG_PCI_FALLBACK_UNAVAILABLE = 3,
  RAS_DIAG_PCI_FALLBACK_TOPOLOGY_NOT_READY = 4,
};

struct rasDiagnosticsIommuGroup {
  rasDiagnosticsIommuGroupState state;
  int32_t id;
};

struct rasDiagnosticsIommuDeviceData {
  char bdf[RAS_DIAG_PCI_BDF_BYTES];
  rasDiagnosticsIommuMode mode;
  struct rasDiagnosticsIommuGroup group;
};

struct rasDiagnosticsIommuPairData {
  struct rasDiagnosticsIommuDeviceData ppu;
  struct rasDiagnosticsIommuDeviceData nic;
};

struct rasDiagnosticsIommuData {
  rasDiagnosticsPciFallbackState fallbackState;
  uint8_t netSelectionIncomplete;
  uint8_t nPairs;
  uint8_t nPairsTruncated;
  struct rasDiagnosticsIommuPairData pairs[RAS_DIAG_PCI_MAX_PPU_NIC_PAIRS];
};

// Own only the physical devices selected by the graph until the registry lock is released.
struct rasDiagnosticsPciSelectedDevice {
  int64_t ppuBusId;
  int dev;
  std::string name;
  std::string pciPath;
};

// Local collection state.
// Virtual network devices expand to one entry per selected proxy-PPU/physical-NIC pair.
struct rasDiagnosticsPciPairSnapshot {
  int64_t ppuBusId;
  char nicBdf[RAS_DIAG_PCI_BDF_BYTES];
};

struct rasDiagnosticsPciCommSnapshot {
  std::vector<rasDiagnosticsPciSelectedDevice> devices;
  struct rasDiagnosticsRankHeader rank;
  rasDiagnosticsPciNetState netState;
  uint8_t netSelectionIncomplete;
  uint8_t nPairs;
  uint8_t nPairsTruncated;
  struct rasDiagnosticsPciPairSnapshot pairs[RAS_DIAG_PCI_MAX_PPU_NIC_PAIRS];
};

static bool rasDiagnosticsPciValidBdf(const char* bdf) {
  size_t domainLen;
  size_t len;

  if (bdf == nullptr) return false;
  len = strnlen(bdf, RAS_DIAG_PCI_BDF_BYTES);
  if (len < 12 || len >= RAS_DIAG_PCI_BDF_BYTES) return false;

  domainLen = len - 8;
  if (domainLen < 4 || domainLen > 8) return false;
  for (size_t i = 0; i < len; i++) {
    if (i == domainLen || i == domainLen + 3) {
      if (bdf[i] != ':') return false;
    } else if (i == domainLen + 6) {
      if (bdf[i] != '.') return false;
    } else if (!isxdigit((unsigned char)bdf[i])) {
      return false;
    }
  }
  return true;
}

static bool rasDiagnosticsPciBdfFromPath(const char* pciPath, char* bdf, size_t bdfLen) {
  char tmp[RAS_DIAG_PCI_BDF_BYTES];
  const char* start;
  const char* end;
  size_t len;

  if (pciPath == nullptr || bdf == nullptr || bdfLen < RAS_DIAG_PCI_BDF_BYTES || pciPath[0] == '\0') return false;

  end = pciPath + strlen(pciPath);
  while (end > pciPath && end[-1] == '/') end--;
  start = end;
  while (start > pciPath && start[-1] != '/') start--;
  len = end - start;
  if (len >= sizeof(tmp)) return false;

  memcpy(tmp, start, len);
  tmp[len] = '\0';
  if (!rasDiagnosticsPciValidBdf(tmp)) return false;

  memcpy(bdf, tmp, len + 1);
  return true;
}

static bool rasDiagnosticsPciDevicePath(const char* bdf, char* path, size_t pathLen) {
  int n;

  if (!rasDiagnosticsPciValidBdf(bdf) || path == nullptr || pathLen == 0) return false;
  n = snprintf(path, pathLen, "/sys/bus/pci/devices/%s", bdf);
  return n >= 0 && (size_t)n < pathLen;
}

static struct rasDiagnosticsIommuGroup rasDiagnosticsPciReadIommuGroup(const char* bdf) {
  struct rasDiagnosticsIommuGroup group = {RAS_DIAG_IOMMU_GROUP_UNAVAILABLE, -1};
  char devicePath[PATH_MAX];
  char target[PATH_MAX];
  const char* start;
  char* end = nullptr;
  int fd;
  long parsed;
  ssize_t n;

  if (!rasDiagnosticsPciDevicePath(bdf, devicePath, sizeof(devicePath))) return group;
  fd = open(devicePath, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0) {
    INFO(NCCL_RAS, "IOMMU: open %s: %s", devicePath, strerror(errno));
    return group;
  }

  errno = 0;
  n = readlinkat(fd, "iommu_group", target, sizeof(target) - 1);
  if (n < 0) {
    if (errno == ENOENT) group.state = RAS_DIAG_IOMMU_GROUP_NONE;
    else INFO(NCCL_RAS, "IOMMU: readlink %s/iommu_group: %s", devicePath, strerror(errno));
    close(fd);
    return group;
  }
  close(fd);
  if ((size_t)n == sizeof(target) - 1) return group;
  target[n] = '\0';
  // The iommu_group symlink ends with the numeric group ID.
  start = target + strlen(target);
  while (start > target && start[-1] != '/') start--;

  errno = 0;
  parsed = strtol(start, &end, 10);
  if (errno != 0 || end == start || *end != '\0' || parsed < 0 || parsed > INT32_MAX) return group;
  group.state = RAS_DIAG_IOMMU_GROUP_AVAILABLE;
  group.id = (int32_t)parsed;
  return group;
}

static rasDiagnosticsIommuMode rasDiagnosticsIommuReadMode(const struct rasDiagnosticsIommuGroup* group) {
  char path[PATH_MAX];
  char type[32];
  char* end;
  int fd;
  int n;
  ssize_t bytesRead;
  ssize_t extra = 0;

  if (group == nullptr || group->state == RAS_DIAG_IOMMU_GROUP_UNAVAILABLE) {
    return RAS_DIAG_IOMMU_MODE_UNAVAILABLE;
  }
  if (group->state == RAS_DIAG_IOMMU_GROUP_NONE) return RAS_DIAG_IOMMU_MODE_OFF;
  n = snprintf(path, sizeof(path), "/sys/kernel/iommu_groups/%d/type", group->id);
  if (n < 0 || (size_t)n >= sizeof(path)) return RAS_DIAG_IOMMU_MODE_UNAVAILABLE;

  fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    INFO(NCCL_RAS, "IOMMU: open %s: %s", path, strerror(errno));
    return RAS_DIAG_IOMMU_MODE_UNAVAILABLE;
  }
  do {
    bytesRead = read(fd, type, sizeof(type) - 1);
  } while (bytesRead < 0 && errno == EINTR);
  if (bytesRead > 0 && type[bytesRead - 1] != '\n') {
    char unused;
    do {
      extra = read(fd, &unused, sizeof(unused));
    } while (extra < 0 && errno == EINTR);
  }
  if (bytesRead < 0 || extra < 0) INFO(NCCL_RAS, "IOMMU: read %s: %s", path, strerror(errno));
  if (close(fd) != 0 || bytesRead <= 0 || extra != 0) return RAS_DIAG_IOMMU_MODE_UNAVAILABLE;
  type[bytesRead] = '\0';

  end = type + strlen(type);
  while (end > type && isspace((unsigned char)end[-1])) end--;
  *end = '\0';

  // The group type is the effective mapping mode for this PCI device.
  if (strcmp(type, "identity") == 0) return RAS_DIAG_IOMMU_MODE_PASSTHROUGH;
  if (strcmp(type, "DMA") == 0 || strcmp(type, "DMA-FQ") == 0) return RAS_DIAG_IOMMU_MODE_ON;
  return RAS_DIAG_IOMMU_MODE_UNAVAILABLE;
}

static const char* rasDiagnosticsIommuModeName(rasDiagnosticsIommuMode mode) {
  switch (mode) {
  case RAS_DIAG_IOMMU_MODE_OFF:
    return "disabled";
  case RAS_DIAG_IOMMU_MODE_PASSTHROUGH:
    return "passthrough";
  case RAS_DIAG_IOMMU_MODE_ON:
    return "enabled (DMA remapping)";
  default:
    return "unavailable";
  }
}

static void rasDiagnosticsPciAddPair(int64_t ppuBusId, const char* name, const char* pciPath,
                                     struct rasDiagnosticsPciCommSnapshot* snapshot) {
  char bdf[RAS_DIAG_PCI_BDF_BYTES] = {};
  char devicePath[PATH_MAX];
  char resolvedPath[PATH_MAX];

  bool bdfFound = false;
  if (name != nullptr && name[0] != '\0' && strchr(name, '/') == nullptr) {
    int n = snprintf(devicePath, sizeof(devicePath), "/sys/class/infiniband/%s/device", name);

    if (n >= 0 && (size_t)n < sizeof(devicePath) && realpath(devicePath, resolvedPath) != nullptr) {
      bdfFound = rasDiagnosticsPciBdfFromPath(resolvedPath, bdf, sizeof(bdf));
    }
  }
  if (!bdfFound) bdfFound = rasDiagnosticsPciBdfFromPath(pciPath, bdf, sizeof(bdf));
  if (!bdfFound) {
    snapshot->netSelectionIncomplete = 1;
    return;
  }
  for (int i = 0; i < snapshot->nPairs; i++) {
    const struct rasDiagnosticsPciPairSnapshot* pair = snapshot->pairs + i;

    if (pair->ppuBusId == ppuBusId && strcmp(pair->nicBdf, bdf) == 0) return;
  }
  if (snapshot->nPairs == RAS_DIAG_PCI_MAX_PPU_NIC_PAIRS) {
    snapshot->nPairsTruncated = 1;
    return;
  }
  snapshot->pairs[snapshot->nPairs].ppuBusId = ppuBusId;
  memcpy(snapshot->pairs[snapshot->nPairs++].nicBdf, bdf, sizeof(bdf));
}

static void rasDiagnosticsPciSelectDevice(int64_t ppuBusId, int dev, const ncclTopoNetPropertiesSnapshot& properties,
                                          struct rasDiagnosticsPciCommSnapshot* snapshot) {
  for (const auto& device : snapshot->devices) {
    if (device.ppuBusId == ppuBusId && device.dev == dev) return;
  }
  snapshot->devices.push_back({ppuBusId, dev, properties.name, properties.pciPath});
}

static void rasDiagnosticsPciAddNetDevice(const struct ncclTopoNetPropertiesSnapshot* properties, int nProperties,
                                          int netDev, int64_t ppuBusId,
                                          struct rasDiagnosticsPciCommSnapshot* snapshot) {
  if (netDev < 0 || netDev >= nProperties || !properties[netDev].propertiesValid) {
    snapshot->netSelectionIncomplete = 1;
    return;
  }
  const struct ncclTopoNetPropertiesSnapshot* device = properties + netDev;

  if (device->vProps.ndevs < 0 || device->vProps.ndevs > NCCL_NET_MAX_DEVS_PER_NIC_V12) {
    snapshot->netSelectionIncomplete = 1;
    return;
  }
  if (device->vProps.ndevs == 0) {
    rasDiagnosticsPciSelectDevice(ppuBusId, netDev, *device, snapshot);
    return;
  }
  for (int member = 0; member < device->vProps.ndevs; member++) {
    int physicalDev = device->vProps.devs[member];

    if (physicalDev < 0 || physicalDev >= nProperties || !properties[physicalDev].propertiesValid) {
      snapshot->netSelectionIncomplete = 1;
      continue;
    }
    rasDiagnosticsPciSelectDevice(ppuBusId, physicalDev, properties[physicalDev], snapshot);
  }
}

// The registry pins the communicator and NET plugin while their data is copied.
static void rasDiagnosticsPciSnapshotNet(ncclComm_t comm, struct rasDiagnosticsPciCommSnapshot* snapshot) {
  static const int graphAlgorithms[] = {NCCL_ALGO_TREE, NCCL_ALGO_RING};
  struct ncclTopoNetPropertiesSnapshot* rawProperties = nullptr;
  int nProperties = 0;

  snapshot->netState = RAS_DIAG_PCI_NET_UNAVAILABLE;
  // PCCL's filtered requests come from the asynchronous monitor.
  ncclResult_t ret = ncclTopoGetNetPropertiesSnapshot(comm, true, &rawProperties, &nProperties);
  if (ret == ncclInProgress) {
    snapshot->netState = RAS_DIAG_PCI_NET_TOPOLOGY_NOT_READY;
    return;
  }
  if (ret != ncclSuccess) {
    snapshot->netSelectionIncomplete = 1;
    return;
  }
  std::unique_ptr<ncclTopoNetPropertiesSnapshot, decltype(&free)> properties(rawProperties, free);
  if (nProperties == 0 || comm->nRanks == 1) {
    snapshot->netState = RAS_DIAG_PCI_NET_NO_NICS;
    return;
  }
  if (comm->topo == nullptr) return;
  // A fully connected ICN graph has no NET endpoints, even if the plugin enumerates NICs.
  if (comm->topo->icnFullyConnected || comm->topo->nodes[NET].count == 0) {
    snapshot->netState = RAS_DIAG_PCI_NET_NO_NICS;
    return;
  }
  if (comm->nChannels <= 0 || comm->nChannels > MAXCHANNELS) return;

  for (int algorithm : graphAlgorithms) {
    struct ncclTopoGraph* graph = comm->graphs + algorithm;

    if (graph->nChannels <= 0) continue;
    if (graph->nChannels > MAXCHANNELS) {
      snapshot->netSelectionIncomplete = 1;
      continue;
    }
    // PCCL indexes channelMap by execution channel, including replicated and shuffled channels.
    for (int channel = 0; channel < comm->nChannels; channel++) {
      int netDev = -1;
      int proxyRank = -1;
      if (graph->channelMap[channel] < 0 || graph->channelMap[channel] >= graph->nChannels ||
          ncclTopoGetNetDev(comm, comm->rank, graph, channel, -1, nullptr, &netDev, &proxyRank) != ncclSuccess ||
          proxyRank < 0 || proxyRank >= comm->nRanks ||
          comm->peerInfo[proxyRank].hostHash != comm->peerInfo[comm->rank].hostHash) {
        snapshot->netSelectionIncomplete = 1;
        continue;
      }

      rasDiagnosticsPciAddNetDevice(properties.get(), nProperties, netDev, comm->peerInfo[proxyRank].busId, snapshot);
    }
  }
  if (snapshot->devices.empty() && !snapshot->netSelectionIncomplete) snapshot->netState = RAS_DIAG_PCI_NET_NO_NICS;
}

static void rasDiagnosticsPciCollectSnapshots(const struct rasDiagnosticsContext* ctx,
                                              std::vector<rasDiagnosticsPciCommSnapshot>& snapshots) {
  std::lock_guard<std::recursive_mutex> lock(ncclCommsMutex);
  for (int i = 0; i < nNcclComms; i++) {
    ncclComm_t comm = ncclComms[i].comm;
    struct rasDiagnosticsCommSnapshot base;

    if (comm == nullptr || !__atomic_load_n(&comm->peerInfoValid, __ATOMIC_ACQUIRE)) continue;
    if (!rasDiagnosticsCommMatchesContext(ctx, comm)) continue;
    rasDiagnosticsCommSnapshotInit(&base, comm);
    snapshots.emplace_back();
    snapshots.back().rank = base.rank;
    rasDiagnosticsPciSnapshotNet(comm, &snapshots.back());
  }
}

struct rasDiagnosticsPciRankSet {
  int ranks[RAS_DIAG_RANK_SET_MAX];
  int nStored;
  int nTotal;
};

static void rasDiagnosticsPciRankSetAdd(struct rasDiagnosticsPciRankSet* rankSet, int rank) {
  if (rankSet->nStored < RAS_DIAG_RANK_SET_MAX) rankSet->ranks[rankSet->nStored++] = rank;
  rankSet->nTotal++;
}

static bool rasDiagnosticsPciStringTerminated(const char* text, size_t len) {
  return text != nullptr && memchr(text, '\0', len) != nullptr;
}

static bool rasDiagnosticsPciBdfPayloadValid(const char* bdf) {
  if (!rasDiagnosticsPciStringTerminated(bdf, RAS_DIAG_PCI_BDF_BYTES)) return false;
  return rasDiagnosticsPciValidBdf(bdf);
}

// *************************************************************************
// IOMMU mode check.
// *************************************************************************

static rasDiagnosticsPciFallbackState rasDiagnosticsPciFallbackStateForSnapshot(
  const struct rasDiagnosticsPciCommSnapshot* snapshot) {
  if (snapshot->netState == RAS_DIAG_PCI_NET_TOPOLOGY_NOT_READY) {
    return RAS_DIAG_PCI_FALLBACK_TOPOLOGY_NOT_READY;
  }
  if (snapshot->netState == RAS_DIAG_PCI_NET_NO_NICS) return RAS_DIAG_PCI_FALLBACK_NO_NICS;
  return snapshot->netState == RAS_DIAG_PCI_NET_AVAILABLE ? RAS_DIAG_PCI_FALLBACK_COLLECTED :
                                                            RAS_DIAG_PCI_FALLBACK_UNAVAILABLE;
}

static void rasDiagnosticsIommuFillDevice(const char* bdf, struct rasDiagnosticsIommuDeviceData* device) {
  memset(device, 0, sizeof(*device));
  snprintf(device->bdf, sizeof(device->bdf), "%s", bdf);
  device->group = rasDiagnosticsPciReadIommuGroup(bdf);
  device->mode = rasDiagnosticsIommuReadMode(&device->group);
}

static ncclResult_t rasDiagnosticsIommuFillRecord(const struct rasDiagnosticsPciCommSnapshot* snapshot,
                                                  struct rasDiagnosticsIommuData* iommuData) {
  memset(iommuData, 0, sizeof(*iommuData));
  iommuData->fallbackState = rasDiagnosticsPciFallbackStateForSnapshot(snapshot);
  if (iommuData->fallbackState != RAS_DIAG_PCI_FALLBACK_COLLECTED) return ncclSuccess;

  iommuData->netSelectionIncomplete = snapshot->netSelectionIncomplete;
  iommuData->nPairs = snapshot->nPairs;
  iommuData->nPairsTruncated = snapshot->nPairsTruncated;
  for (int pairIdx = 0; pairIdx < snapshot->nPairs; pairIdx++) {
    const struct rasDiagnosticsPciPairSnapshot* snapshotPair = snapshot->pairs + pairIdx;
    struct rasDiagnosticsIommuPairData* pair = iommuData->pairs + pairIdx;
    char ppuBdf[RAS_DIAG_PCI_BDF_BYTES];

    NCCLCHECK(int64ToBusId(snapshotPair->ppuBusId, ppuBdf));
    rasDiagnosticsIommuFillDevice(ppuBdf, &pair->ppu);
    rasDiagnosticsIommuFillDevice(snapshotPair->nicBdf, &pair->nic);
    INFO(NCCL_RAS, "IOMMU rank %d PPU %s %s group %d NIC %s %s group %d", snapshot->rank.commRank,
         ppuBdf, rasDiagnosticsIommuModeName(pair->ppu.mode), pair->ppu.group.id, pair->nic.bdf,
         rasDiagnosticsIommuModeName(pair->nic.mode), pair->nic.group.id);
  }
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsIommuCollectLocal(const struct rasDiagnosticsContext* ctx,
                                             struct rasDiagnosticsLocalData* data) try {
  std::vector<rasDiagnosticsPciCommSnapshot> snapshots;
  const size_t recordStride = rasDiagnosticsLocalRecordStride(sizeof(struct rasDiagnosticsIommuData));
  if (data == nullptr) return ncclInternalError;
  memset(data, 0, sizeof(*data));
  if (ctx == nullptr || recordStride > (size_t)INT_MAX) return ncclInternalError;

  rasDiagnosticsPciCollectSnapshots(ctx, snapshots);
  if (snapshots.empty()) return ncclSuccess;
  if (snapshots.size() > (size_t)INT_MAX / recordStride) {
    WARN("RAS diagnostics IOMMU mode check local data too large");
    return ncclInternalError;
  }
  size_t nBytes = snapshots.size() * recordStride;
  char* rawRecords = nullptr;
  NCCLCHECK(ncclCalloc(&rawRecords, nBytes));
  std::unique_ptr<char, decltype(&free)> records(rawRecords, free);
  for (size_t i = 0; i < snapshots.size(); i++) {
    auto& snapshot = snapshots[i];
    // Resolve IB device symlinks and read PCI groups after releasing ncclCommsMutex.
    for (const auto& device : snapshot.devices) {
      rasDiagnosticsPciAddPair(device.ppuBusId, device.name.c_str(), device.pciPath.c_str(), &snapshot);
    }
    if (snapshot.nPairs > 0) snapshot.netState = RAS_DIAG_PCI_NET_AVAILABLE;
    char* record = records.get() + i * recordStride;
    memcpy(record, &snapshot.rank, sizeof(snapshot.rank));
    NCCLCHECK(rasDiagnosticsIommuFillRecord(
      &snapshot, (struct rasDiagnosticsIommuData*)(record + sizeof(struct rasDiagnosticsRankHeader))));
  }

  data->records = records.release();
  data->recordsBytes = (int)nBytes;
  data->recordStride = (int)recordStride;
  data->nRecords = (int)snapshots.size();
  return ncclSuccess;
} catch (const std::bad_alloc&) {
  WARN("RAS IOMMU diagnostics snapshot allocation failed");
  return ncclSystemError;
}

static const struct rasDiagnosticsIommuData* rasDiagnosticsIommuDataFromRecord(const char* record) {
  return (const struct rasDiagnosticsIommuData*)(record + sizeof(struct rasDiagnosticsRankHeader));
}

static bool rasDiagnosticsIommuGroupValid(const struct rasDiagnosticsIommuGroup* group) {
  if (group->state > RAS_DIAG_IOMMU_GROUP_UNAVAILABLE) return false;
  return group->state == RAS_DIAG_IOMMU_GROUP_AVAILABLE ? group->id >= 0 : group->id == -1;
}

static bool rasDiagnosticsIommuDeviceValid(const struct rasDiagnosticsIommuDeviceData* device) {
  if (!rasDiagnosticsPciBdfPayloadValid(device->bdf) || device->mode > RAS_DIAG_IOMMU_MODE_UNAVAILABLE ||
      !rasDiagnosticsIommuGroupValid(&device->group)) {
    return false;
  }
  if (device->group.state == RAS_DIAG_IOMMU_GROUP_NONE) return device->mode == RAS_DIAG_IOMMU_MODE_OFF;
  if (device->group.state == RAS_DIAG_IOMMU_GROUP_UNAVAILABLE) {
    return device->mode == RAS_DIAG_IOMMU_MODE_UNAVAILABLE;
  }
  return device->mode != RAS_DIAG_IOMMU_MODE_OFF;
}

static bool rasDiagnosticsIommuPayloadValid(const struct rasDiagnosticsIommuData* iommuData) {
  if (iommuData == nullptr || iommuData->fallbackState > RAS_DIAG_PCI_FALLBACK_TOPOLOGY_NOT_READY ||
      iommuData->netSelectionIncomplete > 1 || iommuData->nPairs > RAS_DIAG_PCI_MAX_PPU_NIC_PAIRS ||
      iommuData->nPairsTruncated > 1) {
    return false;
  }
  if (iommuData->fallbackState != RAS_DIAG_PCI_FALLBACK_COLLECTED) {
    return iommuData->nPairs == 0 && !iommuData->nPairsTruncated && !iommuData->netSelectionIncomplete;
  }
  if (iommuData->nPairs == 0 || (iommuData->nPairsTruncated && iommuData->nPairs != RAS_DIAG_PCI_MAX_PPU_NIC_PAIRS)) {
    return false;
  }
  for (int i = 0; i < iommuData->nPairs; i++) {
    const struct rasDiagnosticsIommuPairData* pair = iommuData->pairs + i;

    if (!rasDiagnosticsIommuDeviceValid(&pair->ppu) || !rasDiagnosticsIommuDeviceValid(&pair->nic)) return false;
    for (int j = 0; j < i; j++) {
      const struct rasDiagnosticsIommuPairData* previous = iommuData->pairs + j;

      if (strcmp(pair->ppu.bdf, previous->ppu.bdf) == 0 && strcmp(pair->nic.bdf, previous->nic.bdf) == 0) {
        return false;
      }
    }
  }
  return true;
}

struct rasDiagnosticsIommuModeOccurrence {
  int count;
  int firstRank;
  char firstBdf[RAS_DIAG_PCI_BDF_BYTES];
};

struct rasDiagnosticsIommuGroupIssue {
  int count;
  int firstRank;
  char firstNicBdf[RAS_DIAG_PCI_BDF_BYTES];
  int32_t firstPpuGroup;
  int32_t firstNicGroup;
};

struct rasDiagnosticsIommuSummary {
  int nFallback;
  int nUnavailable;
  int nDevices;
  int nPairs;
  int nGroupSkipped;
  int nGroupMatches;
  struct rasDiagnosticsIommuModeOccurrence modes[RAS_DIAG_IOMMU_MODE_UNAVAILABLE + 1];
  struct rasDiagnosticsIommuGroupIssue groupMismatch;
  struct rasDiagnosticsIommuGroupIssue groupUnavailable;
  struct rasDiagnosticsPciRankSet truncated;
  struct rasDiagnosticsPciRankSet incomplete;
};

static void rasDiagnosticsIommuRecordMode(struct rasDiagnosticsIommuSummary* summary, int rank,
                                          const struct rasDiagnosticsIommuDeviceData* device) {
  struct rasDiagnosticsIommuModeOccurrence* occurrence = summary->modes + device->mode;

  if (occurrence->count == 0) {
    occurrence->firstRank = rank;
    snprintf(occurrence->firstBdf, sizeof(occurrence->firstBdf), "%s", device->bdf);
  }
  occurrence->count++;
  summary->nDevices++;
}

static void rasDiagnosticsIommuRecordGroupIssue(struct rasDiagnosticsIommuGroupIssue* issue, int rank,
                                                const char* nicBdf, int32_t ppuGroup, int32_t nicGroup) {
  if (issue->count == 0) {
    issue->firstRank = rank;
    issue->firstPpuGroup = ppuGroup;
    issue->firstNicGroup = nicGroup;
    snprintf(issue->firstNicBdf, sizeof(issue->firstNicBdf), "%s", nicBdf);
  }
  issue->count++;
}

static void rasDiagnosticsIommuInspectRecord(const struct rasDiagnosticsRankHeader* rank,
                                             const struct rasDiagnosticsIommuData* iommuData,
                                             struct rasDiagnosticsIommuSummary* summary) {
  for (int pairIdx = 0; pairIdx < iommuData->nPairs; pairIdx++) {
    const struct rasDiagnosticsIommuPairData* pair = iommuData->pairs + pairIdx;
    const struct rasDiagnosticsIommuGroup* ppuGroup = &pair->ppu.group;
    const struct rasDiagnosticsIommuGroup* nicGroup = &pair->nic.group;
    bool ppuSeen = false;
    bool nicSeen = false;

    for (int previousIdx = 0; previousIdx < pairIdx; previousIdx++) {
      const struct rasDiagnosticsIommuPairData* previous = iommuData->pairs + previousIdx;

      if (strcmp(pair->ppu.bdf, previous->ppu.bdf) == 0) ppuSeen = true;
      if (strcmp(pair->nic.bdf, previous->nic.bdf) == 0) nicSeen = true;
    }
    if (!ppuSeen) rasDiagnosticsIommuRecordMode(summary, rank->commRank, &pair->ppu);
    if (!nicSeen) rasDiagnosticsIommuRecordMode(summary, rank->commRank, &pair->nic);
    summary->nPairs++;
    // Without an active IOMMU group there is no group-isolation relationship to compare.
    if (ppuGroup->state == RAS_DIAG_IOMMU_GROUP_NONE || nicGroup->state == RAS_DIAG_IOMMU_GROUP_NONE) {
      summary->nGroupSkipped++;
      continue;
    }
    if (ppuGroup->state == RAS_DIAG_IOMMU_GROUP_UNAVAILABLE || nicGroup->state == RAS_DIAG_IOMMU_GROUP_UNAVAILABLE) {
      rasDiagnosticsIommuRecordGroupIssue(&summary->groupUnavailable, rank->commRank, pair->nic.bdf, ppuGroup->id,
                                          nicGroup->id);
    } else if (ppuGroup->id != nicGroup->id) {
      rasDiagnosticsIommuRecordGroupIssue(&summary->groupMismatch, rank->commRank, pair->nic.bdf, ppuGroup->id,
                                          nicGroup->id);
    } else {
      summary->nGroupMatches++;
    }
  }
  if (iommuData->nPairsTruncated) rasDiagnosticsPciRankSetAdd(&summary->truncated, rank->commRank);
  if (iommuData->netSelectionIncomplete) rasDiagnosticsPciRankSetAdd(&summary->incomplete, rank->commRank);
}

static ncclResult_t rasDiagnosticsIommuReportMode(const struct rasDiagnosticsReporter* reporter,
                                                  const struct rasDiagnosticsRankHeader* startRank,
                                                  const struct rasDiagnosticsIommuSummary* summary) {
  int knownMode = -1;
  int nKnownModes = 0;
  bool complete = summary->nFallback == startRank->commNRanks && summary->truncated.nTotal == 0 &&
                  summary->incomplete.nTotal == 0 && summary->modes[RAS_DIAG_IOMMU_MODE_UNAVAILABLE].count == 0;

  for (int mode = 0; mode < RAS_DIAG_IOMMU_MODE_UNAVAILABLE; mode++) {
    if (summary->modes[mode].count == 0) continue;
    knownMode = mode;
    nKnownModes++;
  }

  if (nKnownModes == 1 && summary->modes[RAS_DIAG_IOMMU_MODE_UNAVAILABLE].count == 0) {
    const char* tag = complete && knownMode != RAS_DIAG_IOMMU_MODE_ON ? RAS_DIAG_TAG_OK : RAS_DIAG_TAG_INFO;
    return rasDiagnosticsReport(reporter, tag,
                                "IOMMU mode: %s for %d relevant device(s) across %d/%d ranks in comm 0x%lx",
                                rasDiagnosticsIommuModeName((rasDiagnosticsIommuMode)knownMode), summary->nDevices,
                                summary->nFallback, startRank->commNRanks, startRank->commId.commHash);
  }

  const char* result = nKnownModes == 0 ? "unavailable" : nKnownModes == 1 ? "incomplete" : "mismatch";
  NCCLCHECK(rasDiagnosticsReport(
    reporter, RAS_DIAG_TAG_INFO, "IOMMU mode: %s across %d relevant device(s) on %d/%d ranks in comm 0x%lx", result,
    summary->nDevices, summary->nFallback, startRank->commNRanks, startRank->commId.commHash));
  for (int mode = 0; mode <= RAS_DIAG_IOMMU_MODE_UNAVAILABLE; mode++) {
    const struct rasDiagnosticsIommuModeOccurrence* occurrence = summary->modes + mode;

    if (occurrence->count == 0) continue;
    NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                   "IOMMU mode: %s on %d device(s); first rank %d device %s in comm 0x%lx",
                                   rasDiagnosticsIommuModeName((rasDiagnosticsIommuMode)mode), occurrence->count,
                                   occurrence->firstRank, occurrence->firstBdf, startRank->commId.commHash));
  }
  return ncclSuccess;
}

static ncclResult_t rasDiagnosticsIommuReportGroups(const struct rasDiagnosticsReporter* reporter,
                                                    const struct rasDiagnosticsRankHeader* startRank,
                                                    const struct rasDiagnosticsIommuSummary* summary) {
  int nCompared = summary->nGroupMatches + summary->groupMismatch.count;
  bool complete = summary->nFallback == startRank->commNRanks && summary->nGroupSkipped == 0 &&
                  summary->groupUnavailable.count == 0 && summary->truncated.nTotal == 0 &&
                  summary->incomplete.nTotal == 0;

  if (nCompared == 0 && summary->groupUnavailable.count == 0) return ncclSuccess;
  if (summary->groupMismatch.count > 0) {
    NCCLCHECK(rasDiagnosticsReport(
      reporter, RAS_DIAG_TAG_INFO,
      "IOMMU groups: PPU and NIC groups differ on %d pair(s) in comm 0x%lx; first rank %d PPU group %d "
      "NIC %s group %d",
      summary->groupMismatch.count, startRank->commId.commHash, summary->groupMismatch.firstRank,
      summary->groupMismatch.firstPpuGroup, summary->groupMismatch.firstNicBdf, summary->groupMismatch.firstNicGroup));
  } else if (summary->groupUnavailable.count > 0) {
    NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                   "IOMMU groups: comparison unavailable on %d PPU/NIC pair(s) in comm 0x%lx",
                                   summary->groupUnavailable.count, startRank->commId.commHash));
  } else {
    NCCLCHECK(rasDiagnosticsReport(reporter, complete ? RAS_DIAG_TAG_OK : RAS_DIAG_TAG_INFO,
                                   "IOMMU groups: PPU and NIC groups match on %d pair(s) across %d/%d ranks "
                                   "in comm 0x%lx",
                                   summary->nGroupMatches, summary->nFallback, startRank->commNRanks,
                                   startRank->commId.commHash));
  }

  if (summary->groupUnavailable.count > 0) {
    NCCLCHECK(rasDiagnosticsReport(
      reporter, RAS_DIAG_TAG_INFO,
      "IOMMU groups: unavailable on %d pair(s) in comm 0x%lx; first rank %d PPU group %d NIC %s group %d",
      summary->groupUnavailable.count, startRank->commId.commHash, summary->groupUnavailable.firstRank,
      summary->groupUnavailable.firstPpuGroup, summary->groupUnavailable.firstNicBdf,
      summary->groupUnavailable.firstNicGroup));
  }
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsIommuSummarize(const struct rasDiagnosticsContext* ctx,
                                          const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  ncclResult_t ret = ncclSuccess;
  char* records = nullptr;
  const size_t recordStride = rasDiagnosticsLocalRecordStride(sizeof(struct rasDiagnosticsIommuData));
  int nRecords;

  if (reporter == nullptr || reporter->emit == nullptr) {
    WARN("RAS diagnostics IOMMU mode check received invalid reporter");
    return ncclInternalError;
  }
  if (ctx == nullptr || (ctx->hasCommFilter && ctx->commNRanks <= 0)) {
    WARN("RAS diagnostics IOMMU mode check received invalid context");
    return ncclInternalError;
  }
  if (nData == 0) return ncclSuccess;
  if (data == nullptr || nData < 0 || nData % (int)recordStride != 0) {
    WARN("RAS diagnostics IOMMU mode check received malformed data size %d", nData);
    return ncclInternalError;
  }

  nRecords = nData / (int)recordStride;
  NCCLCHECK(ncclCalloc(&records, nData));
  memcpy(records, data, nData);
  qsort(records, nRecords, recordStride, rasDiagnosticsRankHeaderCompare);

  for (int start = 0; start < nRecords;) {
    const char* startRecord = records + (size_t)start * recordStride;
    const struct rasDiagnosticsRankHeader* startRank = rasDiagnosticsRankHeaderFromRecord(startRecord);
    struct rasDiagnosticsIommuSummary summary = {};
    int nTopologyNotReady = 0;
    int previousCommRank = -1;
    int end = start;

    if (ctx->hasCommFilter && (rasDiagnosticsCommIdCompare(&startRank->commId, &ctx->commFilter) != 0 ||
                               startRank->commNRanks != ctx->commNRanks)) {
      WARN("RAS diagnostics IOMMU mode check received records outside the requested communicator");
      ret = ncclInternalError;
      goto exit;
    }

    while (end < nRecords) {
      const char* record = records + (size_t)end * recordStride;
      const struct rasDiagnosticsRankHeader* rank = rasDiagnosticsRankHeaderFromRecord(record);
      const struct rasDiagnosticsIommuData* iommuData;

      if (end > start && rasDiagnosticsCommIdCompare(&startRank->commId, &rank->commId) != 0) break;
      if (rank->commNRanks <= 0 || rank->commRank < 0 || rank->commRank >= rank->commNRanks ||
          rank->commNRanks != startRank->commNRanks || rank->commRank == previousCommRank) {
        WARN("RAS diagnostics IOMMU mode check received malformed rank header");
        ret = ncclInternalError;
        goto exit;
      }
      previousCommRank = rank->commRank;
      iommuData = rasDiagnosticsIommuDataFromRecord(record);
      if (!rasDiagnosticsIommuPayloadValid(iommuData)) {
        WARN("RAS diagnostics IOMMU mode check received malformed payload");
        ret = ncclInternalError;
        goto exit;
      }

      if (iommuData->fallbackState == RAS_DIAG_PCI_FALLBACK_COLLECTED) {
        summary.nFallback++;
        rasDiagnosticsIommuInspectRecord(rank, iommuData, &summary);
      } else if (iommuData->fallbackState == RAS_DIAG_PCI_FALLBACK_UNAVAILABLE) {
        summary.nUnavailable++;
      } else if (iommuData->fallbackState == RAS_DIAG_PCI_FALLBACK_TOPOLOGY_NOT_READY) {
        nTopologyNotReady++;
      }
      end++;
    }

    if (end - start != startRank->commNRanks) {
      NCCLCHECKGOTO(rasDiagnosticsReportIncomplete(reporter, "IOMMU mode", startRank, end - start), ret, exit);
    } else if (summary.nFallback > 0) {
      NCCLCHECKGOTO(rasDiagnosticsIommuReportMode(reporter, startRank, &summary), ret, exit);
      NCCLCHECKGOTO(rasDiagnosticsIommuReportGroups(reporter, startRank, &summary), ret, exit);
    } else if (summary.nUnavailable > 0) {
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                         "IOMMU mode: unavailable on %d/%d ranks in comm 0x%lx", summary.nUnavailable,
                                         startRank->commNRanks, startRank->commId.commHash),
                    ret, exit);
    }
    if (nTopologyNotReady > 0) {
      NCCLCHECKGOTO(rasDiagnosticsReportTopologyNotReady(reporter, "IOMMU mode", startRank, nTopologyNotReady), ret,
                    exit);
    }

    start = end;
  }

exit:
  free(records);
  return ret;
}
