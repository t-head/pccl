/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "checks.h"
#include "comm.h"
#include "diagnostics_checks.h"
#include "diagnostics_checks_common.h"
#include "utils.h"

namespace {

enum pcclPpuSnapStatus : uint32_t {
  PpuSnapComplete,
  PpuSnapUnavailable,
  PpuSnapBusy,
  PpuSnapAlreadyTriggered
};

// Only the status and file locations travel through RAS. The archive stays on the capture host.
struct pcclPpuSnapData {
  int64_t busId;
  int64_t pid;
  pcclPpuSnapStatus status;
  int32_t device;
  char host[64];
  char summary[384];
  char archivePath[768];
};

bool findDevice(pcclPpuSnapData& record) {
  char bdf[32];
  if (record.busId < 0 || int64ToBusId(record.busId, bdf) != ncclSuccess) {
    snprintf(record.summary, sizeof(record.summary), "PCI BDF is unavailable");
    return false;
  }

  char information[128];
  snprintf(information, sizeof(information), "/proc/driver/alixpu/ppus/%s/information", bdf);
  FILE* input = fopen(information, "r");
  if (input == nullptr) {
    snprintf(record.summary, sizeof(record.summary), "Cannot read %s: %s", information, strerror(errno));
    return false;
  }
  char* line = nullptr;
  size_t lineCapacity = 0;
  int minor = -1;
  while (getline(&line, &lineCapacity, input) >= 0) {
    int parsed;
    char extra;
    if (sscanf(line, " Device Minor : %4d %c", &parsed, &extra) != 1) continue;
    minor = parsed;
    break;
  }
  free(line);
  fclose(input);
  if (minor < 1 || minor > 4096) {
    snprintf(record.summary, sizeof(record.summary), "Missing or invalid Device Minor in %s", information);
    return false;
  }

  // Convert the one-based Device Minor to the zero-based debugfs PPU index.
  record.device = minor - 1;
  return true;
}

bool shouldSkipMonitorCapture(const rasDiagnosticsContext* ctx, int64_t busId) {
  if (!ctx->hasCommFilter || ctx->diagSeq == 0) return false;

  // Different ranks can trigger separate diagnostics for the same timeout.
  std::lock_guard<std::recursive_mutex> lock(ncclCommsMutex);
  for (int i = 0; i < nNcclComms; i++) {
    auto& rasComm = ncclComms[i];
    auto* comm = rasComm.comm;
    if (comm == nullptr || !__atomic_load_n(&comm->peerInfoValid, __ATOMIC_ACQUIRE)) continue;
    if (comm->busId != busId || !rasDiagnosticsCommMatchesContext(ctx, comm)) continue;
    if (rasComm.lastPpuSnapIndex >= ctx->diagSeq) return true;
    rasComm.lastPpuSnapIndex = ctx->diagSeq;
    break;
  }
  return false;
}

void captureDevice(const rasDiagnosticsContext* ctx, pcclPpuSnapData& record) {
  if (pcclParamStateMonitorDumpWhenExceptionDisable() != 0) {
    snprintf(record.summary, sizeof(record.summary), "Disabled by PCCL_STATE_MONITOR_DUMP_WHEN_EXCEPTION_DISABLE");
    return;
  }
  if (shouldSkipMonitorCapture(ctx, record.busId)) {
    record.status = PpuSnapAlreadyTriggered;
    return;
  }
  if (!findDevice(record)) return;

  // Resolve the optional driver API only for dump requests.
  using CaptureDevice = int (*)(int, const char*, char*, size_t);
  std::unique_ptr<void, int (*)(void*)> lib(dlopen("libppu_snap.so", RTLD_NOW | RTLD_LOCAL), dlclose);
  auto capture = lib ? reinterpret_cast<CaptureDevice>(dlsym(lib.get(), "ppu_snap_capture_device")) : nullptr;
  if (!capture) {
    const char* error = dlerror();
    snprintf(record.summary, sizeof(record.summary), "%s", error ? error : "ppu_snap_capture_device unavailable");
    return;
  }

  char rootPath[PATH_MAX + 1] = {};
  int rootLength = 0;
  if (createOrFillDumpDir(rootPath, PATH_MAX, "ppu_snap", &rootLength) != ncclSuccess ||
      rootLength <= 0 || rootLength >= PATH_MAX) {
    snprintf(record.summary, sizeof(record.summary), "Cannot create PPU snapshot directory under the RAS dump root");
    return;
  }
  // The driver requires a new absolute directory under an existing parent.
  char absoluteRoot[PATH_MAX + 1];
  if (realpath(rootPath, absoluteRoot) == nullptr) {
    snprintf(record.summary, sizeof(record.summary), "Cannot resolve PPU snapshot directory: %s", strerror(errno));
    return;
  }
  std::string runDirectory = std::string(absoluteRoot) + "/capture-XXXXXX";
  if (mkdtemp(&runDirectory[0]) == nullptr) {
    snprintf(record.summary, sizeof(record.summary), "Cannot create PPU snapshot directory: %s", strerror(errno));
    return;
  }

  const std::string directory = runDirectory + "/capture";
  const std::string archive = directory + "/snapshot.tgz";
  const std::string log = directory + "/capture.log";
  const int status = capture(record.device, directory.c_str(), record.summary, sizeof(record.summary));
  record.summary[sizeof(record.summary) - 1] = '\0';
  struct stat info;
  if (status != 0) {
    if (status == EBUSY) record.status = PpuSnapBusy;
    if (!record.summary[0]) {
      snprintf(record.summary, sizeof(record.summary), "ppu_snap_capture_device: %s", strerror(status));
    }
    // A busy device may leave the parent empty. Preserve any driver output.
    (void)rmdir(runDirectory.c_str());
  } else if (stat(archive.c_str(), &info) != 0) {
    snprintf(record.summary, sizeof(record.summary), "Cannot stat snapshot.tgz: %s", strerror(errno));
  } else if (!S_ISREG(info.st_mode) || info.st_size == 0) {
    snprintf(record.summary, sizeof(record.summary), "Expected a non-empty snapshot.tgz file");
  } else {
    record.status = PpuSnapComplete;
    if (archive.size() < sizeof(record.archivePath)) {
      memcpy(record.archivePath, archive.c_str(), archive.size() + 1);
    } else {
      snprintf(record.summary, sizeof(record.summary), "Archive path exceeds report limit");
    }
  }
  if (stat(log.c_str(), &info) == 0 && S_ISREG(info.st_mode)) {
    size_t used = strlen(record.summary);
    snprintf(record.summary + used, sizeof(record.summary) - used, "%slog: %s", used ? ", " : "", log.c_str());
  }
}

ncclResult_t fillDeviceIdentity(const rasDiagnosticsCommSnapshot* comm, void* checkData) {
  auto* record = static_cast<pcclPpuSnapData*>(checkData);
  record->busId = comm->busId;
  record->pid = getpid();
  record->device = -1;
  record->status = PpuSnapUnavailable;
  (void)getHostName(record->host, sizeof(record->host), '\0');
  return ncclSuccess;
}

} // namespace

ncclResult_t rasDiagnosticsPpuSnapCollectLocal(const rasDiagnosticsContext* ctx, rasDiagnosticsLocalData* data) {
  if (data == nullptr || ctx == nullptr) return ncclInvalidArgument;
  *data = {};
  if (!ctx->triggerLocalDump) return ncclSuccess;

  // Several communicators can share a device. Capture it once per local dump and keep each rank header.
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(pcclPpuSnapData), fillDeviceIdentity, data));
  std::map<int64_t, pcclPpuSnapData*> snapshotsByBusId;
  for (int i = 0; i < data->nRecords; i++) {
    char* row = data->records + static_cast<size_t>(i) * data->recordStride;
    auto* record = reinterpret_cast<pcclPpuSnapData*>(row + sizeof(rasDiagnosticsRankHeader));
    try {
      auto& snapshot = snapshotsByBusId[record->busId];
      if (snapshot == nullptr) {
        snapshot = record;
        captureDevice(ctx, *record);
      } else {
        *record = *snapshot;
      }
    } catch (const std::exception& error) {
      // Keep other devices and checks available if this capture fails.
      record->status = PpuSnapUnavailable;
      snprintf(record->summary, sizeof(record->summary), "%s", error.what());
    }
  }
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsPpuSnapSummarize(const rasDiagnosticsContext* ctx, const rasDiagnosticsReporter* reporter,
                                            const char* data, int nData) {
  if (ctx == nullptr || reporter == nullptr || reporter->emit == nullptr) return ncclInvalidArgument;
  if (!ctx->triggerLocalDump) return ncclSuccess;
  const size_t stride = rasDiagnosticsLocalRecordStride(sizeof(pcclPpuSnapData));
  if (nData < 0 || static_cast<size_t>(nData) % stride != 0 || (nData != 0 && data == nullptr)) {
    return ncclInternalError;
  }
  if (nData == 0) {
    NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "PPU snapshot: no device results received"));
  }

  const char* statuses[] = {"complete", "unavailable", "busy", "capture already triggered"};
  for (size_t offset = 0; offset < static_cast<size_t>(nData); offset += stride) {
    const auto* rank = rasDiagnosticsRankHeaderFromRecord(data + offset);
    pcclPpuSnapData result;
    memcpy(&result, data + offset + sizeof(*rank), sizeof(result));
    if (result.status > PpuSnapAlreadyTriggered) return ncclInternalError;
    result.host[sizeof(result.host) - 1] = '\0';
    result.summary[sizeof(result.summary) - 1] = '\0';
    result.archivePath[sizeof(result.archivePath) - 1] = '\0';
    char bdf[32] = "unknown";
    if (result.busId >= 0) NCCLCHECK(int64ToBusId(result.busId, bdf));
    char device[24] = " PPU?";
    if (result.status == PpuSnapAlreadyTriggered) device[0] = '\0';
    else if (result.device >= 0) snprintf(device, sizeof(device), " PPU%d", result.device);
    NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                  "PPU snapshot comm 0x%lx rank %d host %s pid %ld BDF %s%s: %s%s%s",
                                  static_cast<unsigned long>(rank->commId.commHash), rank->commRank, result.host,
                                  static_cast<long>(result.pid), bdf, device, statuses[result.status],
                                  result.summary[0] ? " - " : "", result.summary));
    if (result.archivePath[0] != '\0') {
      NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "PPU snapshot archive on %s: %s",
                                    result.host, result.archivePath));
    }
  }
  if (ctx->nLegTimeouts > 0) {
    NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                  "PPU snapshot results incomplete: %d response leg(s) timed out", ctx->nLegTimeouts));
  }
  return ncclSuccess;
}
