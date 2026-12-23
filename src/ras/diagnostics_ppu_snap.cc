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
#include <unistd.h>

#include <exception>
#include <map>
#include <memory>
#include <mutex>

#include "checks.h"
#include "comm.h"
#include "diagnostics_checks.h"
#include "diagnostics_checks_common.h"
#include "utils.h"

namespace {

enum pcclPpuSnapStatus : uint32_t {
  PpuSnapSubmitted,
  PpuSnapUnavailable,
  PpuSnapBusy,
  PpuSnapDuplicate
};

// Only submission status and the reserved directory travel through RAS.
struct pcclPpuSnapData {
  int64_t busId;
  int64_t pid;
  pcclPpuSnapStatus status;
  int32_t device;
  char host[64];
  char summary[384];
  char runDirectory[768];
};

struct pcclPpuSnapTask {
  int64_t busId;
  int device;
  char runDirectory[PATH_MAX + 1];
};

struct pcclPpuSnapBatch {
  int next;
  int count;
  pcclPpuSnapTask tasks[MAX_GPUS_PER_NODE];
};

// The RAS thread queues and consumes one local dump batch at a time.
pcclPpuSnapBatch batch;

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

bool monitorCaptureTriggered(const rasDiagnosticsContext* ctx, int64_t busId, bool mark) {
  if (!ctx->hasCommFilter || ctx->diagSeq == 0) return false;

  // Different ranks can trigger separate diagnostics for the same timeout.
  std::lock_guard<std::recursive_mutex> lock(ncclCommsMutex);
  for (int i = 0; i < nNcclComms; i++) {
    auto& rasComm = ncclComms[i];
    auto* comm = rasComm.comm;
    if (comm == nullptr || !__atomic_load_n(&comm->peerInfoValid, __ATOMIC_ACQUIRE)) continue;
    if (comm->busId != busId || !rasDiagnosticsCommMatchesContext(ctx, comm)) continue;
    if (rasComm.lastPpuSnapIndex >= ctx->diagSeq) return true;
    if (mark) rasComm.lastPpuSnapIndex = ctx->diagSeq;
    break;
  }
  return false;
}

void recordSubmission(const rasDiagnosticsContext* ctx, pcclPpuSnapData& record, const pcclPpuSnapTask& task) {
  monitorCaptureTriggered(ctx, record.busId, /*mark*/true);
  record.status = PpuSnapSubmitted;
  record.device = task.device;
  const size_t len = strlen(task.runDirectory);
  if (len < sizeof(record.runDirectory)) {
    memcpy(record.runDirectory, task.runDirectory, len + 1);
  } else {
    snprintf(record.summary, sizeof(record.summary), "Directory path exceeds report limit");
  }
}

void prepareCapture(const rasDiagnosticsContext* ctx, pcclPpuSnapData& record, char* root, bool busy) {
  if (pcclParamStateMonitorDumpWhenExceptionDisable() != 0) {
    snprintf(record.summary, sizeof(record.summary), "Disabled by PCCL_STATE_MONITOR_DUMP_WHEN_EXCEPTION_DISABLE");
    return;
  }
  if (monitorCaptureTriggered(ctx, record.busId, /*mark*/false)) {
    record.status = PpuSnapDuplicate;
    return;
  }
  if (busy) {
    if (!ctx->hasCommFilter || ctx->diagSeq == 0) {
      record.status = PpuSnapBusy;
      return;
    }
    // Monitor requests can share a pending capture or append another device.
    for (int i = batch.next; i < batch.count; i++) {
      if (batch.tasks[i].busId == record.busId) {
        recordSubmission(ctx, record, batch.tasks[i]);
        return;
      }
    }
  }
  if (batch.count == MAX_GPUS_PER_NODE) {
    record.status = PpuSnapBusy;
    return;
  }
  if (!findDevice(record)) return;

  if (root[0] == '\0') {
    char rootPath[PATH_MAX + 1] = {};
    int rootLength = 0;
    if (createOrFillDumpDir(rootPath, PATH_MAX, "ppu_snap", &rootLength) != ncclSuccess ||
        rootLength <= 0 || rootLength >= PATH_MAX) {
      snprintf(record.summary, sizeof(record.summary), "Cannot create PPU snapshot directory under the RAS dump root");
      return;
    }
    if (realpath(rootPath, root) == nullptr) {
      root[0] = '\0';
      snprintf(record.summary, sizeof(record.summary), "Cannot resolve PPU snapshot directory: %s", strerror(errno));
      return;
    }
  }
  // The driver requires a new absolute directory in an existing parent.
  auto& task = batch.tasks[batch.count];
  const int len = snprintf(task.runDirectory, sizeof(task.runDirectory), "%s/capture-XXXXXX", root);
  if (len < 0 || static_cast<size_t>(len) + sizeof("/capture/snapshot.tgz") > PATH_MAX) {
    snprintf(record.summary, sizeof(record.summary), "PPU snapshot directory path too long");
    return;
  }
  if (mkdtemp(task.runDirectory) == nullptr) {
    snprintf(record.summary, sizeof(record.summary), "Cannot create PPU snapshot directory: %s", strerror(errno));
    return;
  }

  task.busId = record.busId;
  task.device = record.device;
  batch.count++;
  recordSubmission(ctx, record, task);
}

// The driver may fail before creating its own capture.log.
void recordCaptureError(const pcclPpuSnapTask& task, const char* error) {
  WARN_IMPL(false, "PPU%d snapshot failed under %s: %s", task.device, task.runDirectory, error);
  char path[PATH_MAX + sizeof("/error.txt")];
  snprintf(path, sizeof(path), "%s/error.txt", task.runDirectory);
  FILE* file = fopen(path, "w");
  if (file) {
    fprintf(file, "PPU%d: %s\n", task.device, error);
    fclose(file);
  }
}

bool captureDevice(const pcclPpuSnapTask& task) {
  using CaptureDevice = int (*)(int, const char*, char*, size_t);
  std::unique_ptr<void, int (*)(void*)> lib(dlopen("libppu_snap.so", RTLD_NOW | RTLD_LOCAL), dlclose);
  auto capture = lib ? reinterpret_cast<CaptureDevice>(dlsym(lib.get(), "ppu_snap_try_capture_device")) : nullptr;
  if (!capture) {
    const char* reason = dlerror();
    recordCaptureError(task, reason ? reason : "ppu_snap_try_capture_device unavailable");
    return true;
  }

  char directory[PATH_MAX + sizeof("/capture")];
  snprintf(directory, sizeof(directory), "%s/capture", task.runDirectory);
  char error[384] = {};
  const int status = capture(task.device, directory, error, sizeof(error));
  if (status == EBUSY) return false;
  if (status == 0) {
    INFO(NCCL_RAS, "PPU%d snapshot saved to %s/snapshot.tgz", task.device, directory);
  } else {
    error[sizeof(error) - 1] = '\0';
    if (!error[0]) snprintf(error, sizeof(error), "ppu_snap_try_capture_device: %s", strerror(status));
    recordCaptureError(task, error);
  }
  return true;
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

void rasPpuSnapProgress(int64_t now, int64_t* nextWakeup) {
  if (batch.count == 0 || rasCollectivesHead != nullptr) return;

  // Let peer and client responses drain before blocking the RAS thread.
  for (auto* conn = rasConnsHead; conn; conn = conn->next) {
    if (!ncclIntruQueueEmpty(&conn->sendQ)) return;
  }
  for (auto* client = rasClientsHead; client; client = client->next) {
    if (!ncclIntruQueueEmpty(&client->sendQ)) return;
  }

  const auto& task = batch.tasks[batch.next];
  const int64_t start = clockNano();
  if (!captureDevice(task)) return;
  const int64_t elapsed = clockNano() - start;
  if (elapsed > RAS_KEEPALIVE_TIMEOUT_WARN) {
    WARN_IMPL(false, "PPU%d snapshot took %.1f seconds and may cause RAS timeouts. "
                     "Consider increasing PCCL_RAS_TIMEOUT_FACTOR (currently %ld).",
              task.device, static_cast<double>(elapsed) / CLOCK_UNITS_PER_SEC, ncclParamRasTimeoutFactor());
  }

  // Return to poll between devices, even if the capture failed.
  if (++batch.next == batch.count) {
    batch.next = batch.count = 0;
  } else {
    *nextWakeup = now;
  }
}

void rasPpuSnapCancelPending() {
  for (int i = batch.next; i < batch.count; i++)
    recordCaptureError(batch.tasks[i], "RAS terminated before capture");
  batch.next = batch.count = 0;
}

ncclResult_t rasDiagnosticsPpuSnapCollectLocal(const rasDiagnosticsContext* ctx, rasDiagnosticsLocalData* data) {
  if (data == nullptr || ctx == nullptr) return ncclInvalidArgument;
  *data = {};
  if (!ctx->triggerLocalDump) return ncclSuccess;

  // Several communicators can share a device. Capture it once per local dump and keep each rank header.
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(pcclPpuSnapData), fillDeviceIdentity, data));
  if (data->nRecords == 0) return ncclSuccess;
  const bool busy = batch.count != 0;
  char root[PATH_MAX + 1] = {};
  std::map<int64_t, pcclPpuSnapData*> snapshotsByBusId;
  for (int i = 0; i < data->nRecords; i++) {
    char* row = data->records + static_cast<size_t>(i) * data->recordStride;
    auto* record = reinterpret_cast<pcclPpuSnapData*>(row + sizeof(rasDiagnosticsRankHeader));
    try {
      auto& snapshot = snapshotsByBusId[record->busId];
      if (snapshot == nullptr) {
        snapshot = record;
        prepareCapture(ctx, *record, root, busy);
      } else {
        *record = *snapshot;
      }
    } catch (const std::exception& error) {
      // Keep other devices and checks available if preparation fails.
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
    NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "PPU snapshot: no submission records received"));
  }

  const char* statuses[] = {"submitted", "unavailable", "busy", "duplicate request skipped"};
  for (size_t offset = 0; offset < static_cast<size_t>(nData); offset += stride) {
    const auto* rank = rasDiagnosticsRankHeaderFromRecord(data + offset);
    pcclPpuSnapData result;
    memcpy(&result, data + offset + sizeof(*rank), sizeof(result));
    if (result.status > PpuSnapDuplicate) return ncclInternalError;
    result.host[sizeof(result.host) - 1] = '\0';
    result.summary[sizeof(result.summary) - 1] = '\0';
    result.runDirectory[sizeof(result.runDirectory) - 1] = '\0';
    char bdf[32] = "unknown";
    if (result.busId >= 0) NCCLCHECK(int64ToBusId(result.busId, bdf));
    char device[24] = " PPU?";
    if (result.status == PpuSnapDuplicate) device[0] = '\0';
    else if (result.device >= 0) snprintf(device, sizeof(device), " PPU%d", result.device);
    NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                  "PPU snapshot comm 0x%lx rank %d host %s pid %ld BDF %s%s: %s%s%s",
                                  static_cast<unsigned long>(rank->commId.commHash), rank->commRank, result.host,
                                  static_cast<long>(result.pid), bdf, device, statuses[result.status],
                                  result.summary[0] ? " - " : "", result.summary));
    if (result.runDirectory[0] != '\0') {
      NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "PPU snapshot directory on %s: %s",
                                    result.host, result.runDirectory));
    }
  }
  if (ctx->nLegTimeouts > 0) {
    NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                  "PPU snapshot submissions incomplete: %d response leg(s) timed out",
                                  ctx->nLegTimeouts));
  }
  return ncclSuccess;
}
