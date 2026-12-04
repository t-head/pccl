/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "alloc.h"
#include "checks.h"
#include "diagnostics_checks.h"
#include "diagnostics_checks_common.h"
#include "nvmlwrap.h"
#include "utils.h"

// *************************************************************************
// PPU model and HGML-visible device count consistency check.
// *************************************************************************
#define RAS_DIAG_PPU_MODEL_NAME_LEN 128
#define RAS_DIAG_PPU_MODEL_UNKNOWN "unknown"

struct rasDiagnosticsPpuModelData {
  int nPpus;
  char model[RAS_DIAG_PPU_MODEL_NAME_LEN];
  int hggcDev;
  int hgmlDev;
  int64_t busId;
};

static ncclResult_t rasDiagnosticsPpuModelFillLocalData(const struct rasDiagnosticsCommSnapshot* comm,
                                                        void* checkData) {
  struct rasDiagnosticsPpuModelData* ppuData = (struct rasDiagnosticsPpuModelData*)checkData;

  int nDev = 0;

  memset(ppuData, 0, sizeof(*ppuData));
  ppuData->hggcDev = comm->hggcDev;
  ppuData->hgmlDev = comm->hgmlDev;
  ppuData->busId = comm->busId;

  // The HGML globals are only available after successful initialization.
  if (pcclHgmlEnsureInitialized() == ncclSuccess) {
    if (pcclHgmlDeviceGetCount(&nDev) == ncclSuccess && nDev > 0) ppuData->nPpus = nDev;
    hgmlDevice_t device;
    ncclResult_t handleResult = ncclInternalError;
    if (comm->hgmlDev >= 0 && comm->hgmlDev < pcclHgmlDeviceCount) {
      handleResult = pcclHgmlDeviceGetHandleByIndex((unsigned int)comm->hgmlDev, &device);
    } else {
      // Non-EIC communicators may retain an invalid index after a transient HGML query failure.
      ppuData->hgmlDev = -1;
      char busId[32];
      if (int64ToBusId(comm->busId, busId) == ncclSuccess) {
        handleResult = pcclHgmlDeviceGetHandleByPciBusId(busId, &device);
        if (handleResult == ncclSuccess) {
          unsigned int hgmlDev;
          if (pcclHgmlDeviceGetIndex(device, &hgmlDev) == ncclSuccess) ppuData->hgmlDev = (int)hgmlDev;
        }
      }
    }
    if (handleResult == ncclSuccess) {
      if (pcclHgmlDeviceGetName(device, ppuData->model, sizeof(ppuData->model)) != ncclSuccess ||
          memchr(ppuData->model, '\0', sizeof(ppuData->model)) == nullptr) {
        memset(ppuData->model, 0, sizeof(ppuData->model));
      }
    }
  }

  if (ppuData->model[0] == '\0') snprintf(ppuData->model, sizeof(ppuData->model), "%s", RAS_DIAG_PPU_MODEL_UNKNOWN);
  ppuData->model[sizeof(ppuData->model) - 1] = '\0';
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsPpuModelCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                struct rasDiagnosticsLocalData* data) {
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(struct rasDiagnosticsPpuModelData),
                                              rasDiagnosticsPpuModelFillLocalData, data));
  return ncclSuccess;
}

static const struct rasDiagnosticsPpuModelData* rasDiagnosticsPpuModelDataFromRecord(const char* record) {
  return (const struct rasDiagnosticsPpuModelData*)(record + sizeof(struct rasDiagnosticsRankHeader));
}

static void rasDiagnosticsPpuCountFormat(int nPpus, char* buf, size_t bufLen) {
  if (nPpus > 0) snprintf(buf, bufLen, "%d", nPpus);
  else snprintf(buf, bufLen, "unavailable");
}

ncclResult_t rasDiagnosticsPpuModelSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  ncclResult_t ret = ncclSuccess;
  char* records = nullptr;
  const size_t recordStride = rasDiagnosticsLocalRecordStride(sizeof(struct rasDiagnosticsPpuModelData));
  int nRecords;

  (void)ctx;

  if (reporter == nullptr || reporter->emit == nullptr) {
    WARN("RAS diagnostics PPU model check received invalid reporter");
    return ncclInternalError;
  }
  if (nData == 0) return ncclSuccess;
  if (data == nullptr) {
    WARN("RAS diagnostics PPU model check received null data with size %d", nData);
    return ncclInternalError;
  }
  if (nData < 0 || nData % (int)recordStride != 0) {
    WARN("RAS diagnostics PPU model check received malformed data size %d", nData);
    return ncclInternalError;
  }

  nRecords = nData / (int)recordStride;
  NCCLCHECK(ncclCalloc(&records, nData));
  memcpy(records, data, nData);
  for (int recordIdx = 0; recordIdx < nRecords; recordIdx++) {
    const struct rasDiagnosticsPpuModelData* ppuData =
      rasDiagnosticsPpuModelDataFromRecord(records + (size_t)recordIdx * recordStride);
    if (memchr(ppuData->model, '\0', sizeof(ppuData->model)) == nullptr) {
      WARN("RAS diagnostics PPU model check received an unterminated model");
      ret = ncclInternalError;
      goto exit;
    }
  }
  qsort(records, nRecords, recordStride, rasDiagnosticsRankHeaderCompare);

  for (int start = 0; start < nRecords;) {
    const char* startRecord = records + start * recordStride;
    const struct rasDiagnosticsRankHeader* startRank = rasDiagnosticsRankHeaderFromRecord(startRecord);
    const struct rasDiagnosticsPpuModelData* startData = rasDiagnosticsPpuModelDataFromRecord(startRecord);
    int expectedRank = startRank->commRank;
    int commNRanks = startRank->commNRanks;
    int expectedNPpus = startData->nPpus;
    int countMismatchRanks[RAS_DIAG_RANK_SET_MAX];
    int modelMismatchRanks[RAS_DIAG_RANK_SET_MAX];
    int nCountMismatchStored = 0, nCountMismatch = 0;
    int nModelMismatchStored = 0, nModelMismatch = 0;
    int firstCountMismatchRecord = -1, firstModelMismatchRecord = -1;
    const char* expectedModel = startData->model;
    int end = start + 1;

    while (end < nRecords) {
      const char* record = records + end * recordStride;
      const struct rasDiagnosticsRankHeader* rank = rasDiagnosticsRankHeaderFromRecord(record);
      const struct rasDiagnosticsPpuModelData* ppuData = rasDiagnosticsPpuModelDataFromRecord(record);

      if (rasDiagnosticsCommIdCompare(&startRank->commId, &rank->commId) != 0) break;
      if (ppuData->nPpus != expectedNPpus) {
        if (nCountMismatch == 0) firstCountMismatchRecord = end;
        if (nCountMismatchStored < RAS_DIAG_RANK_SET_MAX) countMismatchRanks[nCountMismatchStored++] = rank->commRank;
        nCountMismatch++;
      }
      if (strncmp(ppuData->model, expectedModel, RAS_DIAG_PPU_MODEL_NAME_LEN) != 0) {
        if (nModelMismatch == 0) firstModelMismatchRecord = end;
        if (nModelMismatchStored < RAS_DIAG_RANK_SET_MAX) modelMismatchRanks[nModelMismatchStored++] = rank->commRank;
        nModelMismatch++;
      }
      end++;
    }

    if (end - start != commNRanks) {
      NCCLCHECKGOTO(rasDiagnosticsReportIncomplete(reporter, "PPU inventory", startRank, end - start), ret, exit);
    } else if (nCountMismatch == 0 && nModelMismatch == 0) {
      bool countKnown = expectedNPpus > 0;
      bool modelKnown = strncmp(expectedModel, RAS_DIAG_PPU_MODEL_UNKNOWN, RAS_DIAG_PPU_MODEL_NAME_LEN) != 0;
      if (countKnown && modelKnown) {
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_OK,
                                           "PPU inventory: %s, HGML-visible count %d consistent across %d ranks "
                                           "in comm 0x%lx",
                                           expectedModel, expectedNPpus, commNRanks, startRank->commId.commHash),
                      ret, exit);
      } else if (countKnown) {
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                           "PPU inventory: HGML-visible count %d consistent across %d ranks "
                                           "in comm 0x%lx, "
                                           "PPU model unavailable via HGML",
                                           expectedNPpus, commNRanks, startRank->commId.commHash),
                      ret, exit);
      } else if (modelKnown) {
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                           "PPU inventory: %s consistent across %d ranks in comm 0x%lx, "
                                           "PPU count unavailable via HGML",
                                           expectedModel, commNRanks, startRank->commId.commHash),
                      ret, exit);
      } else {
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                           "PPU inventory: unavailable via HGML across %d ranks in comm 0x%lx",
                                           commNRanks, startRank->commId.commHash),
                      ret, exit);
      }
    } else {
      if (nCountMismatch > 0) {
        char rankSet[128];
        char expectedCountText[16];
        rasDiagnosticsPpuCountFormat(expectedNPpus, expectedCountText, sizeof(expectedCountText));
        rasDiagnosticsFormatRankSet(rankSet, sizeof(rankSet), countMismatchRanks, nCountMismatchStored, nCountMismatch);
        NCCLCHECKGOTO(
          rasDiagnosticsReport(
            reporter, RAS_DIAG_TAG_INFO,
            "PPU inventory: HGML-visible count mismatch across %d ranks in comm 0x%lx, "
            "rank(s) %s differ from rank %d (%s)",
            commNRanks, startRank->commId.commHash, rankSet, expectedRank, expectedCountText),
          ret, exit);
      }
      if (nModelMismatch > 0) {
        char rankSet[128];
        rasDiagnosticsFormatRankSet(rankSet, sizeof(rankSet), modelMismatchRanks, nModelMismatchStored, nModelMismatch);
        NCCLCHECKGOTO(
          rasDiagnosticsReport(
            reporter, RAS_DIAG_TAG_INFO,
            "PPU inventory: model mismatch across %d ranks in comm 0x%lx, rank(s) %s differ from rank %d (%s)",
            commNRanks, startRank->commId.commHash, rankSet, expectedRank, expectedModel),
          ret, exit);
      }
    }

    // Device identities provide context for mismatches and unavailable values; they are not compared.
    int nDeviceDetails = 0, nShownDeviceDetails = 0;
    // Reserve one detail per mismatch type; the same record may represent both.
    int nReservedDetails = (firstCountMismatchRecord >= 0) +
                           (firstModelMismatchRecord >= 0 && firstModelMismatchRecord != firstCountMismatchRecord);
    for (int recordIdx = start; recordIdx < end; recordIdx++) {
      const char* record = records + (size_t)recordIdx * recordStride;
      const struct rasDiagnosticsRankHeader* rank = rasDiagnosticsRankHeaderFromRecord(record);
      const struct rasDiagnosticsPpuModelData* ppuData = rasDiagnosticsPpuModelDataFromRecord(record);
      bool unavailable = ppuData->nPpus == 0 ||
                         strncmp(ppuData->model, RAS_DIAG_PPU_MODEL_UNKNOWN, RAS_DIAG_PPU_MODEL_NAME_LEN) == 0;
      bool mismatch = ppuData->nPpus != expectedNPpus ||
                      strncmp(ppuData->model, expectedModel, RAS_DIAG_PPU_MODEL_NAME_LEN) != 0;
      bool showBaseline = recordIdx == start && (nCountMismatch > 0 || nModelMismatch > 0);
      if (!unavailable && !mismatch && !showBaseline) continue;
      nDeviceDetails++;
      if (recordIdx == firstCountMismatchRecord || recordIdx == firstModelMismatchRecord) nReservedDetails--;
      if (nShownDeviceDetails + nReservedDetails >= RAS_DIAG_RANK_SET_MAX) continue;
      nShownDeviceDetails++;

      char busId[32];
      char countText[16];
      NCCLCHECKGOTO(int64ToBusId(ppuData->busId, busId), ret, exit);
      rasDiagnosticsPpuCountFormat(ppuData->nPpus, countText, sizeof(countText));
      NCCLCHECKGOTO(
        rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                             "PPU inventory: comm 0x%llx/0x%llx/0x%llx rank %d: "
                             "HGGC device %d, HGML device %d, PCI %s, model %.*s, HGML-visible count %s",
                             (unsigned long long)rank->commId.commHash, (unsigned long long)rank->commId.hostHash,
                             (unsigned long long)rank->commId.pidHash, rank->commRank, ppuData->hggcDev,
                             ppuData->hgmlDev, busId, RAS_DIAG_PPU_MODEL_NAME_LEN, ppuData->model, countText),
        ret, exit);
    }
    if (nDeviceDetails > nShownDeviceDetails) {
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                        "PPU inventory: %d more device details omitted in comm 0x%lx",
                                        nDeviceDetails - nShownDeviceDetails, startRank->commId.commHash), ret, exit);
    }

    start = end;
  }

exit:
  free(records);
  return ret;
}

// *************************************************************************
// Version consistency checks.
// *************************************************************************
#define RAS_DIAG_DRIVER_VERSION_LEN 128

static const void* rasDiagnosticsVersionDataFromRecord(const char* record) {
  return record + sizeof(struct rasDiagnosticsRankHeader);
}

// format converts a check-specific value to text and returns whether it was collected successfully.
static ncclResult_t rasDiagnosticsVersionSummarize(const struct rasDiagnosticsReporter* reporter, const char* data,
                                                   int nData, const char* checkLabel, size_t dataSize,
                                                   bool (*format)(const void* data, char* buf, size_t bufLen)) {
  ncclResult_t ret = ncclSuccess;
  char* records = nullptr;
  const size_t recordStride = rasDiagnosticsLocalRecordStride(dataSize);
  int nRecords;

  if (reporter == nullptr || reporter->emit == nullptr) {
    WARN("RAS diagnostics %s check received invalid reporter", checkLabel);
    return ncclInternalError;
  }
  if (nData == 0) return ncclSuccess;
  if (data == nullptr) {
    WARN("RAS diagnostics %s check received null data with size %d", checkLabel, nData);
    return ncclInternalError;
  }
  if (nData < 0 || nData % (int)recordStride != 0) {
    WARN("RAS diagnostics %s check received malformed data size %d", checkLabel, nData);
    return ncclInternalError;
  }

  nRecords = nData / (int)recordStride;
  NCCLCHECK(ncclCalloc(&records, nData));
  memcpy(records, data, nData);
  qsort(records, nRecords, recordStride, rasDiagnosticsRankHeaderCompare);

  for (int start = 0; start < nRecords;) {
    const char* startRecord = records + start * recordStride;
    const struct rasDiagnosticsRankHeader* startRank = rasDiagnosticsRankHeaderFromRecord(startRecord);
    const void* expectedVersion = rasDiagnosticsVersionDataFromRecord(startRecord);
    int expectedRank = startRank->commRank;
    int commNRanks = startRank->commNRanks;
    int mismatchRanks[RAS_DIAG_RANK_SET_MAX];
    int nMismatchStored = 0, nMismatch = 0;
    int end = start + 1;

    while (end < nRecords) {
      const char* record = records + end * recordStride;
      const struct rasDiagnosticsRankHeader* rank = rasDiagnosticsRankHeaderFromRecord(record);
      const void* version = rasDiagnosticsVersionDataFromRecord(record);

      if (rasDiagnosticsCommIdCompare(&startRank->commId, &rank->commId) != 0) break;
      // Version PODs are fully initialized, so their byte representation can be compared directly.
      if (memcmp(version, expectedVersion, dataSize) != 0) {
        if (nMismatchStored < RAS_DIAG_RANK_SET_MAX) mismatchRanks[nMismatchStored++] = rank->commRank;
        nMismatch++;
      }
      end++;
    }

    if (end - start != commNRanks) {
      NCCLCHECKGOTO(rasDiagnosticsReportIncomplete(reporter, checkLabel, startRank, end - start), ret, exit);
    } else if (nMismatch == 0) {
      char version[RAS_DIAG_DRIVER_VERSION_LEN];
      if (!format(expectedVersion, version, sizeof(version))) {
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "%s: %s across %d ranks in comm 0x%lx",
                                           checkLabel, version, commNRanks, startRank->commId.commHash),
                      ret, exit);
      } else {
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_OK, "%s: %s consistent across %d ranks in comm 0x%lx",
                                           checkLabel, version, commNRanks, startRank->commId.commHash),
                      ret, exit);
      }
    } else {
      char rankSet[128];
      char version[RAS_DIAG_DRIVER_VERSION_LEN];
      (void)format(expectedVersion, version, sizeof(version));
      rasDiagnosticsFormatRankSet(rankSet, sizeof(rankSet), mismatchRanks, nMismatchStored, nMismatch);
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                         "%s: mismatch across %d ranks in comm 0x%lx, "
                                         "rank(s) %s differ from rank %d (%s)",
                                         checkLabel, commNRanks, startRank->commId.commHash, rankSet, expectedRank,
                                         version),
                    ret, exit);
    }

    start = end;
  }

exit:
  free(records);
  return ret;
}

// HGGC driver API version.
#define RAS_DIAG_HGGC_DRIVER_VERSION_UNKNOWN UINT32_MAX

struct rasDiagnosticsHggcDriverVersionData {
  uint32_t version;
};

static bool rasDiagnosticsHggcDriverVersionFormat(const void* data, char* buf, size_t bufLen) {
  uint32_t version = ((const struct rasDiagnosticsHggcDriverVersionData*)data)->version;
  if (version == RAS_DIAG_HGGC_DRIVER_VERSION_UNKNOWN || version == 0) snprintf(buf, bufLen, "unavailable");
  else snprintf(buf, bufLen, "%u", version);
  return version != RAS_DIAG_HGGC_DRIVER_VERSION_UNKNOWN && version != 0;
}

static ncclResult_t rasDiagnosticsHggcDriverVersionFillLocalData(const struct rasDiagnosticsCommSnapshot* comm,
                                                                 void* checkData) {
  struct rasDiagnosticsHggcDriverVersionData* versionData = (struct rasDiagnosticsHggcDriverVersionData*)checkData;
  int version = 0;

  (void)comm;
  versionData->version = RAS_DIAG_HGGC_DRIVER_VERSION_UNKNOWN;
  if (hggcDriverGetVersion(&version) == hggcSuccess && version > 0) {
    versionData->version = (uint32_t)version;
  }
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsHggcDriverVersionCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                         struct rasDiagnosticsLocalData* data) {
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(struct rasDiagnosticsHggcDriverVersionData),
                                              rasDiagnosticsHggcDriverVersionFillLocalData, data));
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsHggcDriverVersionSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  (void)ctx;
  return rasDiagnosticsVersionSummarize(reporter, data, nData, "HGGC driver API version",
                                        sizeof(struct rasDiagnosticsHggcDriverVersionData),
                                        rasDiagnosticsHggcDriverVersionFormat);
}

// System driver version.
struct rasDiagnosticsSystemDriverVersionData {
  char version[RAS_DIAG_DRIVER_VERSION_LEN];
};

static bool rasDiagnosticsSystemDriverVersionFormat(const void* data, char* buf, size_t bufLen) {
  const struct rasDiagnosticsSystemDriverVersionData* versionData =
    (const struct rasDiagnosticsSystemDriverVersionData*)data;
  if (versionData->version[0] == '\0') snprintf(buf, bufLen, "unavailable via HGML");
  else snprintf(buf, bufLen, "%.*s", RAS_DIAG_DRIVER_VERSION_LEN, versionData->version);
  return versionData->version[0] != '\0';
}

static ncclResult_t rasDiagnosticsSystemDriverVersionFillLocalData(const struct rasDiagnosticsCommSnapshot* comm,
                                                                   void* checkData) {
  struct rasDiagnosticsSystemDriverVersionData* versionData = (struct rasDiagnosticsSystemDriverVersionData*)checkData;

  (void)comm;
  memset(versionData, 0, sizeof(*versionData));
  if (pcclHgmlSystemGetDriverVersion(versionData->version, sizeof(versionData->version)) != ncclSuccess ||
      memchr(versionData->version, '\0', sizeof(versionData->version)) == nullptr)
    memset(versionData, 0, sizeof(*versionData));
  versionData->version[sizeof(versionData->version) - 1] = '\0';
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsSystemDriverVersionCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                           struct rasDiagnosticsLocalData* data) {
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(struct rasDiagnosticsSystemDriverVersionData),
                                              rasDiagnosticsSystemDriverVersionFillLocalData, data));
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsSystemDriverVersionSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  (void)ctx;
  return rasDiagnosticsVersionSummarize(reporter, data, nData, "System driver version",
                                        sizeof(struct rasDiagnosticsSystemDriverVersionData),
                                        rasDiagnosticsSystemDriverVersionFormat);
}

// HGGC runtime API version uses the same single-value records and summary as the driver API check.
static ncclResult_t rasDiagnosticsHggcRuntimeVersionFillLocalData(const struct rasDiagnosticsCommSnapshot* comm,
                                                               void* checkData) {
  struct rasDiagnosticsHggcDriverVersionData* versionData = (struct rasDiagnosticsHggcDriverVersionData*)checkData;
  int version = 0;

  (void)comm;
  versionData->version = RAS_DIAG_HGGC_DRIVER_VERSION_UNKNOWN;
  if (hggcRuntimeGetVersion(&version) == hggcSuccess && version > 0) {
    versionData->version = (uint32_t)version;
  }
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsHggcRuntimeVersionCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                        struct rasDiagnosticsLocalData* data) {
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(struct rasDiagnosticsHggcDriverVersionData),
                                            rasDiagnosticsHggcRuntimeVersionFillLocalData, data));
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsHggcRuntimeVersionSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  (void)ctx;
  return rasDiagnosticsVersionSummarize(reporter, data, nData, "HGGC runtime API version",
                                      sizeof(struct rasDiagnosticsHggcDriverVersionData),
                                      rasDiagnosticsHggcDriverVersionFormat);
}
