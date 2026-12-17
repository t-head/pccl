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
#include "cudawrap.h"
#include "diagnostics_checks.h"
#include "diagnostics_checks_common.h"
#include "graph/xml.h"
#include "nvmlwrap.h"

// *************************************************************************
// PPU model and count consistency check.
// *************************************************************************
#define RAS_DIAG_PPU_MODEL_NAME_LEN 128
#define RAS_DIAG_PPU_MODEL_UNKNOWN "unknown"

struct rasDiagnosticsPpuModelData {
  uint8_t nPpus;
  char model[RAS_DIAG_PPU_MODEL_NAME_LEN];
};

static ncclResult_t rasDiagnosticsPpuModelFillLocalData(const struct rasDiagnosticsCommSnapshot* comm,
                                                        void* checkData) {
  struct rasDiagnosticsPpuModelData* ppuData = (struct rasDiagnosticsPpuModelData*)checkData;

  int nDev = 0;

  ppuData->nPpus = 0;
  ppuData->model[0] = '\0';

  if (pcclHgmlDeviceGetCount(&nDev) == ncclSuccess) ppuData->nPpus = (uint8_t)nDev;
  if (comm->hgmlDev >= 0 && comm->hgmlDev < pcclHgmlDeviceCount) {
    hgmlDevice_t device;
    if (pcclHgmlDeviceGetHandleByIndex((unsigned int)comm->hgmlDev, &device) == ncclSuccess) {
      if (pcclHgmlDeviceGetName(device, ppuData->model, sizeof(ppuData->model)) != ncclSuccess) {
        ppuData->model[0] = '\0';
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
    const char* expectedModel = startData->model;
    int end = start + 1;

    while (end < nRecords) {
      const char* record = records + end * recordStride;
      const struct rasDiagnosticsRankHeader* rank = rasDiagnosticsRankHeaderFromRecord(record);
      const struct rasDiagnosticsPpuModelData* ppuData = rasDiagnosticsPpuModelDataFromRecord(record);

      if (rasDiagnosticsCommIdCompare(&startRank->commId, &rank->commId) != 0) break;
      if (ppuData->nPpus != expectedNPpus) {
        if (nCountMismatchStored < RAS_DIAG_RANK_SET_MAX) countMismatchRanks[nCountMismatchStored++] = rank->commRank;
        nCountMismatch++;
      }
      if (strncmp(ppuData->model, expectedModel, RAS_DIAG_PPU_MODEL_NAME_LEN) != 0) {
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
                                           "PPU inventory: HGML-visible count %d and rank device model %s "
                                           "consistent across %d ranks in comm 0x%lx",
                                           expectedNPpus, expectedModel, commNRanks, startRank->commId.commHash),
                      ret, exit);
      } else if (countKnown) {
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                           "PPU inventory: HGML-visible count %d consistent across %d ranks "
                                           "in comm 0x%lx, PPU model unavailable via HGML",
                                           expectedNPpus, commNRanks, startRank->commId.commHash),
                      ret, exit);
      } else if (modelKnown) {
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                           "PPU inventory: rank device model %s consistent across %d ranks "
                                           "in comm 0x%lx, PPU count unavailable via HGML",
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
        rasDiagnosticsFormatRankSet(rankSet, sizeof(rankSet), countMismatchRanks, nCountMismatchStored, nCountMismatch);
        NCCLCHECKGOTO(
          rasDiagnosticsReport(
            reporter, RAS_DIAG_TAG_INFO,
            "PPU inventory: count mismatch across %d ranks in comm 0x%lx, rank(s) %s differ from rank %d (%d)",
            commNRanks, startRank->commId.commHash, rankSet, expectedRank, expectedNPpus),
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
  if (hggcDriverGetVersion(&version) == hggcSuccess) {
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
  if (pcclHgmlSystemGetDriverVersion(versionData->version, sizeof(versionData->version)) != ncclSuccess)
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

static bool rasDiagnosticsHggcRuntimeVersionFormat(const void* data, char* buf, size_t bufLen) {
  uint32_t version = ((const struct rasDiagnosticsHggcDriverVersionData*)data)->version;
  if (version == RAS_DIAG_HGGC_DRIVER_VERSION_UNKNOWN || version == 0) snprintf(buf, bufLen, "unavailable");
  else snprintf(buf, bufLen, "%u.%u", version / 10000, version % 10000 / 100);
  return version != RAS_DIAG_HGGC_DRIVER_VERSION_UNKNOWN && version != 0;
}

static ncclResult_t rasDiagnosticsHggcRuntimeVersionFillLocalData(const struct rasDiagnosticsCommSnapshot* comm,
                                                               void* checkData) {
  struct rasDiagnosticsHggcDriverVersionData* versionData = (struct rasDiagnosticsHggcDriverVersionData*)checkData;
  unsigned int version = 0;

  (void)comm;
  versionData->version = RAS_DIAG_HGGC_DRIVER_VERSION_UNKNOWN;
  // Query the HGGC internal runtime version via EIT.
  if (ncclHggcDriverVersion(&version) == ncclSuccess) {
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
  return rasDiagnosticsVersionSummarize(reporter, data, nData, "HGGC internal runtime version",
                                      sizeof(struct rasDiagnosticsHggcDriverVersionData),
                                      rasDiagnosticsHggcRuntimeVersionFormat);
}

// *************************************************************************
// Per-ICNLink presence, operational state and speed check.
// *************************************************************************
extern int pcclGetFieldIdFromLinkId(int link);

struct rasDiagnosticsIcnData {
  uint8_t nLinks;
  uint8_t nInactive;
  uint32_t minSpeedMBps;
  uint32_t maxSpeedMBps;
};

static ncclResult_t rasDiagnosticsIcnFillLocalData(const struct rasDiagnosticsCommSnapshot* comm, void* checkData) {
  struct rasDiagnosticsIcnData* icnData = (struct rasDiagnosticsIcnData*)checkData;
  hgmlFieldValue_t linkCount = {};
  unsigned int nUnreadable = 0;
  hgmlDevice_t device;

  *icnData = {};

  if (comm->hgmlDev >= 0 && comm->hgmlDev < pcclHgmlDeviceCount &&
      pcclHgmlDeviceGetHandleByIndex((unsigned int)comm->hgmlDev, &device) == ncclSuccess) {
    linkCount.fieldId = HGML_FI_DEV_ICNLINK_LINK_COUNT;
    // Only check links covered by the topology speed field mapping.
    if (pcclHgmlDeviceGetFieldValues(device, 1, &linkCount) == ncclSuccess && linkCount.hgmlReturn == HGML_SUCCESS)
      icnData->nLinks = (uint8_t)std::min<unsigned int>(linkCount.value.uiVal, MAX_ICNLINK_SUBS);

    for (unsigned int link = 0; link < icnData->nLinks; link++) {
      hgmlEnableState_t state = HGML_FEATURE_DISABLED;
      unsigned int speedMBps = 0;

      // A link counts as up only where HGML confirms it enabled at a known, nonzero speed.
      if (pcclHgmlDeviceGetIcnLinkState(device, link, &state) != ncclSuccess) {
        nUnreadable++;
      } else if (state == HGML_FEATURE_ENABLED) {
        hgmlFieldValue_t speed = {};
        speed.fieldId = pcclGetFieldIdFromLinkId(link);
        speed.scopeId = link;
        if (pcclHgmlDeviceGetFieldValues(device, 1, &speed) == ncclSuccess && speed.hgmlReturn == HGML_SUCCESS)
          speedMBps = speed.value.uiVal;
      }

      if (speedMBps == 0) {
        icnData->nInactive++;
        continue;
      }
      if (icnData->minSpeedMBps == 0 || speedMBps < icnData->minSpeedMBps) icnData->minSpeedMBps = speedMBps;
      if (speedMBps > icnData->maxSpeedMBps) icnData->maxSpeedMBps = speedMBps;
    }
    // Links whose state HGML cannot report leave nothing to check, so treat the device as having no ICN links.
    if (nUnreadable == icnData->nLinks) *icnData = {};
  }
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsIcnCollectLocal(const struct rasDiagnosticsContext* ctx,
                                          struct rasDiagnosticsLocalData* data) {
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(struct rasDiagnosticsIcnData),
                                            rasDiagnosticsIcnFillLocalData, data));
  return ncclSuccess;
}

static const struct rasDiagnosticsIcnData* rasDiagnosticsIcnDataFromRecord(const char* record) {
  return (const struct rasDiagnosticsIcnData*)(record + sizeof(struct rasDiagnosticsRankHeader));
}

ncclResult_t rasDiagnosticsIcnSummarize(const struct rasDiagnosticsContext* ctx,
                                       const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  ncclResult_t ret = ncclSuccess;
  char* records = nullptr;
  const size_t recordStride = rasDiagnosticsLocalRecordStride(sizeof(struct rasDiagnosticsIcnData));
  int nRecords;

  (void)ctx;

  if (reporter == nullptr || reporter->emit == nullptr) {
    WARN("RAS diagnostics ICN check received invalid reporter");
    return ncclInternalError;
  }
  if (nData == 0) return ncclSuccess;
  if (data == nullptr) {
    WARN("RAS diagnostics ICN check received null data with size %d", nData);
    return ncclInternalError;
  }
  if (nData < 0 || nData % (int)recordStride != 0) {
    WARN("RAS diagnostics ICN check received malformed data size %d", nData);
    return ncclInternalError;
  }

  nRecords = nData / (int)recordStride;
  NCCLCHECK(ncclCalloc(&records, nData));
  memcpy(records, data, nData);
  qsort(records, nRecords, recordStride, rasDiagnosticsRankHeaderCompare);

  for (int start = 0; start < nRecords;) {
    const char* startRecord = records + start * recordStride;
    const struct rasDiagnosticsRankHeader* startRank = rasDiagnosticsRankHeaderFromRecord(startRecord);
    // Sorted by rank, so the group's first record is its lowest rank. Use it as the reference.
    const struct rasDiagnosticsIcnData* refData = rasDiagnosticsIcnDataFromRecord(startRecord);
    int commNRanks = startRank->commNRanks;
    int countMismatchRanks[RAS_DIAG_RANK_SET_MAX];
    int inactiveRanks[RAS_DIAG_RANK_SET_MAX];
    int speedMismatchRanks[RAS_DIAG_RANK_SET_MAX];
    int nCountMismatchStored = 0, nCountMismatch = 0;
    int nInactiveStored = 0, nInactive = 0;
    int nSpeedMismatchStored = 0, nSpeedMismatch = 0;
    int nWithLinks = 0;
    int end = start;

    while (end < nRecords) {
      const char* record = records + end * recordStride;
      const struct rasDiagnosticsRankHeader* rank = rasDiagnosticsRankHeaderFromRecord(record);
      const struct rasDiagnosticsIcnData* icnData;

      if (end > start && rasDiagnosticsCommIdCompare(&startRank->commId, &rank->commId) != 0) break;
      icnData = rasDiagnosticsIcnDataFromRecord(record);
      if (icnData->nLinks > 0) nWithLinks++;
      if (icnData->nLinks != refData->nLinks) {
        if (nCountMismatchStored < RAS_DIAG_RANK_SET_MAX) countMismatchRanks[nCountMismatchStored++] = rank->commRank;
        nCountMismatch++;
      }
      if (icnData->nInactive > 0) {
        if (nInactiveStored < RAS_DIAG_RANK_SET_MAX) inactiveRanks[nInactiveStored++] = rank->commRank;
        nInactive++;
      }
      // A rank with no link up reports no speed. The inactive-link report covers it instead.
      if (icnData->minSpeedMBps != icnData->maxSpeedMBps ||
          (icnData->maxSpeedMBps > 0 && refData->maxSpeedMBps > 0 && icnData->maxSpeedMBps != refData->maxSpeedMBps)) {
        if (nSpeedMismatchStored < RAS_DIAG_RANK_SET_MAX) speedMismatchRanks[nSpeedMismatchStored++] = rank->commRank;
        nSpeedMismatch++;
      }
      end++;
    }

    if (end - start != commNRanks) {
      NCCLCHECKGOTO(rasDiagnosticsReportIncomplete(reporter, "ICN", startRank, end - start), ret, exit);
    } else if (nWithLinks == 0) {
      // Nothing to check if no device exposes ICN links (e.g. PCIe-only) or HGML cannot report them.
    } else if (nCountMismatch == 0 && nInactive == 0 && nSpeedMismatch == 0) {
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_OK,
                                         "ICN: %d links per PPU, all active at consistent speed across %d ranks "
                                         "in comm 0x%lx",
                                         refData->nLinks, commNRanks, startRank->commId.commHash),
                    ret, exit);
    } else {
      if (nCountMismatch > 0) {
        char rankSet[128];
        rasDiagnosticsFormatRankSet(rankSet, sizeof(rankSet), countMismatchRanks, nCountMismatchStored, nCountMismatch);
        NCCLCHECKGOTO(
          rasDiagnosticsReport(
            reporter, RAS_DIAG_TAG_INFO,
            "ICN: link-count mismatch across %d ranks in comm 0x%lx, rank(s) %s differ from rank %d (%d)",
            commNRanks, startRank->commId.commHash, rankSet, startRank->commRank, refData->nLinks),
          ret, exit);
      }
      if (nInactive > 0) {
        char rankSet[128];
        rasDiagnosticsFormatRankSet(rankSet, sizeof(rankSet), inactiveRanks, nInactiveStored, nInactive);
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                           "ICN: inactive link(s) on rank(s) %s across %d ranks in comm 0x%lx",
                                           rankSet, commNRanks, startRank->commId.commHash),
                      ret, exit);
      }
      if (nSpeedMismatch > 0) {
        char rankSet[128];
        rasDiagnosticsFormatRankSet(rankSet, sizeof(rankSet), speedMismatchRanks, nSpeedMismatchStored, nSpeedMismatch);
        NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                           "ICN: inconsistent link speeds on rank(s) %s across %d ranks "
                                           "in comm 0x%lx",
                                           rankSet, commNRanks, startRank->commId.commHash),
                      ret, exit);
      }
    }

    start = end;
  }

exit:
  free(records);
  return ret;
}
