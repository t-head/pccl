// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include "pccl/ext_kernel_utils.h"
#include "customDeviceUtils.h"

// The plugin normally installs the logger during communicator creation.
static void quiet(pcclDebugLogLevel, unsigned long, const char*, int, const char*, ...) {}
ncclDebugLogger_t logFn = quiet;

// Expected grids for 32 blocks and 1024 threads. AllGather counts bytes per
// rank, so the smallest legal change to the total is 16 bytes times nRanks.
struct OneShotCase {
  int totalKiB;
  int deltaPacks;
  int blocks;
  int blockKiB;

  int totalBytes(int parts) const {
    return totalKiB * 1024 + deltaPacks * 16 * parts;
  }
};

static constexpr OneShotCase oneShotCases[] = {
  {512, -1, 32, 16}, {512, 0, 32, 16}, {512, 1, 17, 32},
  {768, -1, 24, 32}, {768, 0, 24, 32}, {768, 1, 25, 32},
  {960,  0, 30, 32}, {1024, 0, 32, 32}, {1280, 0, 27, 48},
};

static constexpr int bufferBytes = 32 * 1024 * 1024;

static bool checkAlignmentErrors() {
  extKernelHostParams host{};
  host.strategy = ONESHOT;
  host.dtype = pcclFloat;
  host.dtypeSize = sizeof(float);
  host.maxBlockNum = 32;
  host.maxThreadNum = 1024;
  host.bufSize = bufferBytes;
  const int pack = PACKED_ELEMS_SIZE / host.dtypeSize;
  extKernelDevParams dev{};
  int blocks = 0, threads = 0;
  dev.eltsTotal = pack + 1;
  const auto messageStatus = kernelLaunchConfig(dev, host, pack, &blocks, &threads);
  dev.eltsTotal = pack;
  host.bufSize += host.maxBlockNum * host.dtypeSize;  // One extra element per workspace slice.
  const auto strideStatus = kernelLaunchConfig(dev, host, pack, &blocks, &threads);
  if (messageStatus == ncclInvalidUsage && strideStatus == ncclInternalError) return true;
  fprintf(stderr, "FAIL misaligned message status=%d, workspace stride status=%d\n",
          int(messageStatus), int(strideStatus));
  return false;
}

static bool checkGrid(int bytes, int limit, pcclDataType_t dtype, extKernelStrategyType strategy,
                      const OneShotCase* expected = nullptr) {
  const int width = dtype == pcclInt8 ? 1 : dtype == pcclFloat ? 4 : 2;
  const int pack = PACKED_ELEMS_SIZE / width;
  extKernelDevParams dev{};
  extKernelHostParams host{};
  host.nRanks = 2;
  host.currentFunc = dtype == pcclInt8 ? ncclFuncAllGather : ncclFuncAllReduce;
  host.dtype = dtype;
  host.dtypeSize = width;
  host.strategy = strategy;
  host.bufSize = bufferBytes;
  host.maxBlockNum = limit;
  host.maxThreadNum = 1024;
  dev.eltsTotal = bytes / width;

  int blocks = 0, threads = 0;
  const auto status = kernelLaunchConfig(dev, host, pack, &blocks, &threads);
  // Slices are contiguous. A positive final remainder excludes empty blocks,
  // and a remainder no larger than a slice proves full coverage.
  const int64_t slice = int64_t(dev.eltsPerBlock) * width;
  const int64_t last = bytes - (int64_t(blocks) - 1) * slice;
  const int64_t stride = int64_t(dev.buffEltsPerBlock) * width;
  if (status == ncclSuccess && blocks > 0 && blocks <= limit && threads > 0 && threads <= host.maxThreadNum &&
      threads % WARP_SIZE == 0 && last > 0 && last <= slice && slice <= bytes && slice <= stride &&
      stride == bufferBytes / limit && (blocks == 1 || slice % (threads * PACKED_ELEMS_SIZE) == 0) &&
      (!expected || (blocks == expected->blocks && slice == expected->blockKiB * 1024 && threads == 1024))) {
    return true;
  }
  fprintf(stderr, "FAIL bytes=%d dtype=%d strategy=%d limit=%d status=%d blocks=%d threads=%d "
          "sliceBytes=%lld lastBytes=%lld strideBytes=%lld\n", bytes, int(dtype), int(strategy), limit,
          int(status), blocks, threads, (long long)slice, (long long)last, (long long)stride);
  return false;
}

int main() {
  if (!checkAlignmentErrors()) return 1;
  int checked = 0, failed = 0;
  for (const auto& c : oneShotCases) {
    for (auto dtype : {pcclHalf, pcclBfloat16, pcclFloat}) {
      for (auto strategy : {ONESHOT, ONESHOT_REG}) {
        failed += !checkGrid(c.totalBytes(1), 32, dtype, strategy, &c);
        ++checked;
      }
    }
    failed += !checkGrid(c.totalBytes(2), 32, pcclInt8, ONESHOT, &c);
    ++checked;
  }
  printf("kernelLaunchConfig boundaries: %d checked, %d failed\n", checked, failed);
  if (failed) return 1;

  int swept = 0;
  for (int limit : {4, 16, 32}) {
    // FP16 and BF16 share the same width. The two-rank Int8 AllGather
    // requires a multiple of 16 bytes on each rank.
    for (auto dtype : {pcclHalf, pcclFloat, pcclInt8}) {
      const int step = dtype == pcclInt8 ? 32 : 16;
      for (int bytes = step; bytes <= bufferBytes; bytes += step) {
        if (!checkGrid(bytes, limit, dtype, ONESHOT)) return 1;
        ++swept;
      }
    }
  }
  printf("PASS kernelLaunchConfig sweep: %d grids\n", swept);
  return 0;
}
