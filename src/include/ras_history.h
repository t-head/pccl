// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef PCCL_RAS_HISTORY_H_
#define PCCL_RAS_HISTORY_H_

// Neither submission nor diagnostics may wait for the other. A busy writer
// skips its history record; a busy reader skips its snapshot. This also avoids
// waiting for a writer interrupted by a signal-side dump on the same thread.
struct pcclHistoryGuard {
  int* lock;
  explicit pcclHistoryGuard(int* value) : lock(nullptr) {
    int expected = 0;
    if (__atomic_compare_exchange_n(value, &expected, 1, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) lock = value;
  }
  ~pcclHistoryGuard() { if (lock) __atomic_store_n(lock, 0, __ATOMIC_RELEASE); }
  pcclHistoryGuard(const pcclHistoryGuard&) = delete;
  pcclHistoryGuard& operator=(const pcclHistoryGuard&) = delete;
};

#endif
