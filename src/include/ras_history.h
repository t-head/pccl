// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef PCCL_RAS_HISTORY_H_
#define PCCL_RAS_HISTORY_H_

#include <sched.h>

// The writer holds this only while copying host arguments. Dump readers must
// try once: a signal can interrupt the writer on the same thread.
struct pcclHistoryGuard {
  int* lock;
  explicit pcclHistoryGuard(int* value, bool wait = false) : lock(nullptr) {
    do {
      int expected = 0;
      if (__atomic_compare_exchange_n(value, &expected, 1, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
        lock = value;
        break;
      }
      if (wait) sched_yield();
    } while (wait);
  }
  ~pcclHistoryGuard() { if (lock) __atomic_store_n(lock, 0, __ATOMIC_RELEASE); }
  pcclHistoryGuard(const pcclHistoryGuard&) = delete;
  pcclHistoryGuard& operator=(const pcclHistoryGuard&) = delete;
};

#endif
