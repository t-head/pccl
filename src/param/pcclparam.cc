/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 ************************************************************************/

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "hggc_runtime.h"
#include "pccl.h"
#include "param/param_registry.h"
#include "param/utils.h"

int main(int argc, char* argv[]) {
  bool longFormat = false;
  bool showAll = false;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "-l") == 0) {
      longFormat = true;
    } else if (strcmp(argv[i], "-a") == 0) {
      showAll = true;
    } else {
      fprintf(stderr, "Usage: %s [-l] [-a]\n", argv[0]);
      fprintf(stderr, "  -l  long format (show values and descriptions)\n");
      fprintf(stderr, "  -a  show all parameters including private ones\n");
      return EXIT_FAILURE;
    }
  }

  // The long-format dump has no status return. Check before either output path.
  const pcclResult_t envResult = pcclParamInitEnv();
  if (envResult != pcclSuccess) {
    fprintf(stderr, "PCCL environment initialization failed (error %d)\n", (int)envResult);
    return EXIT_FAILURE;
  }

  bool initialized = false;
  pcclComm_t comm;
  int dev = 0;

  hggcError_t ce = hggcSetDevice(dev);
  if (ce == hggcSuccess) {
    pcclResult_t nr = pcclCommInitAll(&comm, 1, &dev);
    if (nr == pcclSuccess) {
      initialized = true;
    }
  }

  // Explicit -a overrides the provider's visibility flag in either format.
  if (showAll && longFormat) {
    pcclParamRegistry::dump(true);
  } else if (longFormat) {
    pcclParamDumpAll();
  } else if (showAll) {
    std::lock_guard<std::mutex> lock(pcclParamRegistry::mutex());
    for (const auto& entry : pcclParamRegistry::instance()) puts(entry.first.c_str());
  } else {
    const char** keys = nullptr;
    int nkeys = 0;
    pcclParamGetAllParameterKeys(&keys, &nkeys);
    for (int i = 0; i < nkeys; i++) {
      printf("%s\n", keys[i]);
    }
  }

  if (initialized) {
    pcclCommDestroy(comm);
  }
  return 0;
}
