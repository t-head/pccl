//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#ifndef PCCL_UNIT_TEST_RUNNER_H_
#define PCCL_UNIT_TEST_RUNNER_H_

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace pccl_ut {

struct RunSpec {
  std::string binary;
  std::vector<std::string> args;
  std::vector<std::pair<std::string, std::string>> envs;
  std::string devices;  // Logical device indices, e.g. "0,3" or "0,1,4,5"
  bool use_mpi = false;
  int np = 1;
  std::vector<std::string> mpi_args;
  int timeout_sec = 120;
  std::string config_file;  // Relative to --config_root; passed via --test_config_file.
};

struct CollSize {
  const char* label;
  const char* dtype;
  size_t fixed_elems;
  size_t min_elems;
  size_t max_elems;
  int iters;
  int timeout_sec;
};

constexpr CollSize kFloat32M   = {"32MB",    "float",  8388608ULL,    0,         0,         2,  120};
constexpr CollSize kFloat256M  = {"256M_1G", "float",  0,             67108864,  268435456, 10, 120};
constexpr CollSize kDouble256M = {"256M_1G", "double", 0,             33554432,  134217728, 10, 120};
constexpr CollSize kHalf256M   = {"256M_1G", "half",   0,             134217728, 536870912, 10, 120};
constexpr CollSize kHalf8G     = {"8GB",     "half",   4294967296ULL, 0,         0,         1,  300};
constexpr CollSize kHalf13G    = {"13GB",    "half",   6979321856ULL, 0,         0,         1,  300};

// Registers <suite>.<name>; exits with an error on duplicate names.
void RegisterWorkerCase(const std::string& suite, const std::string& name, RunSpec spec);

RunSpec MakeCollSpec(const std::string& algo,
                     const std::string& proto,
                     const std::string& coll_type,
                     const CollSize& sz,
                     int num_gpus,
                     const std::string& devices = "");

RunSpec MakeGraphSpec(const std::string& config_rel_path,
                      int num_threads,
                      int num_gpus = 0,
                      const std::string& devices = "",
                      bool use_mpi = false,
                      int np = 1,
                      int timeout_sec = 180);

void RegisterCheckinSuites();
void RegisterDailySuites();
void RegisterLaunchSuites();

}  // namespace pccl_ut

#endif  // PCCL_UNIT_TEST_RUNNER_H_
