//*************************************************************************
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// See LICENSE.txt for more license information
//*************************************************************************

#include "runner.h"

#include <string>
#include <vector>

namespace pccl_ut {

namespace {

// ===== Collective Daily Matrix =====

void RegisterCollCase(const std::string& suite, const std::string& algo, const std::string& proto,
                      const std::string& coll, const CollSize& sz, int num_gpus, const std::string& devices) {
  std::string name = algo + "_" + proto + "_" + coll + "_" + sz.dtype + "_" + sz.label + "_" +
                     std::to_string(num_gpus) + "gpu";
  if (!devices.empty()) name += "_dev" + devices;
  RegisterWorkerCase(suite, name, MakeCollSpec(algo, proto, coll, sz, num_gpus, devices));
}

// Registers the 92-case (full) or 30-case (reduced) 256MB-1GB matrix, plus optionally
// the 28-case 8GB/13GB large-buffer bulk matrix (120 total).
void RegisterBaseMatrix(const std::string& suite, int num_gpus, const std::string& devices, bool reduced) {
  const std::vector<const char*> all_protos =
      reduced ? std::vector<const char*>{"LL", "Simple"}
              : std::vector<const char*>{"LL", "LL128", "Signal", "SignalBulk", "Simple", "SimpleBulk"};
  const std::vector<const char*> ll_protos =
      reduced ? std::vector<const char*>{"LL"} : std::vector<const char*>{"LL", "LL128"};
  const std::vector<const char*> bulk_protos =
      reduced ? std::vector<const char*>{"Simple"}
              : std::vector<const char*>{"Signal", "SignalBulk", "Simple", "SimpleBulk"};

  for (const char* p : all_protos) {
    for (const char* c : {"AllGather", "AllReduce", "BroadCast", "Reduce", "ReduceScatter"}) {
      RegisterCollCase(suite, "Ring", p, c, kFloat256M, num_gpus, devices);
    }
    for (const char* c : {"AllReduce", "Reduce", "ReduceScatter"}) {
      RegisterCollCase(suite, "Ring", p, c, kDouble256M, num_gpus, devices);
    }
    for (const auto& sz : {kDouble256M, kFloat256M, kHalf256M}) {
      RegisterCollCase(suite, "Tree", p, "AllReduce", sz, num_gpus, devices);
    }
  }
  for (const char* p : ll_protos) {
    for (const char* c : {"AllReduce", "Reduce", "ReduceScatter"}) {
      RegisterCollCase(suite, "Ring", p, c, kHalf256M, num_gpus, devices);
    }
  }
  for (const char* p : bulk_protos) {
    for (const char* c : {"AllReduce", "AlltoAll", "AlltoAllArray", "Reduce", "ReduceScatter"}) {
      RegisterCollCase(suite, "Ring", p, c, kHalf256M, num_gpus, devices);
    }
  }
  if (!reduced) {
    for (const auto& sz : {kHalf8G, kHalf13G}) {
      for (const char* p : {"SignalBulk", "SimpleBulk"}) {
        for (const char* c : {"AllGather", "AllReduce", "AlltoAll", "BroadCast", "Reduce", "ReduceScatter"}) {
          RegisterCollCase(suite, "Ring", p, c, sz, num_gpus, devices);
        }
        RegisterCollCase(suite, "Tree", p, "AllReduce", sz, num_gpus, devices);
      }
    }
  }
}

void Register2GpuSmoke(const std::string& suite, const std::string& devices) {
  RegisterCollCase(suite, "Ring", "Simple", "AllReduce", kFloat32M, 2, devices);
}

// Registers the 190-case FC sweep on 4 GPUs.
void RegisterFc4GpuMatrix(const std::string& suite) {
  const std::vector<CollSize> sweep_sizes = {
      {"16B", "double", 1, 0, 0, 10, 120},
      {"32B_128K", "double", 0, 3, 16384, 10, 120},
      {"128K_256M", "double", 0, 16384, 33554432, 10, 120},
      kDouble256M,
      {"16B", "float", 1, 0, 0, 10, 120},
      {"32B_128K", "float", 0, 3, 32768, 10, 120},
      {"128K_256M", "float", 0, 32768, 67108864, 10, 120},
      kFloat256M,
      {"16B", "half", 1, 0, 0, 10, 120},
      {"32B_128K", "half", 0, 3, 65536, 10, 120},
      {"128K_256M", "half", 0, 65536, 134217728, 10, 120},
      kHalf256M,
  };
  for (const auto& sz : sweep_sizes) {
    for (const char* p : {"LL", "Simple", "SimpleBulk"}) {
      for (const char* c : {"AllGather", "AllReduce", "BroadCast", "Reduce", "ReduceScatter"}) {
        RegisterCollCase(suite, "FC", p, c, sz, 4, "");
      }
    }
  }
  for (const auto& sz : {kHalf8G, kHalf13G}) {
    for (const char* c : {"AllGather", "AllReduce", "BroadCast", "Reduce", "ReduceScatter"}) {
      RegisterCollCase(suite, "FC", "SimpleBulk", c, sz, 4, "");
    }
  }
}

void RegisterDailyCollSuites() {
  // 1Card: 6 cases
  const CollSize kSingle32M = {"32MB", "float", 8388608ULL, 0, 0, 1, 120};
  for (const char* algo : {"Ring", "Tree"}) {
    for (const char* proto : {"LL", "Simple", "SimpleBulk"}) {
      RegisterCollCase("Daily_Coll_1Card", algo, proto, "AllReduce", kSingle32M, 1, "");
    }
  }

  // 2Card: 121 cases
  RegisterBaseMatrix("Daily_Coll_2Card", 2, "", false);
  Register2GpuSmoke("Daily_Coll_2Card", "");

  // 4Card: 552 cases (2gpu on 0,3 [121] + 2gpu on 2,3 [121] + 4gpu [120 + 190])
  for (const char* dev : {"0,3", "2,3"}) {
    RegisterBaseMatrix("Daily_Coll_4Card", 2, dev, false);
    Register2GpuSmoke("Daily_Coll_4Card", dev);
  }
  RegisterBaseMatrix("Daily_Coll_4Card", 4, "", false);
  RegisterFc4GpuMatrix("Daily_Coll_4Card");

  // 8Card: 573 cases
  RegisterBaseMatrix("Daily_Coll_8Card", 2, "0,4", true);
  Register2GpuSmoke("Daily_Coll_8Card", "0,4");
  for (const char* dev : {"4,7", "6,7"}) {
    RegisterBaseMatrix("Daily_Coll_8Card", 2, dev, false);
    Register2GpuSmoke("Daily_Coll_8Card", dev);
  }
  for (const char* dev : {"0,1,4,5", "0,2,4,6"}) RegisterBaseMatrix("Daily_Coll_8Card", 4, dev, true);
  RegisterBaseMatrix("Daily_Coll_8Card", 4, "4,5,6,7", false);
  RegisterBaseMatrix("Daily_Coll_8Card", 8, "", false);
}

// ===== Graph Daily Cases =====

struct GraphEntry {
  const char* name;
  const char* config_rel;
  int threads;
  int gpus;
  bool use_mpi;
  int np;
};

void RegisterGraphList(const std::string& suite, const std::vector<GraphEntry>& entries) {
  for (const auto& e : entries) {
    RegisterWorkerCase(suite, e.name, MakeGraphSpec(e.config_rel, e.threads, e.gpus, "", e.use_mpi, e.np));
  }
}

void RegisterGraphSubTopos(const std::string& suite, int threads, const std::vector<const char*>& device_sets,
                           const std::vector<std::pair<const char*, const char*>>& configs) {
  for (const char* dev : device_sets) {
    for (const auto& cfg : configs) {
      std::string name = std::string(cfg.first) + "_" + std::to_string(threads) + "T_dev" + dev;
      RegisterWorkerCase(suite, name, MakeGraphSpec(cfg.second, threads, /*num_gpus=*/0, dev));
    }
  }
}

void RegisterDailyGraphSuites() {
  const std::vector<std::pair<const char*, const char*>> k2GpuConfigs = {
      {"MixingGroup", "hggc_graph_test_configs/mixing_group_test.json"},
      {"Simple",      "hggc_graph_test_configs/simple_test.json"},
  };
  const std::vector<std::pair<const char*, const char*>> k4GpuConfigs = {
      {"GroupAggregation", "feature_test_configs/group_aggregation_test.json"},
      {"MixingGroup",      "hggc_graph_test_configs/mixing_group_test.json"},
      {"SimpleAlltoAll",   "hggc_graph_test_configs/simple_alltoall_test.json"},
      {"Simple",           "hggc_graph_test_configs/simple_test.json"},
  };

  // 2Card (9 cases: 8 single-process + 1 MPI)
  RegisterGraphList("Daily_Graph_2Card", {
      {"ReduceScatter_1G_2T", "feature_test_configs/reducescatter_unit_test.json", 2, 1, false, 1},
      {"CaptureAfterGraphDestroy_1G_2T",
       "hggc_graph_test_configs/mixing_group_test_capture_after_graph_destroy.json", 2, 1, false, 1},
      {"MixingInOneStream_1G_2T", "hggc_graph_test_configs/mixing_in_one_stream.json", 2, 1, false, 1},
      {"MultiStreamInGroup_1G_2T", "hggc_graph_test_configs/multi_stream_in_group.json", 2, 1, false, 1},
      {"OnlyPccl_1G_2T", "hggc_graph_test_configs/only_pccl_test.json", 2, 1, false, 1},
      {"SimpleEvent_1G_2T", "hggc_graph_test_configs/simple_event_test.json", 2, 1, false, 1},
      {"MixingGroup_2T", "hggc_graph_test_configs/mixing_group_test.json", 2, 0, false, 1},
      {"Simple_2T", "hggc_graph_test_configs/simple_test.json", 2, 0, false, 1},
      {"MpiAllGather_2R", "feature_test_configs/allgather_unit_test.json", 1, 1, true, 2},
  });

  // 4Card (10 cases: 4 sub-topo + 5 full + 1 MPI)
  RegisterGraphSubTopos("Daily_Graph_4Card", 2, {"0,3", "2,3"}, k2GpuConfigs);
  RegisterGraphList("Daily_Graph_4Card", {
      {"ReduceScatter_1G_4T", "feature_test_configs/reducescatter_unit_test.json",     4, 1, false, 1},
      {"GroupAggregation_4T", "feature_test_configs/group_aggregation_test.json",      4, 0, false, 1},
      {"MixingGroup_4T",      "hggc_graph_test_configs/mixing_group_test.json",        4, 0, false, 1},
      {"SimpleAlltoAll_4T",   "hggc_graph_test_configs/simple_alltoall_test.json",     4, 0, false, 1},
      {"Simple_4T",           "hggc_graph_test_configs/simple_test.json",              4, 0, false, 1},
      {"MpiAllGather_4R",     "feature_test_configs/allgather_unit_test.json",         1, 1, true,  4},
  });

  // 8Card (29 cases: 18 sub-topo + 10 full + 1 MPI)
  RegisterGraphSubTopos("Daily_Graph_8Card", 2, {"0,4", "4,7", "6,7"}, k2GpuConfigs);
  RegisterGraphSubTopos("Daily_Graph_8Card", 4, {"0,1,4,5", "0,2,4,6", "4,5,6,7"}, k4GpuConfigs);
  RegisterGraphList("Daily_Graph_8Card", {
      {"SimpleEvent_2G_4T",     "hggc_graph_test_configs/simple_event_test.json",        4, 2, false, 1},
      {"SimpleEvent_4G_2T",     "hggc_graph_test_configs/simple_event_test.json",        2, 4, false, 1},
      {"SimpleEvent_8G_1T",     "hggc_graph_test_configs/simple_event_test.json",        1, 8, false, 1},
      {"ReduceScatter_1G_8T",   "feature_test_configs/reducescatter_unit_test.json",     8, 1, false, 1},
      {"MixingGroup_8T",        "hggc_graph_test_configs/mixing_group_test.json",        8, 0, false, 1},
      {"MixingNullStream_8T",   "hggc_graph_test_configs/mixing_null_stream_test.json",  8, 0, false, 1},
      {"MultiStreamInGroup_8T", "hggc_graph_test_configs/multi_stream_in_group.json",    8, 0, false, 1},
      {"SimpleEvent_8T",        "hggc_graph_test_configs/simple_event_test.json",        8, 0, false, 1},
      {"SimpleMixing_8T",       "hggc_graph_test_configs/simple_mixing_test.json",       8, 0, false, 1},
      {"Simple_8T",             "hggc_graph_test_configs/simple_test.json",              8, 0, false, 1},
      {"MpiAllGather_8R",       "feature_test_configs/allgather_unit_test.json",         1, 1, true,  8},
  });
}

// ===== Communicator and symmetric window tests =====

struct CommCase {
  const char* suite;
  const char* name;
  const char* binary;
  int np;
  std::vector<std::string> args;
};

void RegisterDailyCommSuites() {
  const std::vector<CommCase> cases = {
      {"Daily_CeShm_4Card", "Kernel", "pcclSymkGroupTest", 4, {"--ce-shm=kernel"}},
      {"Daily_CeShm_4Card", "Write64", "pcclSymkGroupTest", 4, {"--ce-shm=write64"}},
      {"Daily_CeShm_4Card", "Memcpy", "pcclSymkGroupTest", 4, {"--ce-shm=memcpy"}},
      {"Daily_CeShm_4Card", "MixedKernelWrite64", "pcclSymkGroupTest", 4, {"--ce-shm=mixed"}},
      {"Daily_CeShm_4Card", "MismatchedModes", "pcclSymkGroupTest", 4, {"--ce-shm=mismatch"}},
      {"Daily_CommLifecycle_2Card", "Grow_1To2_Blocking", "pcclCommGrowTest", 2, {"--old_ranks=1"}},
      {"Daily_CommLifecycle_2Card", "Revoke_2To1_Idle_Blocking", "pcclCommRevokeTest", 2, {"--in_flight=0"}},
      {"Daily_CommLifecycle_4Card", "Shrink_4To3_Blocking", "pcclCommShrinkTest", 4, {"--exclude_ranks=1"}},
      {"Daily_CommLifecycle_4Card", "Shrink_4To2_Nonblocking_Abort", "pcclCommShrinkTest", 4,
       {"--exclude_ranks=1", "--exclude_ranks=3", "--blocking=0", "--shrink_flag=1"}},
      {"Daily_CommLifecycle_4Card", "Grow_2To4_Nonblocking_SplitShare", "pcclCommGrowTest", 4,
       {"--old_ranks=2", "--root=1", "--blocking=0", "--split_share=1"}},
      {"Daily_CommLifecycle_4Card", "Grow_3To4_Nonblocking_SplitShare", "pcclCommGrowTest", 4,
       {"--old_ranks=3", "--root=1", "--blocking=0", "--split_share=1"}},
      {"Daily_CommLifecycle_4Card", "Revoke_4To3_Nonblocking_ShrinkShare", "pcclCommRevokeTest", 4,
       {"--exclude_rank=1", "--blocking=0", "--shrink_share=1"}},
      {"Daily_CommLifecycle_4Card", "Revoke_4To3_Blocking_ShrinkShare", "pcclCommRevokeTest", 4,
       {"--exclude_rank=1", "--shrink_share=1"}},
      {"Daily_CommLifecycle_4Card", "Revoke_4To3_Idle_Blocking", "pcclCommRevokeTest", 4, {"--in_flight=0"}},
      {"Daily_CommLifecycle_4Card", "Revoke_4To3_Idle_Nonblocking", "pcclCommRevokeTest", 4,
       {"--blocking=0", "--in_flight=0"}},
  };
  for (const auto& c : cases) {
    RunSpec spec;
    spec.binary = c.binary;
    spec.use_mpi = true;
    spec.np = c.np;
    spec.mpi_args = {"--mca", "pml", "ob1", "--mca", "btl", "self,tcp"};
    spec.envs = {{"PCCL_ENABLE_EXT_KERNEL", "0"}};
    spec.args = c.args;
    RegisterWorkerCase(c.suite, c.name, std::move(spec));
  }

  RunSpec mem_spec;
  mem_spec.binary = "pcclCommMemManagerTest";
  mem_spec.args = {"-g", "8"};
  mem_spec.timeout_sec = 300;
  RegisterWorkerCase("Daily_CommMemManager_8Card", "SuspendResume_8Gpu", std::move(mem_spec));
}

}  // namespace

void RegisterDailySuites() {
  RegisterDailyCollSuites();
  RegisterDailyGraphSuites();
  RegisterDailyCommSuites();
}

}  // namespace pccl_ut
