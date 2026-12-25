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

void AddColl(const std::string& suite, const std::string& algo, const std::string& proto,
             const std::string& coll, const CollSize& sz, int gpus) {
  std::string name = algo + "_" + proto + "_" + coll + "_" + sz.dtype + "_" + std::to_string(gpus) + "gpu";
  RegisterWorkerCase(suite, name, MakeCollSpec(algo, proto, coll, sz, gpus));
}

void AddGraph(const std::string& suite, const std::string& name, const std::string& rel_cfg,
              int threads, const std::string& devices) {
  RegisterWorkerCase(suite, name, MakeGraphSpec(rel_cfg, threads, /*num_gpus=*/0, devices));
}

struct CheckinCollGroup {
  const char* algo;
  const char* coll;
  CollSize size;
  std::vector<const char*> protos;
};

}  // namespace

void RegisterCheckinSuites() {
  // Smoke (2 cards): quick collective + graph sanity
  AddColl("Smoke_Coll_2Card", "Ring", "Simple", "AllReduce", kFloat32M, 2);
  AddGraph("Smoke_Graph_2Card", "MixingGroup_2T", "hggc_graph_test_configs/mixing_group_test.json", 2, "0,1");

  // Checkin (2 cards): 2 collective + 3 graph
  AddColl("Checkin_Coll_2Card", "Ring", "Signal", "AllGather", kFloat256M, 2);
  AddColl("Checkin_Coll_2Card", "Tree", "SignalBulk", "AllReduce", kDouble256M, 2);
  AddGraph("Checkin_Graph_2Card", "Simple_2T", "hggc_graph_test_configs/simple_test.json", 2, "0,1");
  AddGraph("Checkin_Graph_2Card", "SimpleAlltoAll_2T", "hggc_graph_test_configs/simple_alltoall_test.json", 2, "0,1");
  AddGraph("Checkin_Graph_2Card", "GroupAggregation_2T", "feature_test_configs/group_aggregation_test.json", 2, "0,1");

  // Checkin (4 cards): 35 collective + 4 graph
  const std::vector<const char*> all_protos = {"LL", "LL128", "Signal", "SignalBulk", "Simple", "SimpleBulk"};
  const std::vector<CheckinCollGroup> groups = {
      {"Ring", "AllGather",     kFloat256M, {"LL", "LL128", "SignalBulk", "Simple", "SimpleBulk"}},
      {"Ring", "AllReduce",     kFloat256M, {"LL", "LL128", "Signal", "Simple", "SimpleBulk"}},
      {"Tree", "AllReduce",     kFloat256M, all_protos},
      {"Ring", "AlltoAll",      kHalf256M,  {"SignalBulk", "Simple", "SimpleBulk"}},
      {"Ring", "BroadCast",     kFloat256M, all_protos},
      {"Ring", "Reduce",        kHalf256M,  {"LL", "LL128", "Signal", "SignalBulk"}},
      {"Ring", "ReduceScatter", kHalf256M,  all_protos},
  };
  for (const auto& g : groups) {
    for (const char* proto : g.protos) AddColl("Checkin_Coll_4Card", g.algo, proto, g.coll, g.size, 4);
  }

  AddGraph("Checkin_Graph_4Card", "MixingGroup_4T",
           "hggc_graph_test_configs/mixing_group_test.json", 4, "0,1,2,3");
  AddGraph("Checkin_Graph_4Card", "Simple_4T",
           "hggc_graph_test_configs/simple_test.json", 4, "0,1,2,3");
  AddGraph("Checkin_Graph_4Card", "SimpleAlltoAll_4T",
           "hggc_graph_test_configs/simple_alltoall_test.json", 4, "0,1,2,3");
  AddGraph("Checkin_Graph_4Card", "GroupAggregation_4T",
           "feature_test_configs/group_aggregation_test.json", 4, "0,1,2,3");
}

}  // namespace pccl_ut
