// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "runner.h"

namespace pccl_ut {

static void AddLaunchOrder(const char* name, const char* order, const char* mode) {
  RunSpec spec;
  spec.binary = "pcclLaunchOrderTest";
  spec.devices = "0,1";
  spec.args = {order, mode};
  spec.envs = {{"PCCL_LAUNCH_ORDER_IMPLICIT", order}, {"NCCL_LAUNCH_ORDER_IMPLICIT", order},
               {"PCCL_GRAPH_MIXING_SUPPORT", "1"}};
  spec.timeout_sec = 40;
  RegisterWorkerCase("LaunchOrder_2Card", name, spec);
}

void RegisterLaunchSuites() {
  RunSpec host;
  host.binary = "launch_race_test.py";
  host.args = {"--run-only", "pcclLaunchRaceTest"};
  RegisterWorkerCase("LaunchRace_Host", "EnvMatrix", host);

  // The off control checks that independent streams can make progress on this machine.
  AddLaunchOrder("GraphOff", "0", "graph");
  AddLaunchOrder("GraphOn", "1", "graph");
  AddLaunchOrder("MixedOn", "1", "mixed");
}

}  // namespace pccl_ut
