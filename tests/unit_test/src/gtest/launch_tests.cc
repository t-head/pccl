// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "runner.h"

namespace pccl_ut {

void RegisterLaunchSuites() {
  RunSpec host;
  host.binary = "launch_race_test.py";
  host.args = {"--run-only", "pcclLaunchRaceTest"};
  RegisterWorkerCase("LaunchRace_Host", "EnvMatrix", host);
}

}  // namespace pccl_ut
