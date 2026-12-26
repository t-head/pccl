#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Run the actual PCCL launch-order helpers against host-only test doubles."""
import argparse
import os
import re
from pathlib import Path
import subprocess
import tempfile


def section(text, first, end):
    begin = text.index(first)
    return text[begin:text.index(end, begin)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanitize", choices=["address,undefined", "thread", "none"], default="none")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    src = root / "src"
    group = (src / "group.cc").read_text()
    param = (src / "misc/param.cc").read_text()
    comm = (src / "include/comm.h").read_text()
    utils = (src / "include/utils.h").read_text()
    group_header = (src / "include/group.h").read_text()
    plan_prefix = section(comm, "struct ncclKernelPlan {", "  enum ncclDevWorkStorageType workStorageType;")
    init = (src / "init.cc").read_text()
    enqueue = (src / "enqueue.cc").read_text()
    strong = (src / "include/strongstream.h").read_text() + (src / "misc/strongstream.cc").read_text()
    strong = re.sub(r'^#include .+$', '', strong, flags=re.M)
    code = (root / "tests/launch_race_test.cc").read_text()
    code = code.replace("// INSERT_PLAN_PREFIX", plan_prefix)
    code = code.replace("// INSERT_PARAMS", section(param, "static void ncclGetCachePolicy", "const char* ncclGetEnv("))
    code = code.replace("// INSERT_STRONG_STREAM", strong)
    code = code.replace("// INSERT_BARRIERS", section(comm, "inline void ncclCommIntraBarrierIn", "// Scrambles the bits"))
    code = code.replace("// INSERT_QUEUES", "\n".join([
        section(utils, "struct ncclThreadSignal {", "// returns {PTHREAD_MUTEX_INITIALIZER"),
        section(utils, "template<typename T, T *T::*next>\nstruct ncclIntruQueueMpsc {",
                "template<typename T, T *T::*next>\nT* ncclIntruQueueMpscAbandon"),
        section(utils, "template<typename T, T *T::*next>\nstruct ncclIntruQueue {",
                "template <typename T, T* T::* next>\ninline T* ncclIntruQueueDelete"),
        section(utils, "struct ncclMemoryPool {", "inline void ncclMemoryPoolConstruct"),
        section(utils, "template<typename T>\ninline void ncclMemoryPoolFree(", 'constexpr size_t operator""_KB'),
        section(comm, "struct ncclCommCallback {", "struct ncclCommEventCallback {"),
    ]))
    code = code.replace("// INSERT_CLEANUP", "\n".join([
        section(group_header, "inline ncclResult_t ncclGroupCommLeave(", "#endif"),
        section(group, "static void groupCleanup(", "static void ncclPreconnectDeinit("),
        section(comm, "inline ncclResult_t ncclCommPollCallbacks(", "inline ncclResult_t ncclCommPollEventCallbacks("),
    ]))
    code = code.replace("// INSERT_ENQUEUE", "\n".join([
        section(enqueue, "static ncclResult_t hostStreamPlanTask(", "namespace {"),
        section(enqueue, "static ncclResult_t reclaimPlan(", "#define PCCL_DEFAULT_LL_THRESHOLD"),
        section(enqueue, "PCCL_PARAM(LaunchOrderImplicit,", "\n"),
        section(enqueue, "ncclResult_t ncclLaunchPrepare(", "const char* opInfoFormatStr"),
        section(enqueue, "ncclResult_t ncclLaunchFinish(", "/*******"),
    ]))
    code = code.replace("// INSERT_GROUP", section(group, "static ncclResult_t launchClique(",
                                                   "static inline void groupLocalResetJobState"))
    code = code.replace("// INSERT_LAUNCH", section(group, "static void completeGroup(",
                                                    "static ncclResult_t groupLaunchNonBlocking("))
    assert init.count("ncclHggcContextTrack(&comm->context)") == 1
    assert init.count("ncclHggcContextDrop(comm->context)") == 1
    assert "reserveLaunchOrder" not in group and "LaunchRaceFatal" not in group
    with tempfile.TemporaryDirectory(prefix="pccl-race-") as tmp:
        binary = Path(tmp) / "launch_race_test"
        cmd = [os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-g", "-pthread",
               "-DHGGCRT_VERSION=" + os.environ.get("HGGCRT_VERSION", "13000"),
               "-Wall", "-Wextra", "-Werror", "-I", str(src / "include")]
        if args.sanitize != "none":
            cmd += ["-fsanitize=" + args.sanitize, "-fno-omit-frame-pointer"]
        subprocess.run(cmd + ["-x", "c++", "-", "-o", str(binary)], input=code,
                       text=True, timeout=90, check=True)
        cases = 0
        for n_order, p_order, order in ((None, None, 0), (1, None, 1), (0, None, 0),
                                         (0, 1, 1), (1, 0, 0)):
            for barrier in (0, 1):
                for nccl, pccl, fatal in ((None, None, 1), (1, None, 1), (0, None, 0),
                                           (None, 0, 0), (None, 1, 1), (0, 1, 1), (1, 0, 0)):
                    env = os.environ.copy()
                    for prefix in ("PCCL", "NCCL"):
                        for name in ("LAUNCH_ORDER_IMPLICIT", "LAUNCH_RACE_FATAL"):
                            env.pop(prefix + "_" + name, None)
                    if n_order is not None:
                        env["NCCL_LAUNCH_ORDER_IMPLICIT"] = str(n_order)
                    if p_order is not None:
                        env["PCCL_LAUNCH_ORDER_IMPLICIT"] = str(p_order)
                    if nccl is not None:
                        env["NCCL_LAUNCH_RACE_FATAL"] = str(nccl)
                    if pccl is not None:
                        env["PCCL_LAUNCH_RACE_FATAL"] = str(pccl)
                    run = subprocess.run([str(binary), str(order), str(barrier), str(fatal)],
                                         env=env, text=True, stdout=subprocess.PIPE, timeout=12, check=True)
                    print(f"order(N,P)={n_order},{p_order} fatal(N,P)={nccl},{pccl} {run.stdout.strip()}", flush=True)
                    cases += 1
        print(f"sanitizer={args.sanitize} cases={cases} PASS")


if __name__ == "__main__":
    main()
