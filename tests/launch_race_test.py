#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Run the actual PCCL launch-order helpers against host-only test doubles."""
import argparse
import os
import re
import shlex
from pathlib import Path
import subprocess
import tempfile


def section(text, first, end):
    begin = text.index(first)
    return text[begin:text.index(end, begin)]


def build_worker(binary, sanitizer):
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
    code = code.replace("// INSERT_GROUP", section(group, "static ncclResult_t finishOnDevice(",
                                                   "static inline void groupLocalResetJobState"))
    code = code.replace("// INSERT_LAUNCH", section(group, "static void completeGroup(",
                                                    "static ncclResult_t groupLaunchNonBlocking("))
    assert init.count("ncclHggcContextTrack(&comm->context)") == 1
    assert init.count("ncclHggcContextDrop(comm->context)") == 1
    assert "reserveLaunchOrder" not in group and "LaunchRaceFatal" not in group
    cmd = shlex.split(os.environ.get("CXX", "c++"))
    cmd += ["-std=c++17", "-O1", "-g", "-pthread", "-UNDEBUG",
            "-DHGGCRT_VERSION=" + os.environ.get("HGGCRT_VERSION", "13000"),
            "-Wall", "-Wextra", "-Werror", "-I", str(src / "include")]
    if sanitizer != "none":
        cmd += ["-fsanitize=" + sanitizer, "-fno-omit-frame-pointer"]
    subprocess.run(cmd + ["-x", "c++", "-", "-o", str(binary)], input=code,
                   text=True, timeout=90, check=True)


def run_matrix(binary, sanitizer):
    cases = 0
    for n_order, p_order, order in ((None, None, 0), (1, None, 1), (0, None, 0),
                                    (0, 1, 1), (1, 0, 0)):
        for barrier in (0, 1):
            for nccl, pccl, fatal in ((None, None, 1), (1, None, 1), (0, None, 0),
                                      (None, 0, 0), (None, 1, 1), (0, 1, 1), (1, 0, 0)):
                env = os.environ.copy()
                for key, value in (("NCCL_LAUNCH_ORDER_IMPLICIT", n_order),
                                   ("PCCL_LAUNCH_ORDER_IMPLICIT", p_order),
                                   ("NCCL_LAUNCH_RACE_FATAL", nccl),
                                   ("PCCL_LAUNCH_RACE_FATAL", pccl)):
                    if value is None:
                        env.pop(key, None)
                    else:
                        env[key] = str(value)
                print(f"order(N,P)={n_order},{p_order} fatal(N,P)={nccl},{pccl} barrier={barrier}",
                      end=" ", flush=True)
                subprocess.run([str(binary), str(order), str(barrier), str(fatal)],
                               env=env, timeout=12, check=True)
                cases += 1
    print(f"sanitizer={sanitizer} cases={cases} PASS")


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sanitize", choices=["address,undefined", "thread", "none"], default="none")
    mode.add_argument("--build-only", type=Path, help="compile the host worker for pcclUnitTest")
    mode.add_argument("--run-only", type=Path, help="run a worker relative to this script")
    args = ap.parse_args()
    if args.build_only:
        build_worker(args.build_only, args.sanitize)
    elif args.run_only:
        run_matrix(Path(__file__).resolve().parent / args.run_only, args.sanitize)
    else:
        with tempfile.TemporaryDirectory(prefix="pccl-race-") as tmp:
            binary = Path(tmp) / "launch_race_test"
            build_worker(binary, args.sanitize)
            run_matrix(binary, args.sanitize)


if __name__ == "__main__":
    main()
