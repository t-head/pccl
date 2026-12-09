#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dispatch-only probe. Hold small HGGC allocations, then check a real two-device collective."""

import csv
import ctypes as C
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

TOOLS = Path(__file__).resolve().parents[2] / "xtest"
sys.path.insert(0, str(TOOLS))
import group_cases
import run_cases

PLAN = "pccl_810e_postsil_daily_single_node1_plan"
SUITE = "postsil_daily_810e_single_node_suite"
HOLD = "alltoall_algo_timeout_probe_01_hold_ranks_2"
TRIALS = tuple(f"alltoall_algo_timeout_probe_02_check_ranks_2_iter_{i:02d}" for i in range(1, 11))
CASES = (HOLD, *TRIALS)
NBYTES = 32768


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_csv(f, fields, rows):
    with f.open("x", newline="") as s:
        w = csv.DictWriter(s, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def prepare(root):
    data = root / "input"
    (data / "envs").mkdir(parents=True)
    shutil.copyfile(TOOLS / "test_lists/envs/op_perf.env", data / "envs/op_perf.env")
    (data / "export.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "xtest_version": "not-used",
                "source_revision": os.environ["LIB_SHA"],
                "runner_revision": os.environ["BENCH_SHA"],
            }
        )
    )
    write_csv(
        data / "suites.csv",
        run_cases.SUITE_FIELDS,
        [
            dict(
                plan=PLAN,
                suite=SUITE,
                nodes=1,
                cards_per_node=2,
                timeout=3600,
                env="op_perf.env",
            )
        ],
    )
    rows = []
    # Keep the shell alive while the child creates its own process group, like run_test.py.
    command = ('python3 "$PROBE_SCRIPT" guard && exec alltoall_perf -t 1 -g 2 -d int8 '
               '-b 32768 -e 32768 -f 1 -n 2 -w 1 --core_dump 0 --elapsed_type 0 -a 2 -R 0 -x 0 -p 0')
    rows.append(dict(plan=PLAN, suite=SUITE, name=HOLD, check="exit_code",
                     cmd='python3 "$PROBE_SCRIPT" hold; rc=$?; exit "$rc"'))
    rows.extend(dict(plan=PLAN, suite=SUITE, name=name, check="validation_summary", cmd=command) for name in TRIALS)
    write_csv(data / "standard.csv", run_cases.CASE_FIELDS, rows)
    write_csv(data / "notsm.csv", run_cases.CASE_FIELDS, [])
    plan = group_cases.build_plan(data, 500, allowed_nodes={1})
    (g,) = plan["groups"]
    require(
        (g["id"], g["platform"], g["nodes"], g["effective_cards_per_node"])
        == ("g001", "oam810e_eic", 1, 2),
        "Wrong allocation",
    )
    group_cases.write_plan(plan, root / "groups", data)
    selected = run_cases.load_inputs(root / "groups/g001", "standard")["cases"]
    require(
        [(c["name"], c["timeout_cap_seconds"]) for c in selected]
        == [(name, 180) for name in CASES],
        "Unexpected Case deadlines",
    )


def proc_identity(pid):
    # state and start tick: do not mistake a recycled PID for the holder.
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0], int(fields[19])
    except FileNotFoundError:
        return None, None


def allocation():
    indices = run_cases._allocated_devices(os.environ)
    require(
        len(indices) == 2
        and os.environ.get("HGGC_VISIBLE_DEVICES") == ",".join(map(str, indices)),
        "Expected only the two allocated devices",
    )
    return indices


def pci(value):
    m = re.fullmatch(
        r"([a-f0-9]{4,8}):([a-f0-9]{2}):([a-f0-9]{2})\.([0-7])", value.strip().lower()
    )
    require(m, f"Invalid PCI address: {value!r}")
    domain, bus, device, function = (int(x, 16) for x in m.groups())
    return f"{domain:04x}:{bus:02x}:{device:02x}.{function:x}"


def ctypes_check(buses):
    # Same library and runtime entry points as the original 999, in a separate process.
    lib = C.CDLL("libhggc_wrapper.so")

    def call(name, *args):
        rc = getattr(lib, name)(*args)
        require(rc == 0, f"{name} returned {rc}")

    n = C.c_int()
    call("hggcGetDeviceCount", C.byref(n))
    require(n.value == 2, "ctypes count != 2")
    for i, expected in enumerate(buses):
        name = C.create_string_buffer(64)
        call("hggcDeviceGetPCIBusId", name, C.c_int(64), C.c_int(i))
        require(
            pci(name.value.decode("ascii")) == expected,
            "ctypes mapping differs from SMI",
        )
        call("hggcSetDevice", C.c_int(i))
        ptr = C.c_void_p()
        call("hggcMalloc", C.byref(ptr), C.c_size_t(65536))
        call("hggcMemset", ptr, C.c_int(7), C.c_size_t(65536))
        call("hggcDeviceSynchronize")
        call("hggcFree", ptr)
    print("CTYPES_READY", flush=True)


def preflight(root):
    env = run_cases._expand_environment(
        run_cases._environment_file(TOOLS / "test_lists/envs/op_perf.env"),
        dict(os.environ),
        {
            "test_root": os.environ["PROBE_TEST_ROOT"],
            "binary_dir": str(Path(os.environ["PROBE_BINARY"]).parent),
        },
    )
    indices = run_cases._allocated_devices(env)
    require(len(indices) == 2, "Expected a two-device allocation")
    env["HGGC_VISIBLE_DEVICES"] = ",".join(map(str, indices))
    env["LD_LIBRARY_PATH"] = (
        os.environ["PROBE_TEST_ROOT"] + "/lib:" + env.get("LD_LIBRARY_PATH", "")
    )
    report = {
        "allocated": indices,
        "smi": "not_run",
        "native": "not_run",
        "ctypes": "not_run",
    }

    def run(stage, cmd):
        try:
            cp = subprocess.run(
                cmd, env=env, text=True, capture_output=True, timeout=25
            )
            (root / (stage + ".log")).write_text(cp.stdout + cp.stderr)
            require(
                cp.returncode == 0,
                f"{stage} rc={cp.returncode}: {(cp.stdout + cp.stderr)[-420:]}",
            )
            return cp.stdout
        except Exception as e:
            report[stage] = "failed"
            report[stage + "_error"] = str(e)
            raise

    # Keep diagnostics on the private run mount; do not dump the worker environment.
    with (root / "runtime-libraries.log").open("w") as logfile:
        for binary in (os.environ["PROBE_NATIVE"], os.environ["PROBE_BINARY"]):
            try:
                details = subprocess.run(
                    ["ldd", binary], env=env, text=True, capture_output=True, timeout=8
                )
                print(Path(binary).name, file=logfile)
                for line in details.stdout.splitlines():
                    if any(
                        word in line
                        for word in ("libhgg", "libhg_", "libpccl", "not found")
                    ):
                        print(line.strip(), file=logfile)
            except (OSError, subprocess.TimeoutExpired) as e:
                print(type(e).__name__, file=logfile)
    try:
        text = run(
            "smi",
            [
                "ppu-smi",
                "--query-ppu=index,pci.bus_id,name,driver_version",
                "--format=csv,noheader",
            ],
        )
        entries = {
            int(i.strip()): (pci(b), name.strip(), driver.strip())
            for i, b, name, driver in csv.reader(text.splitlines())
        }
        buses = [entries[i][0] for i in indices]
        require(
            len(set(buses)) == 2 and all("810E" in entries[i][1] for i in indices),
            "SMI disagrees with 810E allocation",
        )
        report.update(smi="passed", bdf=buses, driver=[entries[i][2] for i in indices])
        try:
            native = run("native", [os.environ["PROBE_NATIVE"], "probe", *buses])
            require(
                "PROBE_READY " in native, "Native probe did not allocate on both PPUs"
            )
            report["native"] = "passed"
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
            report.update(native="failed", native_error=str(e))
        try:
            output = run("ctypes", [sys.executable, __file__, "ctypes", *buses])
            require("CTYPES_READY" in output, "ctypes probe did not finish")
            report["ctypes"] = "passed"
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
            report.update(ctypes="failed", ctypes_error=str(e))
        # ctypes is a diagnostic comparator; the 180-second Case owns the SDK-linked native child.
        require(
            report["native"] == "passed",
            "SDK-linked device access failed; no timeout or collective test will be started",
        )
    except Exception as e:
        if report["smi"] == "not_run":
            report["smi"] = "failed"
        report["preflight_error"] = str(e)
        raise
    finally:
        (root / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            "Device preflight:",
            report["smi"],
            report["native"],
            report["ctypes"],
            flush=True,
        )


def hold(root):
    indices = allocation()
    pre = json.loads((root / "preflight.json").read_text())
    require(
        pre["native"] == "passed" and indices == pre["allocated"], "Invalid preflight"
    )
    buses = pre["bdf"]
    os.setpgrp()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    pid = os.getpid()
    require(os.getpgrp() == pid != os.getsid(0), "Missing separate subgroup")
    with (root / "holder.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        child = subprocess.Popen(
            [os.environ["PROBE_NATIVE"], "hold", *buses],
            stdout=subprocess.PIPE,
            text=True,
        )
        require(os.getpgid(child.pid) == pid, "Native holder in unexpected group")
        native_start = proc_identity(child.pid)[1]
        for line in child.stdout:
            if line.startswith("PROBE_READY "):
                break
        else:
            raise RuntimeError("Native holder did not reach device allocation")
        require(
            [pci(b) for b in line.split()[1:]] == buses, "Native holder mapping changed"
        )
        proof = {
            "pid": pid,
            "start": proc_identity(pid)[1],
            "pgid": os.getpgrp(),
            "sid": os.getsid(0),
            "devices": indices,
            "bdf": buses,
            "native_pid": child.pid,
            "native_start": native_start,
            "bytes_per_device": 65536,
            "ready_at": time.monotonic(),
        }
        (root / "holder.json").write_text(json.dumps(proof))
        print("Native contexts and allocations ready on both PPUs", flush=True)
        child.wait()
        raise RuntimeError("Holder finished without outer cleanup")


def guard(root):
    h = json.loads((root / "holder.json").read_text())
    require(h["devices"] == allocation(), "Allocation changed")
    state, tick = proc_identity(h["pid"])
    require(tick != h["start"] or state in ("Z", "X"), "Original holder is still live")
    native_state, native_tick = proc_identity(h["native_pid"])
    require(
        native_tick != h["native_start"] or native_state in ("Z", "X"),
        "Native allocation owner is still live",
    )
    with (root / "holder.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binary = Path(os.environ["PROBE_BINARY"]).resolve()
        require(
            shutil.which("alltoall_perf")
            and Path(shutil.which("alltoall_perf")).resolve() == binary,
            "Unexpected benchmark binary",
        )
        case_dir = Path.cwd().parent
        require(case_dir.name in TRIALS and case_dir.parent == root / "results" / PLAN / SUITE,
                "Guard is not in a trial work directory")
        (case_dir / "guard.json").write_text(
            json.dumps(
                {
                    "old_pid_state": state,
                    "native_pid_no_longer_live": True,
                    "old_start_tick": tick,
                    "checked_at": time.monotonic(),
                    "lock_reacquired": True,
                }
            )
        )
    print("Original holder is no longer live; running AllToAll", flush=True)


def check_case(root, row, signals):
    name = row["name"]
    if name == HOLD:
        require(row["status"] == "TIMEOUT" and row["error"] == "Case exceeded 180 seconds"
                and 179.9 <= float(row["duration_seconds"]) <= 195, "Wrong holder deadline or cleanup")
        require((root / "holder.json").is_file(), "Holder never acquired devices")
        return
    require(name in TRIALS, "Unexpected collective")
    require(row["status"] == "PASSED" and str(row["return_code"]) == "0",
            f"{name}: {row['status']}: {row['error']}")
    require(not any(event["outcome"] == "sent" for event in signals), "Unexpected collective cleanup signal")
    h = json.loads((root / "holder.json").read_text())
    directory = root / "results" / PLAN / SUITE / name
    g = json.loads((directory / "guard.json").read_text())
    require(
        g["lock_reacquired"]
        and g["native_pid_no_longer_live"]
        and g["checked_at"] > h["ready_at"]
        and h["pgid"] == h["pid"] != h["sid"],
        "Missing recovery evidence",
    )
    raw = (directory / "raw.log").read_text()
    ranks = re.findall(
        r"\bRank\s+(\d+).*?device\s+(\d+)\s+\[(0x[\da-fA-F]+)\]\s+PPU-ZW810E", raw
    )
    expected = [int(b.split(":")[-2], 16) for b in h["bdf"]]
    require(len(set(expected)) == 2, "Ambiguous bus indices")
    actual = sorted((int(r), int(d), int(bus, 16)) for r, d, bus in ranks)
    require(
        actual == [(i, i, v) for i, v in enumerate(expected)],
        "Collective did not use the two held PPUs",
    )
    data = [
        l.split()
        for l in raw.splitlines()
        if l.split()[:3] == [str(NBYTES), str(NBYTES // 2), "int8"]
    ]
    require(
        len(data) == 1
        and len(data[0]) == 13
        and data[0][8] == "0"
        and run_cases.SUMMARY.search(raw),
        "Missing validated out-of-place measurement",
    )


def gate(root):
    with (root / "results/results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    trace = json.loads((root / "cleanup-signals.json").read_text())
    require(trace["executor_revision"] == os.environ["PROBE_HEAD"], "Wrong trace revision")
    require(tuple(row["name"] for row in rows) == tuple(c["name"] for c in trace["cases"]) == CASES,
            "Incomplete, duplicated or out-of-order trial evidence")
    for row, record in zip(rows, trace["cases"]):
        require(row["status"] == record["status"], "Case result and trace disagree")
        check_case(root, row, record["signals"])
    report = {
        "result": "PASS", "executor_revision": os.environ["PROBE_HEAD"],
        "binary_archive_sha256": os.environ["ARCHIVE_SHA"], "holder_deadline_seconds": 180,
        "holder_elapsed_seconds": float(rows[0]["duration_seconds"]), "verified_same_810e_ppus": 2,
        "pci_addresses": json.loads((root / "holder.json").read_text())["bdf"],
        "alltoall_bytes": NBYTES, "out_of_place_wrong_per_trial": [0] * len(TRIALS),
        "alltoall_elapsed_seconds": [float(r["duration_seconds"]) for r in rows[1:]],
        "trials_passed": len(TRIALS),
    }
    (root / "acceptance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prepare":
        prepare(Path(sys.argv[2]))
    elif mode == "ctypes":
        ctypes_check(sys.argv[2:])
    else:
        {"hold": hold, "guard": guard, "gate": gate, "preflight": preflight}[mode](
            Path(os.environ["PROBE_EVIDENCE"])
        )
