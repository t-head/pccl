#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execute the minimal CSV export with the Python standard library only.

The input is trusted test configuration. Commands are passed to /bin/sh -c;
this program deliberately does not reinterpret benchmark or Runner options.
Raw logs preserve original diagnostics and are never generically redacted.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal, InvalidOperation
import errno
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import uuid

import artifact_cache


FORMAT_VERSION = 1
SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]+\Z")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
HEX40 = re.compile(r"[0-9a-f]{40}\Z")

DEVICE_SELECTION_PATTERNS = (
    r"(HGGC_VISIBLE_DEVICES=)(['\"]?)([0-9]+(?:,[0-9]+)*)\2",
    r"(--devices(?:=|\s+))(['\"]?)([0-9]+(?:,[0-9]+)*)\2",
)


def _uses_common_ib_defaults(case):
    # These rows mirror the internal perf commands; do not force transport tuning
    # options that the source suites do not set.
    if case["suite"] in ("device_api_perf_810e_single_node_single_process_suite",
                        "device_api_perf_810e_multi_nodes2_suite",
                        "gin_p2p_func_810e_multi_nodes2_suite",
                        "gin_p2p_perf_810e_multi_nodes2_suite"):
        return False
    return not (case["suite"] == "copyengine_perf_shm_single_node_suite" and re.fullmatch(
        r"test_op_copyengine_broadcast_perf_ranks_[248]_nnodes1", case["name"]))


def _with_ib_environment(command):
    """Forward the common IB settings to local and remote MPI ranks."""
    exports = " ".join("-x " + name + "=1" for name in
                       ("NCCL_IB_ADAPTIVE_ROUTING", "NCCL_IB_OOO_RQ")
                       if name + "=1" not in command)
    if not exports:
        return command
    if re.search(r"(?:^|\s)mpirun(?=\s)", command):
        return re.sub(r"(^|\s)mpirun(?=\s)",
                      lambda match: match.group(1) + "mpirun " + exports, command, count=1)
    match = re.search(r"(--mpi-options?(?:=|\s+)(['\"]))", command)
    if match:
        return command[:match.end()] + exports + " " + command[match.end():]
    return command


def _with_pccl_socket_environment(command):
    """Forward explicitly selected PCCL socket settings to local and remote MPI ranks."""
    exports = []
    for name in ("PCCL_SOCKET_FAMILY", "PCCL_SOCKET_IFNAME"):
        value = os.environ.get(name)
        if value and not re.search(rf"(?:^|\s)-x\s+{name}(?:=|\s)", command):
            exports.append(f"-x {name}={shlex.quote(value)}")
    if not exports:
        return command
    export = " ".join(exports)
    if re.search(r"(?:^|\s)mpirun(?=\s)", command):
        return re.sub(r"(^|\s)mpirun(?=\s)",
                      lambda match: match.group(1) + "mpirun " + export, command, count=1)
    match = re.search(r"(--mpi-options?(?:=|\s+)(['\"]))", command)
    if match:
        return command[:match.end()] + export + " " + command[match.end():]
    return command


def _allocated_devices(environment):
    """Return the finite physical PPU list injected by the device plugin."""
    value = environment.get("NVIDIA_VISIBLE_DEVICES", "").strip()
    if not value or value.lower() in ("all", "void", "none"):
        raise ValueError("PPU execution requires a finite NVIDIA_VISIBLE_DEVICES allocation")
    devices = []
    for item in value.split(","):
        if not re.fullmatch(r"[0-9]+", item.strip()):
            raise ValueError("NVIDIA_VISIBLE_DEVICES must contain comma-separated PPU indices")
        device = int(item)
        if device in devices:
            raise ValueError("NVIDIA_VISIBLE_DEVICES contains duplicate PPU indices")
        devices.append(device)
    return devices


def _map_case_devices(command, allocated, physical=True):
    """Map Case-local indices to the Pod's physical allocation and return the effective list."""
    explicit = []

    def remap(value):
        selected = [int(item) for item in value.split(",")]
        if len(set(selected)) != len(selected):
            raise ValueError("Case device selection contains duplicate local indices")
        required = max(selected) + 1
        if required > len(allocated):
            raise ValueError(f"Case requires {required} PPUs but only {len(allocated)} were allocated "
                             f"(local index {max(selected)})")
        return ",".join(str(allocated[index] if physical else index) for index in selected)

    def replace(match):
        mapped = remap(match.group(3))
        explicit.append(mapped)
        return match.group(1) + match.group(2) + mapped + match.group(2)

    for pattern in DEVICE_SELECTION_PATTERNS:
        command = re.sub(pattern, replace, command)
    if len(set(explicit)) > 1:
        raise ValueError("Case contains conflicting HGGC_VISIBLE_DEVICES and --devices selections")
    allocated_value = ",".join(str(device) if physical else str(position)
                               for position, device in enumerate(allocated))
    return command, explicit[0] if explicit else allocated_value, allocated_value


def _with_device_environment(command, devices, logical=False, path=None):
    """Forward the mapped PPU selection to local and remote MPI ranks."""
    exports = []
    if not re.search(r"-x HGGC_VISIBLE_DEVICES=", command):
        exports.append("-x HGGC_VISIBLE_DEVICES=" + devices)
    if logical and not re.search(r"-x PCCL_LOGICAL_VISIBLE_DEVICES=", command):
        exports.append("-x PCCL_LOGICAL_VISIBLE_DEVICES=" + devices)
    # A terminal PATH export must not consume the enclosing MPI-options quote.
    path_export = r"-x PATH=[^\s'\"]+"
    if path and re.search(path_export, command):
        command = re.sub(path_export, lambda match: "-x PATH=" + path, command, count=1)
    elif path and not re.search(r"-x PATH(?:\s|$)", command):
        exports.append("-x PATH=" + path)
    if not exports:
        return command
    export = " ".join(exports)
    if re.search(r"(?:^|\s)mpirun(?=\s)", command):
        return re.sub(r"(^|\s)mpirun(?=\s)",
                      lambda match: match.group(1) + "mpirun " + export, command, count=1)
    match = re.search(r"(--mpi-options?(?:=|\s+)(['\"]))", command)
    if match:
        return command[:match.end()] + export + " " + command[match.end():]
    return command


DEVICE_WRAPPER_BINARIES = (
    "all_reduce_perf", "all_gather_perf", "alltoall_perf", "broadcast_perf", "gather_perf",
    "reduce_perf", "reduce_scatter_perf", "scatter_perf", "sendrecv_perf", "pcclCommAbortTest",
    "collPcclUnitTest", "hggcGraphUnitTest", "hypercube_perf",
    "ginGetBW_perf", "ginGetLatency_ping_perf", "ginPutBW_perf",
    "ginPutLatency_ping_perf", "ginPutLatency_pingPong_perf", "ginSignalBW_perf",
    "ginSignalLatency_ping_perf", "ginSignalLatency_pingPong_perf",
)


def _stage_device_wrappers(test_root):
    """Create rank-local benchmark entry points on storage visible to every worker."""
    source = Path(__file__).with_name("device_map_exec.sh").resolve()
    directory = Path(test_root) / "device-map-wrappers"
    directory.mkdir(exist_ok=True)
    for name in DEVICE_WRAPPER_BINARIES:
        target = directory / name
        if not target.exists():
            target.symlink_to(source)
    return directory


VARIABLE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
PLACEHOLDER = re.compile(r"(?<!\$)\{([A-Za-z_][A-Za-z0-9_]*)\}")
SAFE_BINDING = re.compile(r"[A-Za-z0-9_./:+%@^,=-]+\Z")
SUMMARY = re.compile(r"^#\s*Out of bounds values\s*:\s*0\s+OK\s*$", re.M)
SUITE_FIELDS = ["plan", "suite", "nodes", "cards_per_node", "timeout", "env"]
CASE_FIELDS = ["plan", "suite", "name", "check", "cmd"]
CAPPED_CASE_FIELDS = [*CASE_FIELDS, "timeout_cap_seconds"]
CHECKS = {"exit_code", "validation_summary", "performance"}
# These RMA benchmarks intentionally report only out-of-place measurements.
# Keep the single-layout exception scoped to their exact Suite identities.
SINGLE_LAYOUT_PERFORMANCE_SUITES = frozenset({"rma_perf_shm_single_node_suite"})
RESULT_FIELDS = ["plan", "suite", "name", "check", "status", "return_code",
                 "duration_seconds", "error", "raw_log"]
METRIC_FIELDS = ["size", "count", "type", "redop", "root", "placement", "time_kind",
                 "time", "algbw", "busbw", "wrong", "source_line"]


def _read_csv(path, fields, *alternative_headers):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames not in (fields, *alternative_headers):
            raise ValueError(f"Unexpected CSV header in {path.name}: {reader.fieldnames}")
        rows = list(reader)
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed CSV row in {path.name}")
        if any("\0" in value or "\n" in value or "\r" in value for value in row.values()):
            raise ValueError(f"NUL or newline is not allowed in {path.name}")
    return rows


def _read_metadata(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(data) != {"format_version", "source_revision", "runner_revision", "xtest_version"}:
        raise ValueError("Unexpected export metadata fields")
    if data["format_version"] != FORMAT_VERSION:
        raise ValueError("Unsupported CSV export format")
    if not isinstance(data["source_revision"], str) or not HEX40.fullmatch(data["source_revision"]):
        raise ValueError("Invalid source revision")
    if not isinstance(data["runner_revision"], str) or not HEX40.fullmatch(data["runner_revision"]):
        raise ValueError("Invalid runner revision")
    if not isinstance(data["xtest_version"], str) or not data["xtest_version"]:
        raise ValueError("Invalid exporting xtest version")
    return data


def load_inputs(directory, profile, nodes=None, suite=None):
    """Read and fully validate one profile before allocating or running anything."""
    directory = Path(directory)
    if profile not in ("standard", "notsm"):
        raise ValueError("Profile must be standard or notsm")
    metadata = _read_metadata(directory / "export.json")
    suite_rows = _read_csv(directory / "suites.csv", SUITE_FIELDS)
    case_rows = _read_csv(directory / f"{profile}.csv", CASE_FIELDS, CAPPED_CASE_FIELDS)
    suites = {}
    for row in suite_rows:
        key = (row["plan"], row["suite"])
        if any(not SAFE_NAME.fullmatch(value) for value in key):
            raise ValueError("Plan and Suite names must be portable")
        if key in suites:
            raise ValueError("Duplicate Suite key")
        try:
            suite_nodes = int(row["nodes"])
            cards = int(row["cards_per_node"])
            timeout = int(row["timeout"])
        except ValueError as error:
            raise ValueError("Suite resources and timeout must be integers") from error
        if (str(suite_nodes) != row["nodes"] or str(cards) != row["cards_per_node"]
                or str(timeout) != row["timeout"] or suite_nodes <= 0 or cards <= 0 or timeout <= 0):
            raise ValueError("Suite resources and timeout must be positive integers")
        env_name = row["env"]
        if (not SAFE_NAME.fullmatch(env_name) or not env_name.endswith(".env")
                or not (directory / "envs" / env_name).is_file()):
            raise ValueError("Suite references a missing or unsafe environment file")
        suites[key] = {**row, "nodes": suite_nodes, "cards_per_node": cards, "timeout": timeout}
    cases = []
    keys = set()
    for row in case_rows:
        key = (row["plan"], row["suite"], row["name"])
        if not SAFE_NAME.fullmatch(row["name"]):
            raise ValueError("Case name must be portable")
        if key in keys:
            raise ValueError("Duplicate Case key")
        keys.add(key)
        suite_key = key[:2]
        if suite_key not in suites:
            raise ValueError("Case references a missing Suite")
        if row["check"] not in CHECKS:
            raise ValueError("Unknown Case check")
        if not row["cmd"].strip():
            raise ValueError("Case command must not be empty")
        cap = row.pop("timeout_cap_seconds", "")
        if cap:
            if not re.fullmatch(r"[1-9][0-9]*", cap):
                raise ValueError("Case timeout cap must be a positive integer in seconds")
            row["timeout_cap_seconds"] = int(cap)
        cases.append({**row, "suite_spec": suites[suite_key]})
    if nodes is not None:
        if type(nodes) is not int or nodes <= 0:
            raise ValueError("Node filter must be a positive integer")
        cases = [case for case in cases if case["suite_spec"]["nodes"] == nodes]
    if suite is not None:
        names = {name.strip() for name in suite.split(",")}
        if not all(SAFE_NAME.fullmatch(name) for name in names):
            raise ValueError("Suite filter must contain only portable Suite names")
        cases = [case for case in cases if case["suite"] in names]
    if not cases:
        raise ValueError("Profile contains no Cases for the requested node count and Suite")
    return {"metadata": metadata, "suites": suites, "cases": cases, "profile": profile,
            "directory": directory}


def _environment_file(path):
    rows = []
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            raise ValueError("Environment files are data, not shell scripts")
        key, separator, value = line.partition("=")
        if not separator or not ENV_NAME.fullmatch(key) or "\0" in value:
            raise ValueError(f"Invalid environment entry at line {number}")
        rows.append((key, value))
    if len({key for key, _ in rows}) != len(rows):
        raise ValueError("Duplicate environment entries")
    return rows


def _substitute(value, bindings):
    def replace(match):
        key = match.group(1)
        if key not in bindings:
            raise ValueError(f"Unsupported placeholder: {match.group(0)}")
        return bindings[key]
    return PLACEHOLDER.sub(replace, value)


def _command_binding(value):
    if not isinstance(value, str) or not value or not SAFE_BINDING.fullmatch(value):
        raise ValueError("Command path/environment bindings contain shell-unsafe characters")
    return value


def _expand_environment(rows, base, bindings):
    environment = dict(base)

    def replace(match):
        key = match.group(1) or match.group(2)
        if key not in environment:
            raise ValueError(f"Environment references an unknown variable: {key}")
        return environment[key]

    for key, value in rows:
        value = _substitute(value, bindings)
        if "`" in value or "$(" in value:
            raise ValueError("Shell evaluation is not allowed in environment files")
        value = VARIABLE.sub(replace, value)
        if "$" in value:
            raise ValueError("Environment contains an unsupported variable reference")
        environment[key] = value
    return environment


def _runner_root(test_root):
    nested = test_root / "pccl-tests"
    return nested if (nested / "run_test.py").is_file() else test_root


def _stage_interpreter(output):
    directory = output / "python-env" / "bin"
    directory.mkdir(parents=True)
    executable = Path(sys.executable).absolute()
    launcher = '#!/bin/sh\nexec ' + shlex.quote(str(executable)) + ' "$@"\n'
    for name in sorted({"python", "python3", "python3.11", executable.name}):
        path = directory / name
        path.write_text(launcher, encoding="utf-8")
        path.chmod(0o755)
    return directory


def _stage_work(work, runner_root, binary_dir, hostfile):
    work.mkdir(parents=True, exist_ok=False)
    for name in ("run_test.py", "run_test_config.py", "unit_test.py"):
        source = runner_root / name
        if source.is_file():
            (work / name).symlink_to(source)
    (work / "build").symlink_to(binary_dir, target_is_directory=True)
    if hostfile is not None:
        (work / "hosts.cfg").symlink_to(hostfile)


def _group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _stop_group(process, grace=0.5):
    """Stop the process group; detached Case processes are cleaned by cgroup recovery."""
    pgid = process.pid
    existed = _group_exists(pgid)
    group_error = None

    def send(sig):
        nonlocal group_error
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
        except PermissionError as error:
            # macOS can reject a signal to a group containing an unreaped
            # zombie. Reap the direct child below before the final check.
            group_error = error

    if existed:
        send(signal.SIGTERM)
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        if _group_exists(pgid):
            send(signal.SIGKILL)
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    process.wait(timeout=2)
    # Reaping the shell does not necessarily reap its background children.
    if _group_exists(pgid):
        send(signal.SIGKILL)
    if group_error is not None and _group_exists(pgid):
        raise OSError(f"Unable to clean process group {pgid}: {group_error}")
    return existed


def _own_cgroup():
    """Only allocate below the runner's own cgroup v2, never a host sibling."""
    membership = next((Path(line[3:]) for line in Path("/proc/self/cgroup").read_text().splitlines()
                       if line.startswith("0::/")), None)
    if membership is None or ".." in membership.parts:
        raise OSError("Cannot identify the runner's own cgroup v2")

    def mount_path(field):
        # mountinfo escapes whitespace and backslashes with octal sequences.
        return Path(re.sub(r"\\(040|011|012|134)", lambda m: chr(int(m[1], 8)), field))

    pid = str(os.getpid())
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, _, right = line.partition(" - ")
        fields = left.split()
        filesystem = right.split()
        if len(fields) < 6 or len(filesystem) < 3 or filesystem[0] != "cgroup2":
            continue
        # Either the mount itself (e.g. a read-only bind) or its backing
        # filesystem can prevent creation of child cgroups.
        if any("ro" in options.split(",") for options in (fields[5], filesystem[2])):
            continue
        mount_root, mount_point = map(mount_path, fields[3:5])
        if not mount_root.is_absolute() or not mount_point.is_absolute() or ".." in mount_point.parts:
            continue
        # Bind mounts may expose a subtree; cgroup namespaces may instead
        # report membership relative to the visible root. Check PID membership
        # before accepting any candidate, including a mount of the leaf itself.
        candidates = [mount_point / membership.relative_to(membership.anchor), mount_point]
        if ".." not in mount_root.parts:
            try:
                candidates.insert(0, mount_point / membership.relative_to(mount_root))
            except ValueError:
                pass
        for parent in dict.fromkeys(candidates):
            try:
                procs = (parent / "cgroup.procs").read_text().split()
            except OSError:
                continue
            if pid in procs:
                return parent
    raise OSError("Cannot identify the runner's own cgroup v2")


def _populated(leaf):
    events = dict(line.split() for line in (leaf / "cgroup.events").read_text().splitlines())
    if events.get("populated") not in ("0", "1"):
        raise ValueError("Missing cgroup population state")
    return events["populated"] == "1"


def _new_local_scope(runtime):
    if "local_cgroup_parent" not in runtime:
        runtime["local_cgroup_parent"] = _own_cgroup()
    return Path(tempfile.mkdtemp(prefix="pccl-case-", dir=runtime["local_cgroup_parent"]))


def _release_scope(leaf):
    # An empty PID list is NOT proof of cleanup. The kernel's hierarchical
    # populated flag includes concurrent forks and live threads. Successful
    # rmdir seals the empty leaf against a launcher that has not joined yet.
    deadline = time.monotonic() + 3
    procs = leaf / "cgroup.procs"
    signalled = False
    signal_errors = {}
    while True:
        if not _populated(leaf):
            try:
                leaf.rmdir()
                return signalled
            except OSError as error:
                if error.errno != errno.EBUSY or time.monotonic() >= deadline:
                    raise
                # An enrolling launcher won the race to the empty leaf.
                continue
        members = procs.read_text().split()
        if time.monotonic() >= deadline:
            failures = {pid: signal_errors[pid] for pid in members if pid in signal_errors}
            raise OSError(f"Case cgroup still populated; visible PIDs: {members}; signal errors: {failures}")
        if members and not (callable(getattr(os, "pidfd_open", None)) and
                            callable(getattr(signal, "pidfd_send_signal", None))):
            raise OSError("Cannot safely signal populated Case cgroup without pidfds")
        for member in set(members):
            if not member.isdecimal() or int(member) <= 0:
                raise ValueError(f"Invalid Case cgroup PID: {member!r}")
            try:
                fd = os.pidfd_open(int(member))
                try:
                    if member in procs.read_text().split():
                        signal.pidfd_send_signal(fd, signal.SIGKILL)
                        signalled = True
                        signal_errors.pop(member, None)
                finally:
                    os.close(fd)
            except ProcessLookupError:
                pass
            except OSError as error:
                signal_errors[member] = str(error)
        time.sleep(0.05)


def _finish_local_case(leaf, process):
    errors = []
    residual = False
    if process is not None and process.returncode is None:
        # This is our direct unreaped child, possibly still before enrollment.
        # Never send to a numeric PID/PGID after wait has recycled the leader.
        try:
            process.kill()
        except ProcessLookupError:
            pass
        except OSError as error:
            errors.append(f"launcher stop: {error}")
        try:
            process.wait(timeout=2)
        except (OSError, subprocess.SubprocessError) as error:
            errors.append(f"launcher reap: {error}")
    # Reaping our own launcher does not require pidfds. Only now check whether
    # there are other members; emptiness and successful rmdir still gate reuse.
    try:
        residual = _release_scope(leaf)
    except (OSError, ValueError) as error:
        errors.insert(0, f"cgroup cleanup: {error}")
    if errors:
        raise OSError("; ".join(errors))
    return residual


def _number(value):
    try:
        result = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("Performance table contains a non-numeric measurement") from error
    if not result.is_finite():
        raise ValueError("Performance table contains a non-finite measurement")
    return str(result)


def parse_performance(text, allow_unsupported=False, skip_malformed=False, allow_single_layout=False):
    """Parse dual-layout tables, with explicitly scoped single-layout support."""
    rows = []
    header = None
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        tokens = line.split()
        if line.startswith("#") and "size" in tokens and "count" in tokens:
            if (len(tokens) != 14 or tokens[1:5] != ["size", "count", "type", "redop"]
                    or tokens[5] != "root" or tokens[6] != tokens[10]
                    or tokens[7:10] != ["algbw", "busbw", "#wrong"]
                    or tokens[11:14] != ["algbw", "busbw", "#wrong"]):
                raise ValueError("Unsupported performance table header")
            header = tokens
            continue
        if not tokens or not re.fullmatch(r"[0-9]+", tokens[0]):
            continue
        if header is None:
            continue
        single_layout = len(tokens) == 9 and allow_single_layout
        if (len(tokens) != 13 and not single_layout) or not re.fullmatch(r"[0-9]+", tokens[1]):
            if skip_malformed:
                continue
            raise ValueError("Truncated or malformed performance table row")
        if skip_malformed and not re.fullmatch(r"-?[0-9]+", tokens[4]):
            continue
        parsed_row = []
        malformed = False
        placements = ((5, "out-of-place"),) if single_layout else ((5, "out-of-place"), (9, "in-place"))
        for offset, current in placements:
            wrong = tokens[offset + 3]
            if not re.fullmatch(r"[0-9]+", wrong) and not (allow_unsupported and wrong == "N/A"):
                if skip_malformed:
                    malformed = True
                    break
                raise ValueError("Performance #wrong value must be numeric")
            if wrong != "N/A" and int(wrong) != 0:
                raise ValueError("Performance data validation reported wrong values")
            try:
                values = (_number(tokens[offset]), _number(tokens[offset + 1]),
                          _number(tokens[offset + 2]))
            except ValueError:
                if skip_malformed:
                    malformed = True
                    break
                raise
            parsed_row.append({"size": tokens[0], "count": tokens[1], "type": tokens[2],
                               "redop": tokens[3], "root": tokens[4], "placement": current,
                               "time_kind": header[6], "time": values[0],
                               "algbw": values[1], "busbw": values[2],
                               "wrong": wrong, "source_line": line_number})
        if malformed:
            continue
        rows.extend(parsed_row)
    if header is None or not rows:
        raise ValueError("Missing performance table or measurements")
    return rows


def _check_result(case, return_code, log_path):
    if return_code != 0:
        raise ValueError(f"Command exited with status {return_code}")
    text = Path(log_path).read_bytes().decode("utf-8", errors="replace")
    if case["check"] in ("validation_summary", "performance") and not SUMMARY.search(text):
        raise ValueError("Missing successful validation summary")
    if case["check"] == "performance":
        return parse_performance(
            text, allow_single_layout=case["suite"] in SINGLE_LAYOUT_PERFORMANCE_SUITES)
    return []


def _write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _result_row(case, status, started, **values):
    row = {"plan": case["plan"], "suite": case["suite"], "name": case["name"],
           "check": case["check"], "status": status,
           "return_code": values.get("return_code"),
           "duration_seconds": round(time.monotonic() - started, 3),
           "error": values.get("error", ""),
           "raw_log": values.get("raw_log", "raw.log")}
    return row


def run_case(case, runtime, interrupted):
    suite = case["suite_spec"]
    timeout = min(suite["timeout"], case.get("timeout_cap_seconds", suite["timeout"]))
    directory = runtime["output"] / case["plan"] / case["suite"] / case["name"]
    work = directory / "work"
    directory.mkdir(parents=True, exist_ok=False)
    log_path = directory / "raw.log"
    started = time.monotonic()
    process = None
    return_code = None
    row = None
    leaf = None
    try:
        bindings = {"test_root": str(runtime["test_root"]), "binary_dir": str(runtime["binary_dir"]),
                    "result_dir": str(directory),
                    "python_env": str(runtime["output"] / "python-env")}
        environment = _expand_environment(
            _environment_file(runtime["input"] / "envs" / suite["env"]), runtime["base_environment"], bindings)
        common_ib_defaults = _uses_common_ib_defaults(case)
        if common_ib_defaults:
            environment["NCCL_IB_ADAPTIVE_ROUTING"] = "1"
            environment["NCCL_IB_OOO_RQ"] = "1"
        # Keep the build ahead of inherited installations while retaining the
        # exported SDK path order after it.
        if suite["nodes"] > 1:
            environment["PCCL_CASE_ID"] = runtime["recovery_id"]
        environment["PATH"] = (str(runtime["binary_dir"]) + os.pathsep
                               + str(runtime["python_bin"]) + os.pathsep + environment.get("PATH", ""))
        if suite["nodes"] > 1:
            environment["PATH"] = str(runtime["test_root"] / "pccl" / ".github" / "xtest" / "cluster-bin") \
                + os.pathsep + environment["PATH"]
        environment["LD_LIBRARY_PATH"] = str(runtime["test_root"] / "lib") + os.pathsep + environment.get(
            "LD_LIBRARY_PATH", "")
        environment["PYTHONUNBUFFERED"] = "1"
        bindings.update(path=_command_binding(environment.get("PATH", "")),
                        ld_library_path=_command_binding(environment.get("LD_LIBRARY_PATH", "")))
        if suite["nodes"] > 1:
            bindings["hostfile"] = _command_binding(str(runtime["hostfile"]))
        if "{mpi_interface}" in case["cmd"]:
            interface = runtime["mpi_interface"]
            if not isinstance(interface, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", interface):
                raise ValueError("This Case requires --mpi-interface with a valid interface name")
            bindings["mpi_interface"] = interface
        command_bindings = {key: _command_binding(value) for key, value in bindings.items()}
        command = _substitute(case["cmd"], command_bindings)
        if runtime["map_nvidia_devices"]:
            allocated = _allocated_devices(environment)
            per_worker = suite["nodes"] > 1
            command, effective, allocated_value = _map_case_devices(
                command, allocated, physical=not per_worker)
            environment["HGGC_VISIBLE_DEVICES"] = allocated_value if not per_worker else effective
            command = "HGGC_VISIBLE_DEVICES=" + allocated_value + " " + command
            path = None
            if per_worker:
                wrappers = _stage_device_wrappers(runtime["test_root"])
                path = str(wrappers) + os.pathsep + environment["PATH"]
                environment["PATH"] = path
                command = command.replace("./build/", str(wrappers) + "/")
                environment["PCCL_LOGICAL_VISIBLE_DEVICES"] = effective
            command = _with_device_environment(command, effective, logical=per_worker, path=path)
        command = _with_pccl_socket_environment(command)
        if common_ib_defaults:
            command = _with_ib_environment(command)
        _stage_work(work, runtime["runner_root"], runtime["binary_dir"], runtime["hostfile"])
        (directory / "command.txt").write_text(command + "\n", encoding="utf-8")
        if suite["nodes"] > 1:
            launcher = runtime["test_root"] / "pccl" / ".github" / "xtest" / "remote_recovery.py"
            popen_command = [sys.executable, str(launcher), "--case-id", runtime["recovery_id"],
                             f"--launch={command}"]
        else:
            try:
                leaf = _new_local_scope(runtime)
            except (OSError, ValueError) as error:
                runtime["local_cleanup_error"] = f"Single-node Case containment unavailable: {error}"
                raise OSError(runtime["local_cleanup_error"]) from error
            # The shell builtin attaches itself before it can spawn the command.
            # Pass the original command as data; preserve its shell semantics.
            enroll = 'printf "0\\n" > "$1/cgroup.procs" || { : > "$3"; exit 125; }; exec /bin/sh -c "$2"'
            popen_command = ["/bin/sh", "-c", enroll, "pccl-case", str(leaf), command, str(directory / "join.failed")]
        with log_path.open("wb") as output:
            process = subprocess.Popen(popen_command, cwd=work, env=environment,
                                       stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + timeout
            while True:
                if interrupted[0] is not None:
                    raise RuntimeError(f"Cancelled by signal {interrupted[0]}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    return_code = process.wait(timeout=min(remaining, 0.1))
                    break
                except subprocess.TimeoutExpired:
                    pass
        if leaf is not None and return_code == 125 and (directory / "join.failed").exists():
            runtime["local_cleanup_error"] = "Single-node Case containment unavailable: launcher could not join cgroup"
            raise OSError(runtime["local_cleanup_error"])
        metrics = _check_result(case, return_code, log_path)
        if metrics:
            with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=METRIC_FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(metrics)
        row = _result_row(case, "PASSED", started, return_code=return_code)
    except subprocess.TimeoutExpired:
        row = _result_row(case, "TIMEOUT", started, return_code=return_code,
                          error=f"Case exceeded {timeout} seconds")
    except RuntimeError as error:
        row = _result_row(case, "CANCELLED" if interrupted[0] else "FAILED", started,
                          return_code=return_code, error=str(error))
    except (OSError, ValueError) as error:
        row = _result_row(case, "FAILED", started, return_code=return_code, error=str(error))
    finally:
        if leaf is not None or process is not None:
            try:
                residual = _finish_local_case(leaf, process) if leaf is not None else _stop_group(process)
                if residual and row is not None and row["status"] == "PASSED":
                    row = _result_row(case, "FAILED", started, return_code=return_code,
                                      error="Command left residual local processes")
            except Exception as error:
                if row is None:
                    # An unexpected execution error is already unwinding. Report
                    # secondary cleanup diagnostics without replacing its traceback.
                    print(f"Case process cleanup also failed: {error}", file=sys.stderr)
                elif not isinstance(error, (OSError, ValueError, subprocess.SubprocessError)):
                    raise
                else:
                    scope = "Single-node process" if suite["nodes"] == 1 else "Multi-node local process"
                    runtime["local_cleanup_error"] = f"{scope} cleanup not confirmed: {error}"
                    row["error"] = "; ".join(filter(None, [row["error"], runtime["local_cleanup_error"]]))
                    if row["status"] == "PASSED":
                        row["status"] = "FAILED"
    # An unexpected exception propagates past this point: never publish a
    # placeholder result or hide the original failure with a write error.
    row["raw_log"] = "raw.log" if log_path.is_file() else ""
    return row


def _publish_case(case, runtime, row, interrupted):
    directory = runtime["output"] / case["plan"] / case["suite"] / case["name"]
    result_path = directory / "result.json"
    _mark_cancelled(row, interrupted[0])
    _write_json(result_path, row)
    # Atomic rename is the Case publication boundary. A cancellation received
    # during the first write must be reflected on disk and in the returned row.
    if _mark_cancelled(row, interrupted[0]):
        _write_json(result_path, row)


def _mark_cancelled(row, signum):
    if signum is None or row["status"] == "CANCELLED":
        return False
    row["error"] = "; ".join(filter(None, [f"Cancelled by signal {signum}", row["error"]]))
    row["status"] = "CANCELLED"
    return True


def _not_run(case, reason):
    return {"plan": case["plan"], "suite": case["suite"], "name": case["name"],
            "check": case["check"], "status": "NOT_RUN", "return_code": None,
            "duration_seconds": 0, "error": reason, "raw_log": ""}


def _remote_recovery(host, script, case_id, *, seal_only=False):
    command = ["timeout", "-k", "2s", "10s", "cluster-exec", host,
               "python3", str(script), "--case-id", case_id]
    if seal_only:
        command.append("--seal-only")
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=15)
    except (OSError, subprocess.SubprocessError, UnicodeError) as error:
        return {"safe": False, "errors": [str(error)]}
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    try:
        report = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        report = {"safe": False,
                  "errors": [f"Invalid remote recovery output: {result.stdout[-500:]}{result.stderr[-500:]}"]}
    if not isinstance(report, dict) or type(report.get("safe")) is not bool:
        report = {"safe": False,
                  "errors": [f"Invalid remote recovery response: {result.stdout[-500:]}{result.stderr[-500:]}"]}
    if result.returncode != 0 and "errors" not in report:
        report["errors"] = [f"Remote recovery exited with {result.returncode}: {result.stderr[-500:]}"]
    if result.returncode != 0:
        report["safe"] = False
    return report


def _hostfile_workers(contents):
    return tuple(fields[0] for line in contents.splitlines()
                 if (fields := line.split()) and not fields[0].startswith("#"))


def _recover_multinode(case, runtime):
    """Seal admission everywhere before draining the Case; never relaunch MPI."""
    hosts = runtime["workers"]
    script = runtime["test_root"] / "pccl" / ".github" / "xtest" / "remote_recovery.py"
    report = {"safe": False, "case_id": runtime["recovery_id"], "workers": {}}
    if not script.is_file():
        report["error"] = "Missing remote recovery helper"
    else:
        case_id = runtime["recovery_id"]
        with ThreadPoolExecutor(max_workers=len(hosts)) as executor:
            seals = list(executor.map(lambda host: _remote_recovery(host, script, case_id, seal_only=True), hosts))
            # Still attempt to seal and clean each worker in the recovery
            # command even if the initial barrier failed on a peer.
            results = executor.map(lambda host: _remote_recovery(host, script, case_id), hosts)
            report["workers"] = dict(zip(hosts, results))
        report["admission"] = dict(zip(hosts, seals))
        report["safe"] = all(worker.get("safe") is True for worker in (*seals, *report["workers"].values()))
    for host, worker in report["workers"].items():
        residual = len(worker.get("remaining", worker.get("before", [])))
        print(f"Remote recovery {host}: safe={worker.get('safe')} candidates={residual}", flush=True)
    if not report["safe"]:
        print("Remote recovery report: " + json.dumps(report, sort_keys=True), flush=True)
    directory = runtime["output"] / case["plan"] / case["suite"] / case["name"]
    _write_json(directory / "recovery.json", report)
    return report["safe"]


def _capture_dmesg(case, runtime):
    """Best-effort kernel diagnostics beside a failed Case's raw log."""
    suite = case["suite_spec"]
    directory = runtime["output"] / case["plan"] / case["suite"] / case["name"]
    try:
        if suite["nodes"] == 1:
            captures = [("dmesg.log", ["dmesg"])]
        else:
            hosts = (runtime["workers"] if "workers" in runtime
                     else _hostfile_workers(Path(runtime["hostfile"]).read_text()))
            captures = [(f"dmesg-worker-{index}.log", ["cluster-ssh", host, "dmesg"])
                        for index, host in enumerate(hosts)]

        def capture(item):
            filename, command = item
            try:
                result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, timeout=15, check=False)
                content = result.stdout
                if result.returncode:
                    content += f"\n[dmesg command exited {result.returncode}]\n".encode()
            except (OSError, subprocess.TimeoutExpired) as error:
                content = f"Unable to capture dmesg: {error}\n".encode()
            return filename, content

        if not captures:
            raise OSError("No workers are available for dmesg capture")
        with ThreadPoolExecutor(max_workers=len(captures)) as executor:
            results = list(executor.map(capture, captures))
        for filename, content in results:
            (directory / filename).write_bytes(content)
    except (OSError, UnicodeError) as error:
        try:
            (directory / "dmesg.log").write_bytes(f"Unable to capture dmesg: {error}\n".encode())
        except OSError:
            pass


def _write_summary(output, rows):
    by_key = {(row["plan"], row["suite"], row["name"]): row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError("Duplicate execution results")
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _write_json(output / "summary.json", {"total": len(rows), "counts": counts})


def run_all(inputs, test_root, binary_dir, output, hostfile=None, base_environment=None, mpi_interface=None,
            *, build_identity, map_nvidia_devices=False):
    test_root = Path(test_root).resolve()
    binary_dir = Path(binary_dir).resolve() if binary_dir else _runner_root(test_root) / "build"
    output = Path(output).resolve()
    hostfile = Path(hostfile).resolve() if hostfile else None
    if not test_root.is_dir() or not binary_dir.is_dir():
        raise ValueError("test_root and binary_dir must be existing directories")
    if output.exists():
        raise ValueError("Output directory already exists")
    node_counts = {case["suite_spec"]["nodes"] for case in inputs["cases"] if case["suite_spec"]["nodes"] > 1}
    workers = ()
    if node_counts and os.environ.get("NODE_RANK", "0") != "0":
        raise ValueError("Multi-node commands may run only on the master/controller")
    if node_counts:
        if hostfile is None or not hostfile.is_file():
            raise ValueError("Multi-node Cases require an allocated hostfile")
        hostfile_contents = hostfile.read_text()
        workers = _hostfile_workers(hostfile_contents)
        if len(workers) != len(set(workers)) or node_counts != {len(workers)}:
            raise ValueError("Allocated hostfile must list one distinct worker per requested node")
        for relative in ("cluster-bin/cluster-ssh", "cluster-bin/cluster-exec",
                         "cluster-bin/cluster_case_ssh.sh", "remote_recovery.py"):
            if not (test_root / "pccl" / ".github" / "xtest" / relative).is_file():
                raise ValueError(f"Multi-node recovery helper is missing: {relative}")
        if any("/run/cluster/bin/" in case["cmd"] for case in inputs["cases"]):
            raise ValueError("Absolute cluster-ssh paths bypass per-Case cgroup ownership")
    output.mkdir(parents=True, exist_ok=False)
    if workers:
        # Launch against the same allocation snapshot used by recovery, even
        # if the original hostfile is replaced after validation.
        hostfile = output / "allocated-hosts.cfg"
        hostfile.write_text(hostfile_contents, encoding="utf-8")
    _write_json(output / "build.json", build_identity)
    runtime = {"test_root": test_root, "binary_dir": binary_dir, "runner_root": _runner_root(test_root),
               "output": output, "hostfile": hostfile, "workers": workers, "input": inputs["directory"],
               "python_bin": _stage_interpreter(output), "mpi_interface": mpi_interface,
               "base_environment": dict(os.environ if base_environment is None else base_environment),
               "map_nvidia_devices": map_nvidia_devices}
    interrupted = [None]

    def cancel(signum, frame):
        interrupted[0] = signum

    previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    handoff_mask = None
    rows = []
    last_executed = None
    ordered = sorted(enumerate(inputs["cases"]),
                     key=lambda item: (item[1]["plan"], item[1]["suite"], item[0]))
    try:
        for _, case in ordered:
            if interrupted[0] is not None:
                rows.append(_not_run(case, "Cancelled before Case start"))
                continue
            multinode = case["suite_spec"]["nodes"] > 1
            if multinode:
                runtime["recovery_id"] = uuid.uuid4().hex
            row = None
            try:
                row = run_case(case, runtime, interrupted)
            finally:
                if multinode:
                    cleanup_error = "Remote process cleanup not confirmed (see recovery.json)"
                    try:
                        recovered = _recover_multinode(case, runtime)
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        recovered = False
                        cleanup_error = f"Remote process cleanup not confirmed: {error}"
                    if not recovered:
                        runtime["local_cleanup_error"] = "; ".join(filter(
                            None, [runtime.get("local_cleanup_error"), cleanup_error]))
                        if row is None:
                            print(cleanup_error, file=sys.stderr)
                        else:
                            row["error"] = "; ".join(filter(None, [row["error"], cleanup_error]))
                            if row["status"] == "PASSED":
                                row["status"] = "FAILED"
            try:
                _publish_case(case, runtime, row, interrupted)
            finally:
                if row["status"] != "PASSED":
                    _capture_dmesg(case, runtime)
            rows.append(row)
            last_executed = case, row
            print(f'[{len(rows)}/{len(inputs["cases"])}] '
                  f'{case["plan"]}/{case["suite"]}/{case["name"]}: {row["status"]}', flush=True)
            if runtime.get("local_cleanup_error"):
                rows.extend(_not_run(remaining, runtime["local_cleanup_error"])
                            for _, remaining in ordered[len(rows):])
                break
        expected = {(case["plan"], case["suite"], case["name"]) for case in inputs["cases"]}
        actual = {(row["plan"], row["suite"], row["name"]) for row in rows}
        if len(rows) != len(inputs["cases"]) or actual != expected:
            raise ValueError("Execution count does not match the selected Cases")
        _write_summary(output, rows)
        # Block signals across the final check and handler handoff. A signal
        # arriving in this window stays pending until the old handlers are back.
        handoff_mask = signal.pthread_sigmask(signal.SIG_BLOCK, previous)
        if last_executed is not None and interrupted[0] is not None:
            # Recovery and result publication still belong to the executor.
            # Restore its mask before spawning any recovery subprocesses.
            signal.pthread_sigmask(signal.SIG_SETMASK, handoff_mask)
            handoff_mask = None
            final_case, last = last_executed
            # Every multi-node Case has already been sealed and drained.
            was_passing = last["status"] == "PASSED"
            if _mark_cancelled(last, interrupted[0]):
                if was_passing:
                    _capture_dmesg(final_case, runtime)
                _write_json(output / last["plan"] / last["suite"] / last["name"] / "result.json", last)
                _write_summary(output, rows)
    finally:
        if handoff_mask is None:
            handoff_mask = signal.pthread_sigmask(signal.SIG_BLOCK, previous)
        try:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, handoff_mask)
    return rows


def _verified_build_identity(inputs, record_path, pccl_revision, pccl_tests_revision, expected_sha):
    """Bind execution results to the archive identity already validated by the workflow.

    The pccl-tests revision comes from the workflow rather than from the export metadata: the
    fixtures are generated once from a pinned mainline runner, while a branch build pairs the
    archive with the pccl-tests revision it actually compiled, and only that value can match the
    record produced by the build job.
    """
    record = artifact_cache.read_record(record_path)
    expected = {"schema_version": 1, "pccl_revision": pccl_revision,
                "pccl_tests_revision": pccl_tests_revision,
                "build_profile": inputs["profile"], "artifact_sha256": expected_sha}
    if record != expected:
        raise ValueError("Build record differs from the selected profile, source or verified archive")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--profile", choices=("standard", "notsm"), required=True)
    parser.add_argument("--nodes", type=int, help="Run only Cases whose Suite requests this node count")
    parser.add_argument("--suite", help="Filter by exact Suite names (comma-separated)")
    parser.add_argument("--test-root", type=Path)
    parser.add_argument("--binary-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--hostfile", type=Path)
    parser.add_argument("--mpi-interface", help="Actual TCP interface for an exported {mpi_interface} binding")
    parser.add_argument("--build-record", type=Path, help="Verified output_PROFILE.build.json from the restored archive")
    parser.add_argument("--pccl-revision", help="PCCL revision verified in the build record")
    parser.add_argument("--pccl-tests-revision",
                        help="pccl-tests revision the verified archive was built with")
    parser.add_argument("--expected-sha256", help="Archive SHA-256 verified in the build record")
    parser.add_argument("--map-nvidia-devices", action="store_true",
                        help="Map Case device selections to the Pod's NVIDIA_VISIBLE_DEVICES allocation")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    try:
        inputs = load_inputs(args.input, args.profile, args.nodes, suite=args.suite)
        if args.validate_only:
            if args.output is not None or args.test_root is not None:
                raise ValueError("--validate-only does not accept execution paths")
            print(json.dumps({"profile": args.profile, "cases": len(inputs["cases"]),
                              "suites": len({(c["plan"], c["suite"]) for c in inputs["cases"]})}, sort_keys=True))
            return 0
        if args.test_root is None or args.output is None:
            raise ValueError("Execution requires --test-root and --output")
        if (args.build_record is None or args.pccl_revision is None
                or args.pccl_tests_revision is None or args.expected_sha256 is None):
            raise ValueError("Execution requires --build-record, --pccl-revision, "
                             "--pccl-tests-revision and --expected-sha256")
        build_identity = _verified_build_identity(
            inputs, args.build_record, args.pccl_revision, args.pccl_tests_revision,
            args.expected_sha256)
        rows = run_all(inputs, args.test_root, args.binary_dir, args.output, args.hostfile,
                       mpi_interface=args.mpi_interface, build_identity=build_identity,
                       map_nvidia_devices=args.map_nvidia_devices)
        return 0 if all(row["status"] == "PASSED" for row in rows) else 1
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
