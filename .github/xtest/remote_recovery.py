#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Own and clean processes belonging to one execution group's cgroup."""

import argparse
from contextlib import contextmanager
import errno
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import stat
import time


CASE_ID = re.compile(r"[a-f0-9]{32}\Z")
ADMISSION_ROOT = "/tmp/pccl-case-admission"


@contextmanager
def _admission(case_id, state_root):
    if not CASE_ID.fullmatch(case_id):
        raise ValueError("Invalid recovery Case ID")
    root = Path(state_root)
    root.mkdir(mode=0o700, exist_ok=True)
    # Never unlink the lock/state file while this worker exists. Delayed
    # launch requests must see the same inode and its sealed state.
    fd = os.open(root / case_id, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        deadline = time.monotonic() + 2
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out acquiring Case admission lock")
                time.sleep(0.05)
        yield fd
    finally:
        os.close(fd)


def seal(case_id, state_root=ADMISSION_ROOT):
    with _admission(case_id, state_root) as fd:
        if os.pwrite(fd, b"1", 0) != 1:
            raise OSError("Could not seal Case admission")


def _pids(path):
    members = [int(value) for value in path.read_text().split()]
    if any(pid <= 0 for pid in members):
        raise ValueError("Invalid PID in recovery cgroup")
    return members


def _kill(path):
    # Do not try to create a kernel control file on older workers.
    fd = os.open(path / "cgroup.kill", os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="ascii") as stream:
        stream.write("1\n")


def _populated(path):
    events = dict(line.split() for line in (path / "cgroup.events").read_text().splitlines())
    if events.get("populated") not in ("0", "1"):
        raise ValueError("Missing recovery cgroup population state")
    return events["populated"] == "1"


def _signal_members(procs, members):
    if members and not (callable(getattr(os, "pidfd_open", None)) and
                        callable(getattr(signal, "pidfd_send_signal", None))):
        raise OSError("Cannot safely signal recovery cgroup members without pidfds")
    errors = []
    for pid in dict.fromkeys(members):
        try:
            fd = os.pidfd_open(pid)
            try:
                # Never signal a recycled numeric PID or a process that was
                # not in this cgroup when we pinned its identity.
                if pid in _pids(procs):
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
            finally:
                os.close(fd)
        except ProcessLookupError:
            pass
        except (OSError, ValueError) as error:
            errors.append(f"PID {pid}: {error}")
    return errors


def launch(case_id, command, cgroup_root="/sys/fs/cgroup", state_root=ADMISSION_ROOT):
    """Exec a controller-side Case after assigning this process to its cgroup.

    subprocess.Popen(start_new_session=True) establishes the process group before
    this helper runs, so the PID and process-group ID remain stable across exec.
    """
    with _admission(case_id, state_root) as fd:
        if os.pread(fd, 1, 0):
            raise ValueError("Case admission is sealed")
        directory = Path(cgroup_root) / f"pccl-recovery-{case_id}"
        directory.mkdir(mode=0o755, exist_ok=True)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Recovery cgroup is not a real directory")
        procs = os.open(directory / "cgroup.procs", os.O_WRONLY)
        with os.fdopen(procs, "w", encoding="ascii") as stream:
            stream.write(f"{os.getpid()}\n")
    os.execv("/bin/sh", ["/bin/sh", "-c", command])


def recover(case_id, cgroup_root="/sys/fs/cgroup", sleeper=time.sleep, *, state_root=ADMISSION_ROOT):
    report = {"case_id": case_id, "before": [], "remaining": [], "safe": False, "errors": []}
    member_errors = {}
    if not CASE_ID.fullmatch(case_id):
        report["errors"].append("Invalid recovery Case ID")
        return report
    directory = Path(cgroup_root) / f"pccl-recovery-{case_id}"
    procs = directory / "cgroup.procs"
    try:
        seal(case_id, state_root)
        try:
            mode = directory.lstat().st_mode
        except FileNotFoundError:
            report["safe"] = True
            return report
        if not stat.S_ISDIR(mode):
            raise ValueError("Recovery cgroup is not a real directory")
        report["before"] = report["remaining"] = _pids(procs)
        deadline = time.monotonic() + 3
        use_pidfds = False
        while True:
            if not _populated(directory):
                try:
                    directory.rmdir()
                except OSError as error:
                    if error.errno != errno.EBUSY:
                        raise
                else:
                    report.update(safe=not member_errors, remaining=[])
                    return report
            report["remaining"] = _pids(procs)
            if time.monotonic() >= deadline:
                raise OSError("Recovery cgroup could not be emptied and removed")
            if not use_pidfds:
                try:
                    _kill(directory)
                except OSError as error:
                    if error.errno not in (errno.ENOENT, errno.EOPNOTSUPP):
                        raise
                    use_pidfds = True
            if use_pidfds:
                member_errors.update(dict.fromkeys(_signal_members(procs, report["remaining"])))
            sleeper(0.05)
    except (OSError, ValueError) as error:
        report["errors"].append(str(error))
    finally:
        report["errors"].extend(member_errors)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--cgroup-root", default="/sys/fs/cgroup")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seal-only", action="store_true", help="Close admission without draining members")
    mode.add_argument("--launch", metavar="COMMAND",
                        help="Assign this process to the Case cgroup and exec COMMAND via /bin/sh")
    args = parser.parse_args()
    if args.launch is not None:
        try:
            launch(args.case_id, args.launch, args.cgroup_root)
        except (OSError, ValueError) as error:
            parser.exit(1, f"Unable to launch Case in its recovery cgroup: {error}\n")
        raise AssertionError("os.execv returned unexpectedly")
    if args.seal_only:
        try:
            seal(args.case_id)
        except (OSError, ValueError) as error:
            print(json.dumps({"safe": False, "errors": [str(error)]}))
            return 1
        print(json.dumps({"safe": True}))
        return 0
    report = recover(args.case_id, args.cgroup_root)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["safe"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
