#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for the pcclUnitTest GoogleTest coordinator."""

import io
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest


REPO_ROOT = Path(__file__).resolve().parents[4]
GTEST_SRC = REPO_ROOT / "tests/unit_test/src/gtest"
UNIT_TEST_ROOT = REPO_ROOT / "tests/unit_test"
SETUP_GTEST = REPO_ROOT / "tests/3rd_party/setup_gtest.sh"
DEFAULT_GTEST_DIR = REPO_ROOT / "tests/3rd_party/gtest"


def _resolve_gtest_dir(scratch: Path) -> Path:
    if (DEFAULT_GTEST_DIR / "lib/libgtest.a").is_file() and (
        DEFAULT_GTEST_DIR / "include/gtest/gtest.h"
    ).is_file():
        return DEFAULT_GTEST_DIR
    gtest_dir = scratch / "3rd_party/gtest"
    subprocess.run(["bash", str(SETUP_GTEST), str(gtest_dir)], check=True)
    return gtest_dir


def _build_coordinator(gtest_dir: Path, out_bin: Path, mpi_support: bool) -> None:
    sources = sorted(str(p) for p in GTEST_SRC.glob("*.cc"))
    cmd = [
        os.environ.get("CXX", "g++"),
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Werror",
        "-Wvla",
        f"-I{gtest_dir / 'include'}",
        f"-I{GTEST_SRC}",
    ]
    if mpi_support:
        cmd.append("-DMPI_SUPPORT")
    cmd.extend(sources)
    cmd.extend([str(gtest_dir / "lib/libgtest.a"), "-lpthread", "-o", str(out_bin)])
    subprocess.run(cmd, check=True)


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_file_int(path: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text.isdigit():
                return int(text)
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for integer PID in {path}")


class PcclUnitTestRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="pccl_ut_cpu_reg_")
        cls.root = Path(cls._tmp.name)
        cls.gtest_dir = _resolve_gtest_dir(cls.root)
        cls.bin_mpi = cls.root / "pcclUnitTest_mpi"
        cls.bin_nompi = cls.root / "pcclUnitTest_nompi"
        _build_coordinator(cls.gtest_dir, cls.bin_mpi, mpi_support=True)
        _build_coordinator(cls.gtest_dir, cls.bin_nompi, mpi_support=False)

        cls.mock_dir = cls.root / "mockbin"
        cls.mock_dir.mkdir()
        _write_executable(
            cls.mock_dir / "collPcclUnitTest",
            """#!/usr/bin/env bash
set -euo pipefail
env | grep '^GTEST_' && { echo "LEAKED_GTEST_ENV"; exit 99; } || true
echo "COLL_RAN" >> "${MARKER_FILE:-/dev/null}"
echo "ARGS=$*"
echo "DEV=${HGGC_VISIBLE_DEVICES:-UNSET}"
case "${MOCK_MODE:-pass}" in
  pass)
    exit 0
    ;;
  transient_helper)
    sleep 0.03 </dev/null >/dev/null 2>&1 &
    exit 0
    ;;
  transient_setsid)
    setsid sleep 0.03 </dev/null >/dev/null 2>&1 &
    exit 0
    ;;
  residual)
    sleep 20 </dev/null >/dev/null 2>&1 &
    echo "$!" > "${PID_FILE}"
    exit 0
    ;;
  residual_setsid)
    setsid sleep 20 </dev/null >/dev/null 2>&1 &
    echo "$!" > "${PID_FILE}"
    exit 0
    ;;
  hang)
    python3 -c 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)' &
    echo "$!" > "${PID_FILE}"
    sleep 60
    ;;
  slow)
    sleep 3
    exit 0
    ;;
  bigfail)
    python3 -c 'print("HEAD_MARKER"); print("X" * 90000); print("TAIL_MARKER")'
    exit 1
    ;;
esac
""",
        )
        _write_executable(
            cls.mock_dir / "hggcGraphUnitTest",
            """#!/usr/bin/env bash
set -euo pipefail
env | grep '^GTEST_' && { echo "LEAKED_GTEST_ENV"; exit 99; } || true
echo "GRAPH_RAN" >> "${MARKER_FILE:-/dev/null}"
echo "GRAPH_ARGS=$*"
echo "GRAPH_DEV=${HGGC_VISIBLE_DEVICES:-UNSET}"
exit 0
""",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run(self, binary: Path, args, env_extra=None):
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [str(binary)] + list(args),
            env=env,
            capture_output=True,
            text=True,
        )

    def _base_args(self, cards: int = 2):
        return [
            f"--bin_dir={self.mock_dir}",
            f"--config_root={UNIT_TEST_ROOT}",
            f"--cards={cards}",
        ]

    def test_list_tests_and_help_are_preserved(self) -> None:
        help_res = self._run(self.bin_mpi, ["--help"])
        self.assertEqual(help_res.returncode, 0, help_res.stderr)
        self.assertIn("--allow_skip", help_res.stdout)

        list_res = self._run(self.bin_mpi, ["--gtest_list_tests"])
        self.assertEqual(list_res.returncode, 0, list_res.stderr)
        names = [line.strip() for line in list_res.stdout.splitlines() if line.startswith("  ")]
        self.assertEqual(len(names), 1361)

        # Listing an empty filter still exits 0 without running anything.
        empty_list = self._run(
            self.bin_mpi, ["--gtest_list_tests", "--gtest_filter=Checkin_Typo_*"]
        )
        self.assertEqual(empty_list.returncode, 0, empty_list.stderr)

    def test_launch_host_uses_prebuilt_worker(self) -> None:
        _write_executable(
            self.mock_dir / "launch_race_test.py",
            "#!/bin/sh\ntest \"$*\" = '--run-only pcclLaunchRaceTest'\n",
        )
        res = self._run(self.bin_nompi, [f"--bin_dir={self.mock_dir}", "--gtest_filter=LaunchRace_Host.*"])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("[       OK ] LaunchRace_Host.EnvMatrix", res.stdout)

    def test_launch_order_maps_devices_and_overrides_inherited_settings(self) -> None:
        _write_executable(
            self.mock_dir / "pcclLaunchOrderTest",
            """#!/bin/sh
set -eu
test "$HGGC_VISIBLE_DEVICES" = 4,6
test "$PCCL_LAUNCH_ORDER_IMPLICIT" = "$1"
test "$NCCL_LAUNCH_ORDER_IMPLICIT" = "$1"
test "$PCCL_GRAPH_MIXING_SUPPORT" = 1
echo "LAUNCH_ARGS=$*"
""",
        )
        for name, args in (("GraphOff", "0 graph"), ("GraphOn", "1 graph"), ("MixedOn", "1 mixed")):
            with self.subTest(name=name):
                res = self._run(
                    self.bin_nompi,
                    self._base_args(2) + ["--verbose", f"--gtest_filter=LaunchOrder_2Card.{name}"],
                    env_extra={"HGGC_VISIBLE_DEVICES": "4,6", "PCCL_LAUNCH_ORDER_IMPLICIT": "0",
                               "NCCL_LAUNCH_ORDER_IMPLICIT": "1", "PCCL_GRAPH_MIXING_SUPPORT": "0"},
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(f"LAUNCH_ARGS={args}", res.stdout)

    def test_zero_matched_tests_fails_run(self) -> None:
        xml_path = self.root / "typo.xml"
        res = self._run(
            self.bin_mpi,
            self._base_args(2)
            + [
                "--gtest_filter=Checkin_Typo_*",
                f"--gtest_output=xml:{xml_path}",
            ],
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("no unit tests were executed", res.stderr)
        self.assertTrue(xml_path.is_file())

    def test_unexpected_mpi_skips_fail_unless_allow_skip_is_set(self) -> None:
        # All 10 cases skipped in MPI=0 build -> must fail.
        all_skip = self._run(
            self.bin_nompi,
            self._base_args(4) + ["--gtest_filter=Daily_CommLifecycle_*"],
        )
        self.assertNotEqual(all_skip.returncode, 0)
        self.assertIn("no unit tests were executed", all_skip.stderr)

        # Partial skip (Smoke_Coll passes + Daily_CommLifecycle_2Card skips) -> fails by default.
        partial_skip = self._run(
            self.bin_nompi,
            self._base_args(2)
            + ["--gtest_filter=Smoke_Coll_2Card.*:Daily_CommLifecycle_2Card.*"],
        )
        self.assertNotEqual(partial_skip.returncode, 0)
        self.assertIn("skipped unexpectedly", partial_skip.stderr)

        # Explicit --allow_skip permits partial skip when at least one test executed.
        allowed = self._run(
            self.bin_nompi,
            self._base_args(2)
            + [
                "--allow_skip",
                "--gtest_filter=Smoke_Coll_2Card.*:Daily_CommLifecycle_2Card.*",
            ],
        )
        self.assertEqual(allowed.returncode, 0, allowed.stdout + allowed.stderr)

    def test_transient_helper_exiting_within_grace_passes(self) -> None:
        for mode in ("transient_helper", "transient_setsid"):
            with self.subTest(mode=mode):
                res = self._run(
                    self.bin_mpi,
                    self._base_args(2) + ["--gtest_filter=Smoke_Coll_2Card.*"],
                    env_extra={"MOCK_MODE": mode},
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn("[       OK ] Smoke_Coll_2Card", res.stdout)

    def test_residual_descendants_from_exit_zero_worker_fail_case_and_are_cleaned(self) -> None:
        for mode in ("residual", "residual_setsid"):
            with self.subTest(mode=mode):
                pid_file = self.root / f"{mode}.pid"
                marker_file = self.root / f"{mode}.marker"
                pid_file.unlink(missing_ok=True)
                marker_file.unlink(missing_ok=True)

                res = self._run(
                    self.bin_mpi,
                    self._base_args(2) + ["--gtest_filter=Smoke_*"],
                    env_extra={
                        "MOCK_MODE": mode,
                        "PID_FILE": str(pid_file),
                        "MARKER_FILE": str(marker_file),
                    },
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("left residual descendant process(es)", res.stdout)
                self.assertIn("[  FAILED  ] Smoke_Coll_2Card", res.stdout)
                # Cleanup succeeded (not wedged), so the next case must still run and pass.
                self.assertIn("[       OK ] Smoke_Graph_2Card", res.stdout)
                self.assertIn("GRAPH_RAN", marker_file.read_text(encoding="utf-8"))

                leaked_pid = int(pid_file.read_text(encoding="utf-8").strip())
                self.assertFalse(_pid_alive(leaked_pid), f"Residual pid {leaked_pid} survived")

    def test_device_mapping_sharding_and_log_truncation(self) -> None:
        xml_path = self.root / "devmap.xml"
        res = self._run(
            self.bin_mpi,
            self._base_args(4)
            + [
                "--verbose",
                "--gtest_filter=Daily_Graph_4Card.Simple_2T_dev0_3",
                f"--gtest_output=xml:{xml_path}",
            ],
            env_extra={"HGGC_VISIBLE_DEVICES": "4,5,6,7"},
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("GRAPH_DEV=4,7", res.stdout)
        self.assertTrue(xml_path.is_file())

        # 4-way GTest sharding covers all 39 Checkin 4-card cases without leaking GTEST_* env.
        total_passed = 0
        for shard in range(4):
            s_res = self._run(
                self.bin_mpi,
                self._base_args(4) + ["--gtest_filter=Checkin_*_4Card.*"],
                env_extra={"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": str(shard)},
            )
            self.assertEqual(s_res.returncode, 0, s_res.stdout + s_res.stderr)
            match = re.search(r"\[\s+PASSED\s+\]\s+(\d+)\s+tests", s_res.stdout)
            self.assertIsNotNone(match, s_res.stdout)
            total_passed += int(match.group(1))
        self.assertEqual(total_passed, 39)

        # >64 KiB log output is truncated with head+tail preserved.
        big = self._run(
            self.bin_mpi,
            self._base_args(2) + ["--gtest_filter=Smoke_Coll_2Card.*"],
            env_extra={"MOCK_MODE": "bigfail"},
        )
        self.assertNotEqual(big.returncode, 0)
        self.assertIn("HEAD_MARKER", big.stdout)
        self.assertIn("TAIL_MARKER", big.stdout)
        self.assertIn("bytes truncated", big.stdout)

    def test_timeout_kills_sigterm_ignoring_grandchild_and_sigterm_flushes_xml(self) -> None:
        pid_file = self.root / "hang.pid"
        pid_file.unlink(missing_ok=True)
        res = self._run(
            self.bin_mpi,
            self._base_args(2) + ["--case_timeout=1", "--gtest_filter=Smoke_Coll_2Card.*"],
            env_extra={"MOCK_MODE": "hang", "PID_FILE": str(pid_file)},
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("TIMED OUT", res.stdout)
        gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
        self.assertFalse(_pid_alive(gc_pid), f"Grandchild {gc_pid} survived timeout")

        # SIGTERM flushes XML, cleans up grandchild, and exits 128+15=143.
        sig_pid_file = self.root / "sig.pid"
        sig_xml = self.root / "sig.xml"
        sig_pid_file.unlink(missing_ok=True)
        sig_xml.unlink(missing_ok=True)
        env = os.environ.copy()
        env.update({"MOCK_MODE": "hang", "PID_FILE": str(sig_pid_file)})
        proc = subprocess.Popen(
            [
                str(self.bin_mpi),
                *self._base_args(2),
                "--gtest_filter=Smoke_*",
                f"--gtest_output=xml:{sig_xml}",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            sig_gc = _wait_file_int(sig_pid_file)
            proc.send_signal(signal.SIGTERM)
            stdout, stderr = proc.communicate(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.assertEqual(proc.returncode, 143, stdout + stderr)
        self.assertTrue(sig_xml.is_file())
        self.assertFalse(_pid_alive(sig_gc), f"Grandchild {sig_gc} survived SIGTERM")

    def test_subreaper_failure_and_wedged_descendant_via_preload(self) -> None:
        fail_prctl_c = self.root / "fail_prctl.c"
        fail_prctl_so = self.root / "fail_prctl.so"
        fail_prctl_c.write_text(
            """#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdarg.h>
#include <stddef.h>
#include <sys/prctl.h>
int prctl(int option, ...) {
  if (option == PR_SET_CHILD_SUBREAPER) { errno = EPERM; return -1; }
  static int (*real_prctl)(int, unsigned long, unsigned long, unsigned long, unsigned long) = NULL;
  if (!real_prctl) real_prctl = dlsym(RTLD_NEXT, "prctl");
  va_list ap; va_start(ap, option);
  unsigned long a2 = va_arg(ap, unsigned long), a3 = va_arg(ap, unsigned long),
                a4 = va_arg(ap, unsigned long), a5 = va_arg(ap, unsigned long);
  va_end(ap);
  return real_prctl(option, a2, a3, a4, a5);
}
""",
            encoding="utf-8",
        )
        subprocess.run(
            ["gcc", "-shared", "-fPIC", str(fail_prctl_c), "-ldl", "-o", str(fail_prctl_so)],
            check=True,
        )

        # --gtest_list_tests still succeeds when prctl fails.
        listed = self._run(
            self.bin_mpi, ["--gtest_list_tests"], env_extra={"LD_PRELOAD": str(fail_prctl_so)}
        )
        self.assertEqual(listed.returncode, 0, listed.stderr)

        # Executing tests aborts before launching any worker.
        marker = self.root / "prctl_marker.txt"
        marker.unlink(missing_ok=True)
        failed = self._run(
            self.bin_mpi,
            self._base_args(2) + ["--gtest_filter=Smoke_*"],
            env_extra={"LD_PRELOAD": str(fail_prctl_so), "MARKER_FILE": str(marker)},
        )
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("prctl(PR_SET_CHILD_SUBREAPER) failed", failed.stderr)
        self.assertFalse(marker.exists())

        # Simulated D-state descendant fails case, marks device wedged, and skips remaining cases.
        fail_reap_c = self.root / "fail_reap.c"
        fail_reap_so = self.root / "fail_reap.so"
        fail_reap_c.write_text(
            """#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <sys/wait.h>
pid_t waitpid(pid_t pid, int* status, int options) {
  static pid_t (*real_waitpid)(pid_t, int*, int) = NULL;
  if (!real_waitpid) real_waitpid = dlsym(RTLD_NEXT, "waitpid");
  if (pid == -1 && (options & WNOHANG)) return 0;
  return real_waitpid(pid, status, options);
}
""",
            encoding="utf-8",
        )
        subprocess.run(
            ["gcc", "-shared", "-fPIC", str(fail_reap_c), "-ldl", "-o", str(fail_reap_so)],
            check=True,
        )
        marker2 = self.root / "reap_marker.txt"
        marker2.unlink(missing_ok=True)
        wedged = self._run(
            self.bin_mpi,
            self._base_args(2) + ["--gtest_filter=Smoke_*"],
            env_extra={"LD_PRELOAD": str(fail_reap_so), "MARKER_FILE": str(marker2)},
        )
        self.assertEqual(wedged.returncode, 86, wedged.stdout + wedged.stderr)
        self.assertIn("Descendant process(es) survived SIGKILL", wedged.stdout)
        self.assertIn("[  SKIPPED ] Smoke_Graph_2Card", wedged.stdout)
        self.assertNotIn("GRAPH_RAN", marker2.read_text(encoding="utf-8"))

    def test_total_timeout_fails_once_and_skips_remaining_without_launching(self) -> None:
        marker = self.root / "budget.marker"
        marker.unlink(missing_ok=True)
        res = self._run(
            self.bin_mpi,
            self._base_args(2)
            + [
                "--total_timeout=6",
                "--gtest_filter=Smoke_Coll_2Card.*:Checkin_Coll_2Card.*",
            ],
            env_extra={"MOCK_MODE": "slow", "MARKER_FILE": str(marker)},
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("total timeout budget (6s) exhausted", res.stdout)
        self.assertIn("[  FAILED  ]", res.stdout)
        self.assertIn("[  SKIPPED ]", res.stdout)
        # Only the first worker launched (3s); remaining cases stopped before launching.
        self.assertEqual(marker.read_text(encoding="utf-8").splitlines(), ["COLL_RAN"])

    def test_setup_gtest_preserves_unmanaged_external_dir(self) -> None:
        ext_root = self.root / "external_prefix_parent"
        ext_dir = ext_root / "custom_gtest"
        sentinel = ext_dir / "lib64/sentinel"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_text("keep-me\n", encoding="utf-8")

        res = subprocess.run(
            ["bash", str(SETUP_GTEST), str(ext_dir)],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Refusing to modify an unmanaged directory", res.stderr)
        self.assertTrue(sentinel.is_file())
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep-me\n")
        self.assertFalse((ext_root / "download").exists())
        self.assertFalse((ext_root / ".gtest.lock").exists())

        # Installing into a fresh path must also preserve any pre-existing sibling source tree.
        sib_root = self.root / "sibling_source_root"
        sib_sentinel = sib_root / "download/googletest-1.14.0/sentinel"
        sib_sentinel.parent.mkdir(parents=True)
        sib_sentinel.write_text("keep-sibling\n", encoding="utf-8")

        tarball = sib_root / "download/googletest-1.14.0.tar.gz"
        stub_files = {
            "googletest-1.14.0/CMakeLists.txt": (
                "cmake_minimum_required(VERSION 3.10)\n"
                "project(stub_gtest LANGUAGES CXX)\n"
                "set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)\n"
                "add_library(gtest STATIC gtest.cc)\n"
            ),
            "googletest-1.14.0/gtest.cc": "int pccl_stub_gtest() { return 0; }\n",
            "googletest-1.14.0/googletest/include/gtest/gtest.h": "// stub header\n",
        }
        with tarfile.open(tarball, "w:gz") as archive:
            for name, content in stub_files.items():
                data = content.encode("utf-8")
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))

        fresh_dir = sib_root / "fresh"
        install_res = subprocess.run(
            ["bash", str(SETUP_GTEST), str(fresh_dir)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(install_res.returncode, 0, install_res.stdout + install_res.stderr)
        self.assertTrue((fresh_dir / "lib/libgtest.a").is_file())
        self.assertTrue((fresh_dir / "include/gtest/gtest.h").is_file())
        self.assertTrue((fresh_dir / ".pccl_gtest_managed").is_file())
        self.assertTrue(sib_sentinel.is_file())
        self.assertEqual(sib_sentinel.read_text(encoding="utf-8"), "keep-sibling\n")
        self.assertEqual(list(sib_root.glob(".gtest-build.*")), [])
        self.assertEqual(list(sib_root.glob(".gtest-stage.*")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
