#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the for-test bundle contract and adapt it to the daily NAS cache."""

import argparse
import json
from pathlib import Path
import tarfile

import artifact_cache


NAME = "pccl_for_test_hggcrt13_ubuntu24_bundle"
MANIFEST = "for-test-build.json"
BINARY_DIR = "pccl_build/multi_process"
BINARIES = (
    "all_gather_perf", "all_reduce_perf", "alltoall_perf", "broadcast_perf",
    "gather_perf", "hypercube_perf", "reduce_perf", "reduce_scatter_perf",
    "scatter_perf", "sendrecv_perf",
    "collPcclUnitTest", "hggcGraphUnitTest", "pcclCommAbortTest", "pcclCommGrowTest",
    "pcclCommRevokeTest", "pcclCommShrinkTest", "pcclCommMemManagerTest",
    "pcclSymkGroupTest", "graphSearchTest",
    "ginGetBW_perf", "ginGetLatency_ping_perf", "ginPutBW_perf",
    "ginPutLatency_ping_perf", "ginPutLatency_pingPong_perf", "ginSignalBW_perf",
    "ginSignalLatency_ping_perf", "ginSignalLatency_pingPong_perf",
)
REQUIRED_FILES = (
    "comm-internal-testbox/tests/pccl-tests/run_test.py",
    "comm-internal-testbox/tests/pccl-tests/run_test_config.py",
    "pccl/.github/xtest/run_cases.py", "pccl/.github/xtest/artifact_cache.py",
    "pccl/.github/xtest/requirements.txt", "pccl/.github/xtest/remote_recovery.py",
    "pccl/.github/workflows/scripts/configure_eic_ipv6.sh",
)
REQUIRED_EXECUTABLES = tuple(f"{BINARY_DIR}/{name}" for name in BINARIES) + (
    "pccl/.github/xtest/device_map_exec.sh", "pccl/.github/xtest/cluster-bin/cluster-ssh",
    "pccl/.github/xtest/cluster-bin/cluster-exec", "pccl/.github/xtest/cluster-bin/cluster_case_ssh.sh",
)


def identity(pccl_revision, pccl_tests_revision, pccl_tests_branch):
    if not all(isinstance(sha, str) and artifact_cache.HEX40.fullmatch(sha)
               for sha in (pccl_revision, pccl_tests_revision)):
        raise ValueError("Invalid for-test source revision")
    if (not isinstance(pccl_tests_branch, str) or not pccl_tests_branch
            or not pccl_tests_branch.isprintable()):
        raise ValueError("Invalid for-test pccl-tests branch")
    return {"pccl_revision": pccl_revision, "pccl_tests_revision": pccl_tests_revision,
            "pccl_tests_branch": pccl_tests_branch}


def read_bundle(archive):
    """Check the uploaded tarball without unpacking or running its contents."""
    required = set(REQUIRED_FILES + REQUIRED_EXECUTABLES + (MANIFEST, "pccl_build/lib/libpccl.so"))
    found = set()
    record = None
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            name = member.name.removeprefix("./")
            if name not in required:
                continue
            if name in found:
                raise ValueError(f"Duplicate for-test bundle entry: {name}")
            found.add(name)
            if name == "pccl_build/lib/libpccl.so" and member.issym():
                continue
            if not member.isfile() or not member.size:
                raise ValueError(f"For-test bundle entry is not a non-empty file: {name}")
            if name in REQUIRED_EXECUTABLES and not member.mode & 0o111:
                raise ValueError(f"For-test bundle entry is not executable: {name}")
            if name == MANIFEST:
                if member.size > 4096:
                    raise ValueError("For-test manifest is too large")
                with bundle.extractfile(member) as stream:
                    record = json.load(stream)
    if missing := required - found:
        raise ValueError(f"For-test bundle is missing: {', '.join(sorted(missing))}")
    if not isinstance(record, dict) or set(record) != {"pccl_revision", "pccl_tests_revision", "pccl_tests_branch"}:
        raise ValueError("Unexpected for-test manifest fields")
    return identity(**record)


def prepare_cache(download):
    archive, record_path, checksum_path = artifact_cache.paths(download, "standard")
    # Rename, do not repackage: the NAS cache and reports use the digest of the actual for-test tarball.
    (download / f"{NAME}.tar.gz").rename(archive)
    manifest = read_bundle(archive)
    pccl, tests = manifest["pccl_revision"], manifest["pccl_tests_revision"]
    record = artifact_cache.create_record(archive, pccl, tests, "standard")
    digest = record["artifact_sha256"]
    artifact_cache.write_record(record_path, record)
    checksum_path.write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    return {**manifest, "artifact_sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    manifest = subparsers.add_parser("manifest")
    manifest.add_argument("--pccl-revision", required=True)
    manifest.add_argument("--pccl-tests-revision", required=True)
    manifest.add_argument("--pccl-tests-branch", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--download", type=Path, required=True)
    for command in (manifest, prepare):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.operation == "manifest":
            record = identity(args.pccl_revision, args.pccl_tests_revision, args.pccl_tests_branch)
            args.output.write_text(json.dumps(record) + "\n", encoding="utf-8")
        else:
            record = prepare_cache(args.download)
            with args.output.open("a", encoding="utf-8") as output:
                for key, value in record.items():
                    print(f"{key}={value}", file=output)
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
