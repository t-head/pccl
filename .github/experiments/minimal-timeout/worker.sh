#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 022
cd /workspace/source
export PROBE_HEAD=$1
run=$2; attempt=$3
[[ $run =~ ^[0-9]+$ && $attempt =~ ^[0-9]+$ && $PROBE_HEAD =~ ^[0-9a-f]{40}$ ]]
export PROBE_EVIDENCE=/mnt/wl_nas/devops/pccl-810e-timeout-smoke-$run-$attempt
mkdir "$PROBE_EVIDENCE"
scratch=$(mktemp -d /tmp/pccl-timeout-smoke.XXXXXX)
# Scratch is local to this disposable Pod; evidence is on the run-owned mount.
export ARCHIVE_SHA=3f5791e10a3e1f3476fe4564fc37ad572e5dcb8e18407692fe1b220e9d1ab748
export LIB_SHA=664b7768a08520eee8039885a6333719e73f7d5d
export BENCH_SHA=8ddfe9454aced6b5c8cbd0c485b895e66726f826
cache=/mnt/wl_nas/devops/pccl-artifact-cache-47654969418/cache/standard/$ARCHIVE_SHA
mkdir "$scratch/archive"
cp "$cache"/output_standard.{tar.gz,build.json,tar.gz.sha256} "$scratch/archive/"
xtest=/workspace/source/pccl/.github/xtest
export PROBE_SCRIPT=/workspace/source/pccl/.github/experiments/minimal-timeout/probe.py
python3 -SB "$xtest/artifact_cache.py" validate --directory "$scratch/archive" --profile standard --pccl-revision "$LIB_SHA" --pccl-tests-revision "$BENCH_SHA" --expected-sha256 "$ARCHIVE_SHA"
bash pccl/.github/workflows/scripts/stage_for_test_bundle.sh "$scratch/archive" "$scratch/build"
export PROBE_BINARY="$scratch/build/pccl_build/multi_process/alltoall_perf"
test -x "$PROBE_BINARY"
# shellcheck disable=SC1091
source /usr/local/PPU_SDK/envsetup.sh
export HPN_SDK_URL=https://zone-ci.oss-cn-hangzhou.aliyuncs.com/hpn-sdk/2.1.3/hpnsdk2.1.3-ubuntu2404-202611121836-x86_64.bin
bash pccl/.github/workflows/scripts/install_hpn_sdk.sh > "$PROBE_EVIDENCE/hpn.log" 2>&1
ulimit -l unlimited
ulimit -s 65536
unset PCCL_PATH
iface=$(awk '$2 == "00000000" {print $1; exit}' /proc/net/route)
test -n "$iface"
export NCCL_SOCKET_IFNAME="$iface" OMPI_MCA_oob_tcp_if_include="$iface" OMPI_MCA_btl_tcp_if_include="$iface"
export PCCL_ALGO=Ring PCCL_PROTO=Simple HWLOC_COMPONENTS=-gl OMPI_MCA_orte_keep_fqdn_hostnames=1
sha256sum --check candidate.sha256
export PROBE_NATIVE="$scratch/native-probe" PROBE_TEST_ROOT="$scratch/build"
# The release image exposes HGGC headers and wrappers in the SDK root used by PCCL builds.
for sdk in "${PPU_SDK:-}" "${PPU_HOME:-}/PPU_SDK" /usr/local/PPU_SDK/PPU_SDK /usr/local/PPU_SDK; do
  if [[ -f "$sdk/include/hggc_runtime.h" && -f "$sdk/lib/libhggc_wrapper.so" ]]; then break; fi
done
test -f "$sdk/include/hggc_runtime.h" && test -f "$sdk/lib/libhggc_wrapper.so" || { echo 'HGGC headers or wrapper missing'; exit 1; }
c++ -std=c++17 -O1 -I"$sdk/include" pccl/.github/experiments/minimal-timeout/device_probe.cc \
  -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -lhggc_wrapper -lhg_wrapper -pthread -o "$PROBE_NATIVE" \
  > "$PROBE_EVIDENCE/compile.log" 2>&1 || { head -40 "$PROBE_EVIDENCE/compile.log"; exit 1; }
# These tests require actual kernel containment; never accept the CPU test double here.
(cd "$xtest" && PYTHONPATH="$(dirname "$PROBE_SCRIPT")" PCCL_TEST_REQUIRE_CASE_CGROUP=1 python3 -SB -W error::ResourceWarning -m unittest -v \
    test_run_cases.CsvRunnerTests.test_background_process_fails_case_but_not_the_next_one \
    test_run_cases.CsvRunnerTests.test_detached_forking_worker_is_gone_before_next_case \
    test_run_cases.CsvRunnerTests.test_capped_timeout_reaps_runner_subgroup_before_next_case \
    test_run_cases.CsvRunnerTests.test_timed_out_zombie_leader_with_live_worker_releases_lock \
    test_run_cases.CsvRunnerTests.test_cancellation_during_publication_consistent_with_summary_and_exit \
    test_run_cases.CsvRunnerTests.test_late_multinode_cancel_recovers_each_worker_exactly_once \
    test_run_cases.CsvRunnerTests.test_real_scope_probe_checks_both_pidfd_apis_and_syscall_permissions \
    review_smoke.DirectChildSmoke.test_real_cgroup_without_pidfds) \
    2>&1 | tee "$PROBE_EVIDENCE/cgroup-regressions.log"
python3 -B "$PROBE_SCRIPT" preflight
rc=0
python3 -B "$(dirname "$PROBE_SCRIPT")/trace_executor.py" --input prepared/groups/g001 --profile standard --map-nvidia-devices \
  --test-root "$scratch/build" --binary-dir "$(dirname "$PROBE_BINARY")" --build-record "$scratch/archive/output_standard.build.json" \
  --pccl-revision "$LIB_SHA" --pccl-tests-revision "$BENCH_SHA" --expected-sha256 "$ARCHIVE_SHA" --output "$PROBE_EVIDENCE/results" || rc=$?
if [[ $rc == 2 ]]; then echo "Stopped before any further Case; see per-Case results and cleanup diagnostics"; exit 2; fi
[[ $rc == 1 ]] || { echo "Expected executor status 1 for the intentional timeout; got $rc"; exit 1; }
python3 -B "$PROBE_SCRIPT" gate
