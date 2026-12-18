#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
umask 022
repo=/workspace/source/pccl
xtest="$repo/.github/xtest"
lists="$xtest/test_lists"
work="$AB_ROOT/ab-work/$AB_GROUP"
results="$AB_ROOT/ab-results/$AB_GROUP"
mkdir -p "$work" "$results"
chmod a+rwx "$results"
trap 'python3 - "$work" <<"PY"
import pathlib, shutil, sys
p = pathlib.Path(sys.argv[1]); shutil.rmtree(p)
PY' EXIT

source /usr/local/PPU_SDK/envsetup.sh
unset PCCL_PATH
mpi_interface=$(awk '$2 == "00000000" {print $1; exit}' /proc/net/route)
test "$mpi_interface" = "$NCCL_SOCKET_IFNAME"
case "$AB_GROUP" in
  single) nodes=1; suites=op_perf_shm_single_node_suite ;;
  same-rack-2n) nodes=2; suites=op_perf_shm_multi_nodes2_suite,op_perf_rdma_shm_multi_nodes2_suite ;;
  cross-rack-2n) nodes=2; suites=op_perf_shm_2_rack_icn8_suite ;;
  cross-rack-4n) nodes=4; suites=op_perf_shm_2_rack_icn16_suite ;;
  *) exit 2 ;;
esac
args=()
if [ "$nodes" != 1 ]; then
  test "$(wc -l < "$CLUSTER_HOSTS_FILE")" -eq "$nodes"
  args+=(--hostfile "$CLUSTER_HOSTS_FILE")
  # The runtime files are 0600. Copy the contents, not the private file mode.
  cat "$CLUSTER_HOSTS_FILE" > "$results/hosts.txt"
  if [ -f "$CLUSTER_NODES_FILE" ]; then
    cat "$CLUSTER_NODES_FILE" > "$results/nodes.txt"
  fi
fi
{
  hostname
  printf 'cards=%s\ninterface=%s\n' "$NVIDIA_VISIBLE_DEVICES" "$mpi_interface"
  mpirun --version
  rdma link show
} > "$results/environment.txt"

# Identical test fixture and common benchmark executable for both library builds.
python3 -S -B "$xtest/generate_cases.py" \
  --definition "$lists/op_perf_shm.json" --definition "$lists/op_perf_rdma_shm.json" \
  --definition "$lists/op_perf_shm_2_rack.json" --suites "$lists/suites.json" --env-root "$lists/envs" \
  --profile full --source-revision "$BASE_SHA" --runner-revision "$TESTS_SHA" --output "$work/cases"
for v in A B; do
  rev=$BASE_SHA; if [ "$v" = B ]; then rev=$PATCH_SHA; fi
  digest=$(cat "$AB_ROOT/ab-digest-$v")
  cache="$AB_ROOT/cache/standard/$digest"
  python3 -S -B "$xtest/artifact_cache.py" validate --directory "$cache" --profile standard \
    --pccl-revision "$rev" --pccl-tests-revision "$TESTS_SHA" --expected-sha256 "$digest"
  bash "$repo/.github/workflows/scripts/stage_for_test_bundle.sh" "$cache" "$work/$v"
  readlink -f "$work/$v/lib/libpccl.so"
  sha256sum "$work/$v/lib/libpccl.so" >> "$results/libraries.txt"
done
if cmp -s "$work/A/lib/libpccl.so" "$work/B/lib/libpccl.so"; then
  echo 'Baseline and patch libraries are identical; aborting comparison' >&2; exit 1
fi
binaries="$work/A/pccl_build/multi_process"
for v in A B; do
  for op in all_gather all_reduce alltoall broadcast gather reduce reduce_scatter scatter sendrecv; do
    library=$(LD_LIBRARY_PATH="$work/$v/lib:$LD_LIBRARY_PATH" ldd "$binaries/${op}_perf" | awk '/libpccl\.so/ {print $3; exit}')
    [[ "$library" == "$work/$v/lib/"* ]]
    printf '%s %s %s\n' "$v" "$op" "$library" >> "$results/libraries.txt"
  done
done
rc=0
for pair in 1 2 3; do
  variants=(A B); if [ "$pair" = 2 ]; then variants=(B A); fi
  for v in "${variants[@]}"; do
    rev=$BASE_SHA; if [ "$v" = B ]; then rev=$PATCH_SHA; fi
    digest=$(cat "$AB_ROOT/ab-digest-$v")
    cache="$AB_ROOT/cache/standard/$digest"
    output="$results/$pair-$v"
    python3 -B "$xtest/run_cases.py" --input "$work/cases" --profile standard --nodes "$nodes" --suite "$suites" \
      --test-root "$work/$v" --binary-dir "$binaries" --map-nvidia-devices --mpi-interface "$mpi_interface" \
      --build-record "$cache/output_standard.build.json" --pccl-revision "$rev" --pccl-tests-revision "$TESTS_SHA" \
      --expected-sha256 "$digest" --output "$output" "${args[@]}" || rc=1
    test -f "$output/results.csv" || exit 1
    if grep -Eq ',(NOT_RUN|CANCELLED),' "$output/results.csv"; then exit 1; fi
  done
done
exit "$rc"
