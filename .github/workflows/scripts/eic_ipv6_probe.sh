#!/usr/bin/env bash
set -euo pipefail
run_key=${PROBE_RUN:-${GITHUB_RUN_ID:-}-${GITHUB_RUN_ATTEMPT:-}}
[[ "$run_key" =~ ^[0-9]+-[0-9]+$ ]]
root_suffix="/devops/$run_key/eic-ipv6-probe"

case "${1:?stage or test required}" in
  stage)
    root="/wl_nas$root_suffix"
    mkdir -p "$root"
    chmod a+rwx "$root"
    scratch=$(mktemp -d)
    trap 'python3 -S -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
    for item in 17422336974:build 17419029775:deps; do
      id=${item%:*}
      part=${item#*:}
      mkdir "$root/$part"
      base="$GITHUB_API_URL/repos/$GITHUB_REPOSITORY/actions/artifacts/$id"
      request() {
        curl -fsSL --connect-timeout 30 --max-time 2400 --retry 2 --retry-all-errors \
          -H "Authorization: Bearer $ARTIFACT_TOKEN" -H 'Accept: application/vnd.github+json' "$@"
      }
      request --output "$scratch/meta.json" "$base"
      request --output "$scratch/artifact.zip" "$base/zip"
      python3 -S - "$scratch/meta.json" "$scratch/artifact.zip" "$root/$part" <<'PY'
import hashlib, json, sys, zipfile
from pathlib import Path
meta, archive_path, dst = map(Path, sys.argv[1:])
record = json.loads(meta.read_text())
if record['expired'] or record['workflow_run']['id'] != 50024636772:
    sys.exit('Incorrect or expired source artifact')
digest = hashlib.sha256()
with archive_path.open('rb') as src:
    for block in iter(lambda: src.read(1024 * 1024), b''):
        digest.update(block)
if 'sha256:' + digest.hexdigest() != record['digest']:
    sys.exit('Source artifact ZIP SHA-256 mismatch')
with zipfile.ZipFile(archive_path) as archive:
    if any(n.startswith('/') or '..' in Path(n).parts for n in archive.namelist()):
        sys.exit('Unsafe ZIP member path')
    archive.extractall(dst)
print(f"Verified {record['name']} ({record['id']})")
PY
    done
    python3 -S -B pccl/.github/xtest/artifact_cache.py validate \
      --directory "$root/build" --profile standard --pccl-revision "$PCCL_REVISION" \
      --pccl-tests-revision "$TESTS_REVISION" --expected-sha256 "$BUNDLE_SHA256"
    chmod -R a+rX "$root/build" "$root/deps"
    ;;
  test)
    root="/mnt/wl_nas$root_suffix"
    cd "$SOURCE_DIR"
    umask 022
    mkdir -p "$root/results"
    publish_results() {
      # Publish regular files only; work directories may hold links into the build.
      find "$root/results" -type d -exec chmod a+rx {} +
      find "$root/results" -type f -exec chmod a+r {} +
      python3 -S -c 'import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)' "$root/output_standard"
    }
    trap publish_results EXIT
    export build_output="$root/output_standard"
    tar -xzf "$root/build/output_standard.tar.gz" -C "$root"
    git config --global --add safe.directory "$build_output/pccl"
    git config --global --add safe.directory "$build_output/pccl-tests"
    test "$(git -C "$build_output/pccl" rev-parse HEAD)" = "$PCCL_REVISION"
    test "$(git -C "$build_output/pccl-tests" rev-parse HEAD)" = "$TESTS_REVISION"
    python3 -m venv /workspace/eic-ipv6-probe-env
    runner=/workspace/eic-ipv6-probe-env/bin/python
    "$runner" -m pip install --disable-pip-version-check --no-index --find-links "$root/deps" \
      -r "$build_output/pccl/.github/xtest/requirements.txt"
    source /usr/local/PPU_SDK/envsetup.sh
    unset PCCL_PATH
    mpi_interface=$(awk '$2 == "00000000" {print $1; exit}' /proc/net/route)
    test -n "$mpi_interface"
    test "$(wc -l < "$CLUSTER_HOSTS_FILE")" -eq 2
    timeout -k 10s 60s mpirun --allow-run-as-root \
      --hostfile "$CLUSTER_HOSTS_FILE" -np 2 -npernode 1 hostname | tee "$root/results/nodes.txt"
    run_cases() {
      local arm=$1 rc=0
      echo "=== $arm: socket family=${NCCL_SOCKET_FAMILY:-unset}, socket interface=${NCCL_SOCKET_IFNAME:-unset}; MPI=$mpi_interface ==="
      "$runner" -B "$build_output/pccl/.github/xtest/run_cases.py" \
        --input "$build_output/pccl/.github/xtest/minimal-csv-oam810e-eic" \
        --profile standard --nodes 2 --map-nvidia-devices \
        --test-root "$build_output" --binary-dir "$build_output/pccl-tests/build" \
        --hostfile "$CLUSTER_HOSTS_FILE" --mpi-interface "$mpi_interface" \
        --build-record "$root/build/output_standard.build.json" --pccl-revision "$PCCL_REVISION" \
        --pccl-tests-revision "$TESTS_REVISION" --expected-sha256 "$BUNDLE_SHA256" \
        --output "$root/results/$arm" || rc=$?
      echo "=== $arm: run_cases exit code $rc ==="
    }
    # Do not carry either alias from the environment into the control arm.
    unset NCCL_SOCKET_FAMILY NCCL_SOCKET_IFNAME PCCL_SOCKET_FAMILY PCCL_SOCKET_IFNAME
    run_cases control
    export NCCL_SOCKET_FAMILY=AF_INET6 NCCL_SOCKET_IFNAME=bond0
    # PCCL_* takes precedence over NCCL_* in PCCL. Keep both names consistent.
    export PCCL_SOCKET_FAMILY="$NCCL_SOCKET_FAMILY" PCCL_SOCKET_IFNAME="$NCCL_SOCKET_IFNAME"
    # Set the test-clone defaults only; never patch the original artifact or the PR.
    "$runner" - "$build_output" <<'PY'
import csv, io, sys
from pathlib import Path
root = Path(sys.argv[1])
wrapper = root / 'pccl-tests/run_test.py'
text = wrapper.read_text()
old = "os.environ['PCCL_SOCKET_IFNAME'] = '^flannel,docker,lo'"
if text.count(old) != 1:
    sys.exit('Expected pinned run_test.py socket default was not found')
wrapper.write_text(text.replace(old, "os.environ.setdefault('PCCL_SOCKET_IFNAME', '^flannel,docker,lo')"))
manifest = root / 'pccl/.github/xtest/minimal-csv-oam810e-eic/standard.csv'
reader = csv.DictReader(io.StringIO(manifest.read_text()))
rows = list(reader)
selected = [r for r in rows if 'ranks_4' in r['name'] and 'nnodes2' in r['name']]
if len(selected) != 2:
    sys.exit(f'Expected exactly two original cases, got {len(selected)}')
case = next(r for r in selected if r['name'] == 'test_op_all_reduce_perf_ranks_4_nnodes2')
if not case['cmd'].startswith('mpirun '):
    sys.exit('Expected direct MPI launch for the op perf case')
case['cmd'] = case['cmd'].replace('mpirun ', 'mpirun -x NCCL_SOCKET_FAMILY -x NCCL_SOCKET_IFNAME '
                                  '-x PCCL_SOCKET_FAMILY -x PCCL_SOCKET_IFNAME ', 1)
# run_cases.py filters the unchanged source rows by nodes=2; keep the manifest structure intact.
with manifest.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
    writer.writeheader()
    writer.writerows(rows)
for row in selected:
    print(f"IPv6 bond0 experiment: {row['name']}", flush=True)
PY
    run_cases ipv6-bond0
    "$runner" - "$root/results" <<'PY'
import csv, sys
from pathlib import Path

root = Path(sys.argv[1])
expected = {
    'test_op_all_reduce_perf_ranks_4_nnodes2',
    'test_op_all_reduce_perf_algo_Ring_proto_LL_redop_sum_ranks_4_datatype_int8_datasize_8MB_iters_10_threads_1_process_2_nnodes2_autodetect_rdma_gdr',
}
results = {}
for arm in ('control', 'ipv6-bond0'):
    with (root / arm / 'results.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected) or {r['name'] for r in rows} != expected:
        sys.exit(f'{arm}: the expected two case results were not collected')
    if any(r['status'] not in {'PASSED', 'FAILED', 'TIMEOUT'} for r in rows):
        sys.exit(f'{arm}: at least one case did not finish execution')
    results[arm] = {r['name']: r['status'] for r in rows}
with (root / 'comparison.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(('case', 'control', 'ipv6-bond0'))
    for name in sorted(expected):
        pair = [results[arm][name] for arm in ('control', 'ipv6-bond0')]
        writer.writerow([name, *pair])
        print(f'{name}: control={pair[0]}, ipv6-bond0={pair[1]}')
PY
    ;;
  *) exit 2 ;;
esac
