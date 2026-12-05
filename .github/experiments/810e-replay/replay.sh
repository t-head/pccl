#!/bin/bash
set -euo pipefail
mode=$1
base=$2
# No writes to the original run. The caller supplies a new run/attempt-scoped root.
mkdir -p "$base"
mkdir "$base/$mode"
root="$base/$mode"
mkdir "$root/evidence"
scratch=$(mktemp -d "$root/work.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cd /workspace/source
exp=pccl/.github/experiments/810e-replay
xtest=pccl/.github/xtest
sha=652be077b39982f0781f85e6a4d9b961bb1552a655972daf0f09b838ee8291f4
src=e4a37c2cd9a496a94973c49ff46d96a9e5d4d05f
tests=8ddfe9454aced6b5c8cbd0c485b895e66726f826
cache=/mnt/wl_nas/devops/pccl-artifact-cache-47123791970/cache/standard/$sha
# Pin the actual bytes used for unpacking, not just the original run's record.
mkdir "$scratch/archive"
cp "$cache"/output_standard.{tar.gz,build.json,tar.gz.sha256} "$scratch/archive/"
python3 -SB "$xtest/artifact_cache.py" validate --directory "$scratch/archive" --profile standard \
  --pccl-revision "$src" --pccl-tests-revision "$tests" --expected-sha256 "$sha"
bash pccl/.github/workflows/scripts/stage_for_test_bundle.sh "$scratch/archive" "$scratch/build"
mkdir "$scratch/bin"
case "$mode" in
  memory) binary=collPcclUnitTest; args=() ;;
  ipc) binary=pcclCommAbortTest; : "${CLUSTER_HOSTS_FILE:?}"; [[ $(wc -l < "$CLUSTER_HOSTS_FILE") -eq 2 ]]; args=(--hostfile "$CLUSTER_HOSTS_FILE") ;;
  *) exit 2 ;;
esac
install -m755 "$exp/pre_exec.py" "$scratch/bin/$binary"
# shellcheck disable=SC1091
source /usr/local/PPU_SDK/envsetup.sh
unset PCCL_PATH
iface=$(awk '$2 == "00000000" {print $1; exit}' /proc/net/route)
[[ -n "$iface" && "$NCCL_SOCKET_IFNAME" == "$iface" ]]
if [[ "$mode" == memory ]]; then
  timeout 15 ppu-smi > "$root/evidence/ppu-smi-before.log" 2>&1 || echo 'ppu-smi unavailable; using the rank-local HGGC memory query'
fi
rc=0
python3 -B "$scratch/build/pccl/.github/xtest/run_cases.py" --input replay-input --profile standard \
  --map-nvidia-devices --test-root "$scratch/build" --binary-dir "$scratch/bin" --mpi-interface "$iface" \
  "${args[@]}" --build-record "$scratch/archive/output_standard.build.json" --pccl-revision "$src" \
  --pccl-tests-revision "$tests" --expected-sha256 "$sha" --output "$root/results" || rc=$?
python3 - "$mode" "$root" <<'PY'
import csv, json, sys
from pathlib import Path
mode, root = sys.argv[1], Path(sys.argv[2]); count = 1 if mode == 'memory' else 8
rows = list(csv.DictReader((root/'results/results.csv').open()))
if len(rows) != 1: raise SystemExit('Expected exactly one result')
print('Case outcome:', rows[0]['status'], rows[0]['error'], flush=True)
ranks = [json.loads((root/f'evidence/rank-{r}.json').read_text()) for r in range(count)]
if [r['rank'] for r in ranks] != list(range(count)): raise SystemExit('Incomplete rank evidence')
if mode == 'memory' and len(ranks[0].get('memory', [])) != 4: raise SystemExit('Missing per-device memory measurements')
if mode == 'ipc' and (len({r['host'] for r in ranks}) != 2 or not all(r['env']['HGGC_VISIBLE_DEVICES'] for r in ranks)):
    raise SystemExit('Incomplete two-host device mapping')
print('Verified diagnostic records:', count)
PY
exit "$rc"
