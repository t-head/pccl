#!/usr/bin/env bash
set -euo pipefail

out=${1:?missing bundle output directory}
: "${ACTIONS_TOKEN:?missing GitHub token}" "${SOURCE_RUN:?missing source run}"
api="$GITHUB_API_URL/repos/$GITHUB_REPOSITORY/actions"
mkdir -p "$out"
scratch=$(mktemp -d "$out/.download.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

request() {
  curl --fail --silent --show-error --location --connect-timeout 30 \
    --max-time 1200 --retry 2 --retry-max-time 1800 --retry-all-errors \
    --header "Authorization: Bearer $ACTIONS_TOKEN" \
    --header 'Accept: application/vnd.github+json' "$@"
}

for variant in A B; do
  name="pr387-bundle-$variant"
  request --output "$scratch/meta.json" "$api/runs/$SOURCE_RUN/artifacts?name=$name"
  read -r artifact digest < <(python3 - "$scratch/meta.json" "$name" <<'PY'
import json, re, sys

with open(sys.argv[1]) as metadata:
    matches = [a for a in json.load(metadata)["artifacts"]
               if a["name"] == sys.argv[2] and not a["expired"]]
if len(matches) != 1:
    raise SystemExit(f"Expected one unexpired {sys.argv[2]} artifact, got {len(matches)}")
artifact = matches[0]
digest = artifact.get("digest") or ""
if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
    raise SystemExit(f"Missing or invalid GitHub digest for {sys.argv[2]}")
print(int(artifact["id"]), digest.split(":", 1)[1])
PY
  )
  echo "Downloading $name (artifact $artifact from run $SOURCE_RUN)"
  request --output "$scratch/bundle.zip" "$api/artifacts/$artifact/zip"
  python3 - "$scratch/bundle.zip" "$scratch/$name" "$digest" <<'PY'
from pathlib import Path
import hashlib
import shutil
import sys
import zipfile

archive_path = Path(sys.argv[1])
actual = hashlib.sha256()
with archive_path.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        actual.update(chunk)
if actual.hexdigest() != sys.argv[3]:
    raise SystemExit(f"GitHub artifact SHA-256 mismatch for {Path(sys.argv[2]).name}")
out = Path(sys.argv[2])
files = {"build-image.txt", "pccl_for_test_hggcrt13_ubuntu24_bundle.tar.gz"}
with zipfile.ZipFile(archive_path) as archive:
    entries = archive.infolist()
    if len(entries) != len(files) or {e.filename for e in entries} != files:
        raise SystemExit("Artifact does not contain exactly the expected bundle and build image files")
    out.mkdir()
    for entry in entries:
        if entry.file_size == 0:
            raise SystemExit(f"Empty artifact file: {entry.filename}")
        with archive.open(entry) as src, (out / entry.filename).open("wb") as dst:
            shutil.copyfileobj(src, dst)
PY
  mv "$scratch/$name" "$out/$name"
  rm -- "$scratch/bundle.zip"
  echo "Verified and extracted $name"
done
