#!/usr/bin/env bash
# Preserve an explicitly selected PCCL socket interface in the staged test clone.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /path/to/pccl-tests/run_test.py" >&2
  exit 2
fi
wrapper=$1
test -f "$wrapper"
python3 - "$wrapper" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding='utf-8')
old = "os.environ['PCCL_SOCKET_IFNAME'] = '^flannel,docker,lo'"
new = "os.environ.setdefault('PCCL_SOCKET_IFNAME', '^flannel,docker,lo')"
if old in text:
    text = text.replace(old, new)
elif new not in text:
    raise SystemExit('Expected PCCL_SOCKET_IFNAME default was not found')
path.write_text(text, encoding='utf-8')
PY
