#!/bin/bash
# Run inside a disposable Ubuntu worker. Stdout is the directory to export as TMPDIR.
set -euo pipefail

# APT verifies repository signatures after dropping privileges to _apt. Root
# being able to use /tmp doesn't prove the verifier can write there.
stat -Lc '[worker-apt] %n mode=%a uid=%u gid=%g' /tmp /var/tmp >&2 || true
df -h /tmp /var/tmp >&2 || true
dir=$(mktemp -d /var/tmp/pccl-worker-apt.XXXXXXXX)
trap 'rm -rf -- "$dir"' EXIT
chmod 1777 "$dir"
probe=$(runuser -u _apt -- mktemp "$dir/apt-probe.XXXXXXXX")
rm -f -- "$probe"
trap - EXIT
# The worker owns the directory for its lifetime, including later SDK/apt calls.
printf '%s\n' "$dir"
