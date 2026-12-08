#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$source_dir/../../.." && pwd)
pccl_home=${PCCL_HOME:-$repo_root/build}
if [[ ! -r "$pccl_home/include/pccl.h" || ! -r "$pccl_home/lib/libpccl.so" ]]; then
  echo "Missing PCCL headers or library in $pccl_home. Build PCCL first or set PCCL_HOME." >&2
  exit 1
fi
pccl_home=$(cd "$pccl_home" && pwd)
sdk=${PPU_SDK:-/usr/local/PPU_SDK}
ppu_inc=("$sdk/include")
ppu_lib=("$sdk/lib")
if [[ -n ${PPU_INC:-} ]]; then read -r -a ppu_inc <<< "$PPU_INC"; fi
if [[ -n ${PPU_LIB:-} ]]; then read -r -a ppu_lib <<< "$PPU_LIB"; fi
cc=${CC:-cc}
cxx=${CXX:-c++}
# The PCCL Makefile uses CC=1 as its coverage switch.
if [[ $cc == 1 ]]; then cc=cc; fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

export LD_LIBRARY_PATH="$tmp:$pccl_home/lib$(printf ':%s' "${ppu_lib[@]}")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PCCL_DEBUG=NONE PCCL_CONF_FILE="$tmp/process.conf" ENV_TEST_TRACE="$tmp/trace.log"
export PCCL_ENV_PROBE=process NCCL_ENV_PROBE=wrong-alias NCCL_ENV_ALIAS=process-alias
export NCCL_ENV_EMPTY=nonempty-alias PCCL_ENV_BLOCKED=visible RAW_ENV_PROBE=raw
export PCCL_NO_CACHE=PCCL_TEST PCCL_ENV_CONF_PRECEDENCE=process
export NCCL_ENV_CONF_PROCESS_NCCL=process PCCL_ENV_CONF_PROCESS_PCCL=process
export NCCL_ENV_CONF_PROCESS_EMPTY= NCCL_ENV_PLUGIN=other-library

include=(-I"$pccl_home/include" -I"$repo_root/plugins/env/example")
for directory in "${ppu_inc[@]}"; do include+=(-isystem "$directory"); done
sdk_link=()
for directory in "${ppu_lib[@]}"; do sdk_link+=(-Xlinker -rpath-link -Xlinker "$directory"); done

run_compiler() {
  local command=$1
  shift
  # Interpret the configured compiler command as Make does. Pass test arguments separately.
  bash -c "$command \"\$@\"" -- "$@"
}

build_plugin() {
  local suffix=$1
  shift
  run_compiler "$cc" -std=c11 -UNDEBUG -Wall -Wextra -Werror -fPIC -shared "${include[@]}" \
    "$@" "$source_dir/plugin.c" -o "libpccl-env-$suffix.so"
}

build_plugin v2
build_plugin v1 -DTEST_V1
build_plugin dual -DTEST_DUAL
build_plugin invalid -DINVALID_V2
build_plugin invalid-v2-valid-v1 -DTEST_DUAL -DINVALID_V2
build_plugin fail -DTEST_DUAL -DFAIL_INIT
build_plugin fail-v1 -DTEST_V1 -DFAIL_INIT
build_plugin async -DTEST_ASYNC_INIT
build_plugin async-v1 -DTEST_V1 -DTEST_ASYNC_INIT
build_plugin shutdown -DTEST_SHUTDOWN
build_plugin init-shutdown -DTEST_INIT_SHUTDOWN
build_plugin exit-in-init -DTEST_EXIT_IN_INIT
build_plugin exit-in-get -DTEST_EXIT_IN_GET
build_plugin numeric -DTEST_NUMERIC
run_compiler "$cc" -fPIC -shared -x c /dev/null -o libpccl-env-missing-symbol.so
run_compiler "$cc" -fPIC -shared -x c -o libpccl-env-short-symbol.so - <<<'const char pcclEnvPlugin_v2[1] = {0};'
run_compiler "$cc" -fPIC -shared -x c -o libpccl-env-function-symbol.so - <<<'void pcclEnvPlugin_v2(void) {}'
ln -s libpccl-env-v2.so libpccl-env.so
ln -s libpccl-env-v2.so libpccl-env-S.so
long_dir=$tmp
component=$(printf '%0140d' 0)
for i in {1..8}; do long_dir="$long_dir/$component"; done
mkdir -p "$long_dir"
cp libpccl-env-v2.so "$long_dir/provider.so"
run_compiler "$cxx" -std=c++14 -UNDEBUG -pthread -Wall -Wextra -Werror "${include[@]}" \
  -I"$repo_root/src/include" "$source_dir/probe.cc" -L"$pccl_home/lib" -lpccl "${sdk_link[@]}" -o probe

cat > process.conf <<'EOF'
PCCL_ENV_LOADED_FROM_FILE=file
PCCL_ENV_CONF_PRECEDENCE=file
PCCL_ENV_CONF_PROCESS_NCCL=file
NCCL_ENV_CONF_PROCESS_PCCL=file
PCCL_ENV_CONF_PROCESS_EMPTY=file
NCCL_ENV_CONF_BOTH=alias
PCCL_ENV_CONF_BOTH=file
PCCL_ENV_CONF_DUPLICATE=first
PCCL_ENV_CONF_DUPLICATE=second
EOF
# Shadow any site-wide provider while leaving the process selector unset.
cp process.conf default.conf
printf 'PCCL_ENV_PLUGIN=\n' >> default.conf
cp process.conf selector.conf
printf 'PCCL_ENV_PLUGIN=v2\n' >> selector.conf
cp process.conf "$long_dir/selector.conf"
printf 'PCCL_ENV_PLUGIN=%s\r\n' "$long_dir/provider.so" >> "$long_dir/selector.conf"
printf 'PCCL_DEBUG=INFO\nPCCL_DEBUG_SUBSYS=CALL\nPCCL_DEBUG_FILE=%s\n' "$tmp/early.log" > early.conf

run() {
  local label=$1 expected_trace=$2 provider=$3
  shift 3
  printf '%s: ' "$label"
  : > "$ENV_TEST_TRACE"
  timeout 15s env "$@" ./probe "$provider"
  diff -u <(printf '%s' "$expected_trace") "$ENV_TEST_TRACE"
}

v1=$'init-v1\nfinalize\n'
v2=$'init-v2\nfinalize\n'
run default "$v2" plugin -u PCCL_ENV_PLUGIN PCCL_CONF_FILE="$tmp/default.conf"
run empty "$v2" plugin PCCL_ENV_PLUGIN=
run suffix "$v2" plugin PCCL_ENV_PLUGIN=v2
run short-suffix "$v2" plugin PCCL_ENV_PLUGIN=S
run soname "$v2" plugin PCCL_ENV_PLUGIN=libpccl-env-v2.so
run absolute "$v2" plugin PCCL_ENV_PLUGIN="$tmp/libpccl-env-v2.so"
run relative "$v2" plugin PCCL_ENV_PLUGIN=./libpccl-env-v2.so
run long-absolute "$v2" plugin PCCL_ENV_PLUGIN="$long_dir/provider.so"
run long-config "$v2" plugin -u PCCL_ENV_PLUGIN PCCL_CONF_FILE="$long_dir/selector.conf"
run config-selector "$v2" plugin -u PCCL_ENV_PLUGIN PCCL_CONF_FILE="$tmp/selector.conf"
run v1-only "$v1" plugin PCCL_ENV_PLUGIN=v1
run prefer-v2 "$v2" plugin PCCL_ENV_PLUGIN=dual
run malformed-v2-valid-v1 "$v1" plugin PCCL_ENV_PLUGIN=invalid-v2-valid-v1
run disabled '' process PCCL_ENV_PLUGIN=NoNe
run missing '' process PCCL_ENV_PLUGIN="$tmp/does-not-exist.so"
run missing-symbol '' process PCCL_ENV_PLUGIN="$tmp/libpccl-env-missing-symbol.so"
run short-symbol '' process PCCL_ENV_PLUGIN="$tmp/libpccl-env-short-symbol.so"
run function-symbol '' process PCCL_ENV_PLUGIN="$tmp/libpccl-env-function-symbol.so"
run malformed-abi '' process PCCL_ENV_PLUGIN="$tmp/libpccl-env-invalid.so"
run config-failure '' config-error PCCL_CONF_FILE="$tmp" PCCL_ENV_PLUGIN=v2
run init-failure $'init-v2\n' init-error PCCL_ENV_PLUGIN="$tmp/libpccl-env-fail.so"
run v1-init-failure $'init-v1\n' init-error PCCL_ENV_PLUGIN=fail-v1
run async-init $'init-v2\n' init-error PCCL_ENV_PLUGIN=async
run async-init-v1 $'init-v1\n' init-error PCCL_ENV_PLUGIN=async-v1
run bootstrap-retry "$v2" bootstrap-retry PCCL_ENV_PLUGIN=v2 PCCL_COMM_ID=x PCCL_ERROR_YIELD=0
run cached-numeric "$v2" cached PCCL_ENV_PLUGIN=v2 PCCL_ENV_NUMBER=0000000000000000000000000000000000000000000000000000000000000007
run shutdown $'init-v2\nlookup-enter\nlookup-exit\nlookup-alias\nfinalize\n' shutdown \
  -u PCCL_ENV_RETAINED -u NCCL_ENV_RETAINED PCCL_ENV_PLUGIN="$tmp/libpccl-env-shutdown.so" \
  PCCL_ENV_IN_FLIGHT=process-primary NCCL_ENV_IN_FLIGHT=process-alias
run init-shutdown $'init-v2\ninit-enter\ninit-exit\nfinalize\n' init-shutdown PCCL_ENV_PLUGIN="$tmp/libpccl-env-init-shutdown.so"
run exit-in-init $'init-v2\n' exit-in-init PCCL_ENV_PLUGIN="$tmp/libpccl-env-exit-in-init.so"
run exit-in-init-reentry $'init-v2\n' init-reentry PCCL_ENV_PLUGIN="$tmp/libpccl-env-exit-in-init.so"
run exit-in-get $'init-v2\nexit-in-get\n' get-reentry PCCL_ENV_PLUGIN="$tmp/libpccl-env-exit-in-get.so"
run uncached-numeric $'init-v2\nfinalize\n' numeric PCCL_ENV_PLUGIN="$tmp/libpccl-env-numeric.so"
run early-logger '' early-log -u PCCL_DEBUG -u NCCL_DEBUG -u PCCL_DEBUG_SUBSYS -u NCCL_DEBUG_SUBSYS \
  -u PCCL_DEBUG_FILE -u NCCL_DEBUG_FILE -u NCCL_DEBUG_DEV PCCL_DEBUG_DEV=-1 \
  PCCL_CONF_FILE="$tmp/early.conf" PCCL_ENV_PLUGIN="$tmp/libpccl-env-v2.so"
grep -q 'PCCL API: pcclGetVersion' "$tmp/early.log"
printf 'ENV_PLUGIN_HOST_TESTS_OK\n'
