#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

cache_dir=$1
test_root=$2
# The caller validates the NAS cache digest and source record before unpacking. Keep the layout
# shipped to test-box consumers intact and expose only the paths the daily runner expects.
mkdir "$test_root"
tar --no-same-owner -xzf "$cache_dir/output_standard.tar.gz" -C "$test_root"
ln -s pccl_build/lib "$test_root/lib"
ln -s comm-internal-testbox/tests/pccl-tests "$test_root/pccl-tests"
test -r "$test_root/lib/libpccl.so"
