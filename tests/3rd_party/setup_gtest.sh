#!/bin/bash
#*************************************************************************
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#*************************************************************************

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GTEST_PATH="${1:-${GTEST_DIR:-${SCRIPT_DIR}/gtest}}"
MANAGED_MARKER=".pccl_gtest_managed"
WORK_DIR=""
STAGE_DIR=""
TARBALL_TMP=""

cleanup() {
    if [ -n "${WORK_DIR}" ]; then rm -rf "${WORK_DIR}"; fi
    if [ -n "${STAGE_DIR}" ]; then rm -rf "${STAGE_DIR}"; fi
    if [ -n "${TARBALL_TMP}" ]; then rm -f "${TARBALL_TMP}"; fi
}
trap cleanup EXIT

has_valid_gtest() {
    [ -f "${GTEST_PATH}/lib/libgtest.a" ] && [ -f "${GTEST_PATH}/include/gtest/gtest.h" ]
}

check_target_writable_cache() {
    if has_valid_gtest; then
        echo "GTest already installed at ${GTEST_PATH}"
        return 1
    fi
    # Never delete or overwrite an existing external prefix; only replace caches created by this script.
    if { [ -e "${GTEST_PATH}" ] || [ -L "${GTEST_PATH}" ]; } && [ ! -f "${GTEST_PATH}/${MANAGED_MARKER}" ]; then
        echo "Error: GTEST_DIR '${GTEST_PATH}' already exists but lacks a valid GoogleTest installation" >&2
        echo "  (expected '${GTEST_PATH}/lib/libgtest.a' and '${GTEST_PATH}/include/gtest/gtest.h')." >&2
        echo "  Refusing to modify an unmanaged directory. Point GTEST_DIR to a valid GoogleTest prefix," >&2
        echo "  a non-existent cache path, or unset GTEST_DIR to use '${SCRIPT_DIR}/gtest'." >&2
        exit 1
    fi
    return 0
}

# Fast read-only check before touching the filesystem or creating locks.
if ! check_target_writable_cache; then
    exit 0
fi

INSTALL_ROOT="$(dirname "${GTEST_PATH}")"
DOWNLOAD_PATH="${INSTALL_ROOT}/download"
LOCK_FILE="${INSTALL_ROOT}/.gtest.lock"

mkdir -p "${INSTALL_ROOT}" "${DOWNLOAD_PATH}"

install_gtest_locked() {
    if ! check_target_writable_cache; then
        return 0
    fi

    echo "-------- Installing GoogleTest v1.14.0 into ${GTEST_PATH} --------"

    local tarball="${DOWNLOAD_PATH}/googletest-1.14.0.tar.gz"
    local url="https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz"

    if [ ! -f "${tarball}" ]; then
        TARBALL_TMP="$(mktemp "${DOWNLOAD_PATH}/.googletest-1.14.0.tar.gz.XXXXXX")"
        wget -nv --timeout=120 --tries=3 "${url}" -O "${TARBALL_TMP}"
        mv -f "${TARBALL_TMP}" "${tarball}"
        TARBALL_TMP=""
    fi

    # Extract and build in an isolated temp directory so sibling trees under download/ are never touched.
    WORK_DIR="$(mktemp -d "${INSTALL_ROOT}/.gtest-build.XXXXXX")"
    tar -xzf "${tarball}" -C "${WORK_DIR}"

    local src_dir="${WORK_DIR}/googletest-1.14.0"
    local jobs
    jobs="$(nproc 2>/dev/null || echo 4)"
    local build_dir="${src_dir}/build"
    mkdir -p "${build_dir}"

    STAGE_DIR="$(mktemp -d "${INSTALL_ROOT}/.gtest-stage.XXXXXX")"
    mkdir -p "${STAGE_DIR}/lib"

    (
        cd "${build_dir}"
        cmake -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_GMOCK=OFF -DINSTALL_GTEST=OFF ..
        make -j"${jobs}" gtest
    )
    cp -rf "${src_dir}/googletest/include" "${STAGE_DIR}/"
    cp -f "${build_dir}/lib/libgtest.a" "${STAGE_DIR}/lib/libgtest.a"
    touch "${STAGE_DIR}/${MANAGED_MARKER}"

    if [ -f "${GTEST_PATH}/${MANAGED_MARKER}" ]; then
        rm -rf "${GTEST_PATH}"
    fi
    mv "${STAGE_DIR}" "${GTEST_PATH}"
    STAGE_DIR=""
    rm -rf "${WORK_DIR}"
    WORK_DIR=""
    echo "-------- Completed GoogleTest installation at ${GTEST_PATH} --------"
}

exec 9>"${LOCK_FILE}"
flock 9
install_gtest_locked
