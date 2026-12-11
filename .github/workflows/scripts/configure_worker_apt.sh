#!/bin/bash
# Configure system APT inside a disposable PCCL CI worker, not on its host.
set -euo pipefail

configure_worker_apt() (
    local codename=$1 apt_dir=$2 work mirror pocket status
    local -a mirrors=(mirrors.tuna.tsinghua.edu.cn mirrors.ustc.edu.cn mirrors.aliyun.com)
    [[ $codename =~ ^[a-z]+$ ]] || { echo '[worker-apt] Invalid Ubuntu codename' >&2; return 1; }
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    chmod 755 "$work"  # Permit the _apt downloader to read the candidate source.

    for mirror in "${mirrors[@]}"; do
        for pocket in "$codename" "$codename-updates" "$codename-backports" "$codename-security"; do
            printf 'deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://%s/ubuntu/ %s main restricted universe multiverse\n' \
                "$mirror" "$pocket"
        done > "$work/sources.list"
        printf '[worker-apt] Refreshing Ubuntu indexes from %s\n' "$mirror" >&2
        # Use the system index cache for the winning mirror, but leave the
        # original sources and their indexes intact during candidate probes.
        if timeout -k 10s 180s apt-get \
            -o "Dir::Etc::sourcelist=$work/sources.list" -o 'Dir::Etc::sourceparts=-' \
            -o 'APT::Get::List-Cleanup=false' -o 'APT::Update::Error-Mode=any' \
            -o 'Acquire::https::Timeout=30' -o 'Acquire::Retries=2' \
            -o 'Acquire::Languages=none' update; then
            # Override both legacy .list and deb822 .sources for all later
            # system APT commands. Leave the original source files untouched.
            install -m 0644 "$work/sources.list" "$apt_dir/pccl-ci-sources.list"
            printf '%s\n' \
                "Dir::Etc::sourcelist \"$apt_dir/pccl-ci-sources.list\";" \
                'Dir::Etc::sourceparts "-";' \
                'APT::Update::Error-Mode "any";' \
                'Acquire::https::Timeout "30";' \
                'Acquire::Retries "2";' \
                > "$work/apt.conf"
            install -m 0644 "$work/apt.conf" "$apt_dir/apt.conf.d/99zz-pccl-ci-mirror"
            printf '[worker-apt] Selected Ubuntu mirror for this worker: %s\n' "$mirror" >&2
            return 0
        else
            status=$?
            printf '[worker-apt] Ubuntu mirror %s failed (exit %s)\n' "$mirror" "$status" >&2
        fi
    done
    echo '[worker-apt] All configured Ubuntu mirrors failed; system sources were not changed' >&2
    return "$status"
)

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    if [[ ${ID:-} != ubuntu ]]; then
        echo '[worker-apt] Expected an Ubuntu CI worker' >&2
        exit 1
    fi
    configure_worker_apt "${VERSION_CODENAME:-}" /etc/apt
fi
