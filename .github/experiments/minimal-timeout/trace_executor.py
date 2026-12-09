#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experiment-only observer for pidfd signals issued by the pinned executor."""

import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'xtest'))
import run_cases
import probe


class StopSmoke(Exception):
    """Stop this experiment, without changing a result written by the runner."""


def fd_pid(fd):
    for line in Path(f'/proc/self/fdinfo/{fd}').read_bytes().splitlines():
        if line.startswith(b'Pid:'):
            return int(line.split()[1])
    raise ValueError('pidfd identity unavailable')


def proc_stat(path):
    # comm can contain spaces and parentheses. Never collect argv or environment.
    raw = path.read_bytes()
    pid, _, tail = raw.partition(b' (')
    comm, _, fields = tail.rpartition(b') ')
    f = fields.split()
    return dict(pid=int(pid), comm=comm.decode(errors='replace'), state=f[0].decode('ascii'),
                ppid=int(f[1]), pgid=int(f[2]), sid=int(f[3]), threads=int(f[17]), start_ticks=int(f[19]))


def snapshot(fd):
    pid = fd_pid(fd)
    if pid <= 0:
        return {'unavailable': 'pidfd no longer has a visible PID'}
    stat = proc_stat(Path(f'/proc/{pid}/stat'))
    if stat['pid'] != pid or fd_pid(fd) != pid:
        return {'unavailable': 'identity changed before signal'}
    return stat


def observed_signal(events, send, fd, sig, *args, **kwargs):
    start = time.monotonic_ns()
    try:
        data = snapshot(fd)
    except (OSError, IndexError, ValueError) as error:
        data = {'unavailable': type(error).__name__, 'errno': getattr(error, 'errno', None)}
    event = {'signal': int(sig), 'pre_signal': data, 'snapshot_us': (time.monotonic_ns() - start) // 1000}
    # No grace period, extra signals, or output I/O before forwarding. Preserve ESRCH/EPERM.
    try:
        result = send(fd, sig, *args, **kwargs)
    except OSError as error:
        event.update(outcome='error', errno=error.errno)
        raise
    else:
        event['outcome'] = 'sent'
        return result
    finally:
        events.append(event)


def main():
    report = {'executor_revision': os.environ['PROBE_HEAD'], 'cases': []}
    path = Path(os.environ['PROBE_EVIDENCE']) / 'cleanup-signals.json'
    execute, finish = run_cases.run_case, run_cases._finish_local_case
    send = run_cases.signal.pidfd_send_signal

    def traced_case(case, runtime, interrupted):
        record = {'name': case['name'], 'signals': []}
        report['cases'].append(record)

        def traced_finish(leaf, process):
            record['launcher_pid'] = process.pid if process else None
            record['launcher_return_code_before_cleanup'] = process.returncode if process else None
            def forward(fd, sig, *args, **kwargs):
                return observed_signal(record['signals'], send, fd, sig, *args, **kwargs)
            with patch.object(run_cases.signal, 'pidfd_send_signal', forward):
                return finish(leaf, process)

        try:
            with patch.object(run_cases, '_finish_local_case', traced_finish):
                row = execute(case, runtime, interrupted)
            record.update(status=row['status'], return_code=row['return_code'])
            try:
                probe.require(case['name'] == probe.CASES[len(report['cases']) - 1], 'Unexpected execution order')
                probe.check_case(path.parent, row, record['signals'])
            except (RuntimeError, OSError, ValueError, KeyError, IndexError) as error:
                record['first_failure'] = str(error)
                raise StopSmoke(f"{case['name']}: {error}") from error
            return row
        finally:
            # Persist after cleanup, on both passing and failing Cases, not in the signal path.
            try:
                temp = path.with_suffix('.tmp')
                temp.write_text(json.dumps(report, indent=2) + '\n')
                temp.replace(path)
            except OSError as error:
                print(f'Could not retain cleanup diagnostics (errno={error.errno})', file=sys.stderr)

    with patch.object(run_cases, 'run_case', traced_case):
        try:
            return run_cases.main()
        except StopSmoke as error:
            print(f'Stopping at first unexpected result: {error}', file=sys.stderr, flush=True)
            return 2


if __name__ == '__main__':
    sys.exit(main())
