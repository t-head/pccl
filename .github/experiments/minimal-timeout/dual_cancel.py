#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise late cancellation with one bounded, detached process per worker."""

import csv
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


SOURCE = Path('/workspace/source')
TOOLS = SOURCE / 'pccl/.github/xtest'
SCRIPT = Path(__file__).resolve()
PLAN = 'pccl_810e_cancel_probe'
SUITE = 'dual_cancel'


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def write_csv(path, fields, values):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(values)


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[0], int(fields[19])
    except FileNotFoundError:
        return None, None


def probe_capabilities(group):
    def error_details(exc):
        return {'errno': exc.errno, 'error': exc.strerror}

    record = {'kernel': os.uname().release, 'euid': os.geteuid(),
              'pid_namespace': os.readlink('/proc/self/ns/pid'),
              'cgroup_namespace': os.readlink('/proc/self/ns/cgroup'),
              'cgroup_membership': Path('/proc/self/cgroup').read_text().strip(),
              'cgroup_mounts': [line for line in Path('/proc/self/mountinfo').read_text().splitlines()
                                if ' - cgroup2 ' in line],
              'cgroup_events': (group / 'cgroup.events').read_text().strip()}
    kill_file = group / 'cgroup.kill'
    try:
        info = kill_file.stat()
        record['kill_stat'] = {'mode': oct(info.st_mode & 0o777), 'uid': info.st_uid, 'gid': info.st_gid}
    except OSError as exc:
        record['kill_stat'] = error_details(exc)
    try:
        fd = os.open(kill_file, os.O_WRONLY)
        os.close(fd)
        record['kill_open'] = 'ok'
    except OSError as exc:
        record['kill_open'] = error_details(exc)
    try:
        fd = os.pidfd_open(os.getpid())
        try:
            signal.pidfd_send_signal(fd, 0)
        finally:
            os.close(fd)
        record['pidfd_signal_zero'] = 'ok'
    except OSError as exc:
        record['pidfd_signal_zero'] = error_details(exc)
    except AttributeError:
        record['pidfd_signal_zero'] = 'API unavailable'
    return record


def hold(evidence):
    pid = os.getpid()
    case_id = os.environ['PCCL_PROBE_CASE_ID']
    group = Path(f'/sys/fs/cgroup/pccl-recovery-{case_id}')
    assert str(pid) in (group / 'cgroup.procs').read_text().split(), 'holder is not enrolled'
    write_json(evidence, {'pid': pid, 'start': process_identity(pid)[1],
                          'hostname': socket.gethostname(), 'case_id': case_id,
                          'capabilities': probe_capabilities(group)})
    time.sleep(90)


def launch(evidence, case_id):
    child = subprocess.Popen([sys.executable, str(SCRIPT), 'hold', str(evidence)],
                             env={**os.environ, 'PCCL_PROBE_CASE_ID': case_id},
                             start_new_session=True, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if evidence.exists():
            return
        assert child.poll() is None, 'remote holder exited before readiness'
        time.sleep(0.1)
    child.terminate()
    raise RuntimeError('remote holder not ready')


def inspect(evidence):
    record = json.loads(evidence.read_text())
    state, start = process_identity(record['pid'])
    group = Path(f'/sys/fs/cgroup/pccl-recovery-{record["case_id"]}')
    print(json.dumps({'holder_live': start == record['start'] and state not in (None, 'Z', 'X'),
                      'cgroup_exists': group.exists()}))


def start_workers(hostfile, evidence):
    hosts = [line.split()[0] for line in hostfile.read_text().splitlines() if line.strip()]
    assert len(hosts) == len(set(hosts)) == 2, hosts
    for index, host in enumerate(hosts):
        command = ['cluster-exec', host, 'python3', str(SCRIPT), 'launch',
                   str(evidence / f'holder-{index}.json'), os.environ['PCCL_CASE_ID']]
        subprocess.run(command, check=True, timeout=12)


def validate(evidence, revision):
    sys.path.insert(0, str(TOOLS))
    import run_cases

    input_dir = evidence / 'input'
    (input_dir / 'envs').mkdir(parents=True)
    (input_dir / 'envs/probe.env').touch()
    write_json(input_dir / 'export.json', {'format_version': 1, 'xtest_version': 'hardware-probe',
                                           'source_revision': revision, 'runner_revision': revision})
    write_csv(input_dir / 'suites.csv', run_cases.SUITE_FIELDS, [
        dict(plan=PLAN, suite=SUITE, nodes=2, cards_per_node=1, timeout=40, env='probe.env'),
    ])
    sentinel = evidence / 'unexpected-second-case'
    write_csv(input_dir / 'standard.csv', run_cases.CASE_FIELDS, [
        dict(plan=PLAN, suite=SUITE, name='hold', check='exit_code',
             cmd=f'python3 {SCRIPT} start {{hostfile}} {evidence}'),
        dict(plan=PLAN, suite=SUITE, name='must_not_start', check='exit_code', cmd=f'touch {sentinel}'),
    ])
    original_run_case = run_cases.run_case
    hostfile = Path(os.environ['CLUSTER_HOSTS_FILE'])
    results = evidence / 'results'

    def cancel_after_return(case, runtime, interrupted):
        row = original_run_case(case, runtime, interrupted)
        if case['name'] == 'hold' and row['status'] == 'PASSED':
            # The real Case has completed. Leave its detached processes in the
            # remote cgroups and deliver SIGTERM before the next Case can start.
            signal.raise_signal(signal.SIGTERM)
        return row

    run_cases.run_case = cancel_after_return
    try:
        rows = run_cases.run_all(run_cases.load_inputs(input_dir, 'standard'), SOURCE,
                                 Path('/usr/bin'), results, hostfile,
                                 build_identity={'probe_executor_revision': revision})
    finally:
        run_cases.run_case = original_run_case

    assert [row['status'] for row in rows] == ['CANCELLED', 'NOT_RUN'], rows
    assert not sentinel.exists()
    assert json.loads((results / 'summary.json').read_text())['counts'] == {'CANCELLED': 1, 'NOT_RUN': 1}
    case_result = results / PLAN / SUITE / 'hold'
    assert json.loads((case_result / 'result.json').read_text()) == rows[0]
    recovery = json.loads((case_result / 'recovery.json').read_text())
    hosts = [line.split()[0] for line in hostfile.read_text().splitlines() if line.strip()]
    assert set(recovery['workers']) == set(hosts) and len(hosts) == 2, recovery
    verification = []
    holder_hosts = set()
    for index, host in enumerate(hosts):
        path = evidence / f'holder-{index}.json'
        holder = json.loads(path.read_text())
        holder_hosts.add(holder['hostname'])
        assert holder['case_id'] == recovery['case_id']
        worker = recovery['workers'][host]
        result = subprocess.run(['cluster-exec', host, 'python3', str(SCRIPT), 'inspect', str(path)],
                                check=True, capture_output=True, text=True, timeout=10)
        observed = json.loads(result.stdout.splitlines()[-1])
        marker = evidence / f'late-launch-{index}'
        helper = TOOLS / 'remote_recovery.py'
        late = subprocess.run(['cluster-exec', host, 'python3', str(helper), '--case-id', holder['case_id'],
                               f'--launch=touch {marker}'], capture_output=True, text=True, timeout=10)
        rejected = (late.returncode == 1 and 'Case admission is sealed' in late.stderr and not marker.exists())
        verification.append({'host': host, **observed, 'capabilities': holder['capabilities'],
                             'admission_sealed': recovery['admission'][host]['safe'], 'late_launch_rejected': rejected,
                             'recovery': worker, 'holder_found': holder['pid'] in worker['before']})
    assert len(holder_hosts) == 2, holder_hosts
    passed = recovery['safe'] and all(w['holder_found'] and not w['holder_live'] and not w['cgroup_exists']
                                      and w['admission_sealed'] and w['late_launch_rejected']
                                      and not w['recovery']['remaining'] for w in verification)
    report = {'result': 'PASS' if passed else 'FAIL', 'executor_revision': revision,
              'statuses': [row['status'] for row in rows],
              'workers': verification}
    write_json(evidence / 'acceptance.json', report)
    print(json.dumps(report), flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    mode, *args = sys.argv[1:]
    if mode == 'validate':
        raise SystemExit(validate(Path(args[0]), args[1]))
    elif mode == 'start':
        start_workers(*map(Path, args))
    elif mode == 'launch':
        launch(Path(args[0]), args[1])
    elif mode == 'hold':
        hold(Path(args[0]))
    elif mode == 'inspect':
        inspect(Path(args[0]))
    else:
        raise ValueError(f'Unsupported mode: {mode}')
