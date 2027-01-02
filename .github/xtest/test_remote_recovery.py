# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import errno
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import remote_recovery


CASE_ID = 'a' * 32
WRAPPER = Path(__file__).resolve().parent / 'cluster-bin' / 'cluster_case_ssh.sh'


def run_admission_race(root, role, first, locked, contended, proceed, executed):
    """Use real inter-process locks, with regular files standing in for cgroups."""
    state = root / 'admission'
    flock = remote_recovery.fcntl.flock
    real_open = os.open
    pread, pwrite = os.pread, os.pwrite

    def observe_flock(fd, operation):
        try:
            return flock(fd, operation)
        except BlockingIOError:
            contended.set()
            raise

    def pause_with_lock():
        if role == first:
            locked.set()
            if not proceed.wait(5):
                raise TimeoutError('test did not release lock holder')

    def read_admission(*args):
        result = pread(*args)
        pause_with_lock()
        return result

    def write_seal(*args):
        pause_with_lock()
        return pwrite(*args)

    def open_control_file(path, flags, *args):
        if Path(path).name == 'cgroup.procs':
            return real_open(path, flags | os.O_CREAT, 0o600)
        return real_open(path, flags, *args)

    def exec_case(*args):
        (root / 'command-ran').touch()
        executed.set()

    def drain_fixture(_):
        if not executed.wait(5):
            raise TimeoutError('test launcher did not run')
        return False

    def remove_fixture(path):
        (path / 'cgroup.procs').unlink()
        os.rmdir(path)

    with mock.patch.object(remote_recovery.fcntl, 'flock', side_effect=observe_flock):
        if role == 'launch':
            with mock.patch.object(os, 'pread', side_effect=read_admission), \
                    mock.patch.object(os, 'open', side_effect=open_control_file), \
                    mock.patch.object(os, 'execv', side_effect=exec_case):
                try:
                    remote_recovery.launch(CASE_ID, 'true', root, state)
                except ValueError as error:
                    (root / 'launch-rejected').write_text(str(error))
        else:
            with mock.patch.object(os, 'pwrite', side_effect=write_seal), \
                    mock.patch.object(remote_recovery, '_populated', side_effect=drain_fixture), \
                    mock.patch.object(Path, 'rmdir', remove_fixture):
                report = remote_recovery.recover(CASE_ID, root, state_root=state)
            (root / 'recovery.json').write_text(json.dumps(report))


class RemoteRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.cgroup = self.root / f'pccl-recovery-{CASE_ID}'
        self.state = self.root / 'admission'

    def tearDown(self):
        self.temporary.cleanup()

    def remove_cgroup(self, path):
        for child in path.iterdir():
            child.unlink()
        os.rmdir(path)

    def create_cgroup(self, members='', populated='0'):
        self.cgroup.mkdir()
        (self.cgroup / 'cgroup.procs').write_text(members)
        (self.cgroup / 'cgroup.events').write_text(f'populated {populated}\nfrozen 0\n')

    def recover(self, case_id=CASE_ID, **kwargs):
        return remote_recovery.recover(case_id, self.root, state_root=self.state, **kwargs)

    def test_missing_cgroup_is_clean(self):
        report = self.recover()
        self.assertTrue(report['safe'])
        self.assertEqual(report['before'], [])
        with self.assertRaisesRegex(ValueError, 'admission is sealed'):
            remote_recovery.launch(CASE_ID, 'true', self.root, self.state)
        self.assertFalse(self.cgroup.exists())

    def test_empty_cgroup_is_removed(self):
        self.create_cgroup()
        with mock.patch.object(Path, 'rmdir', side_effect=lambda: self.remove_cgroup(self.cgroup)):
            report = self.recover()
        self.assertTrue(report['safe'])
        self.assertFalse(self.cgroup.exists())
        with self.assertRaisesRegex(ValueError, 'admission is sealed'):
            remote_recovery.launch(CASE_ID, 'true', self.root, self.state)
        self.assertFalse(self.cgroup.exists())

    def test_launch_and_recovery_contend_for_admission_in_both_orders(self):
        context = multiprocessing.get_context('spawn')
        for first, second in (('launch', 'recover'), ('recover', 'launch')):
            with self.subTest(first=first):
                root = self.root / first
                root.mkdir()
                locked, contended, proceed, executed = (context.Event() for _ in range(4))
                processes = [context.Process(target=run_admission_race,
                                             args=(root, role, first, locked, contended, proceed, executed))
                             for role in (first, second)]
                try:
                    processes[0].start()
                    self.assertTrue(locked.wait(5), 'first process did not hold the admission lock')
                    processes[1].start()
                    self.assertTrue(contended.wait(1.5), 'second process did not contend for the lock')
                    proceed.set()
                    for process in processes:
                        process.join(6)
                        self.assertEqual(process.exitcode, 0)
                finally:
                    proceed.set()
                    for process in processes:
                        if process.is_alive():
                            process.terminate()
                            process.join(2)

                report = json.loads((root / 'recovery.json').read_text())
                self.assertTrue(report['safe'], report)
                self.assertEqual((root / 'command-ran').exists(), first == 'launch')
                if first == 'recover':
                    self.assertEqual((root / 'launch-rejected').read_text(), 'Case admission is sealed')
                else:
                    self.assertEqual(len(report['before']), 1)
                with self.assertRaisesRegex(ValueError, 'admission is sealed'):
                    remote_recovery.launch(CASE_ID, 'false', root, root / 'admission')
                self.assertFalse((root / f'pccl-recovery-{CASE_ID}').exists())

    def test_live_cgroup_is_killed_and_removed(self):
        self.create_cgroup('123\n', '1')
        with mock.patch.object(remote_recovery, '_populated', side_effect=[True, False]), \
                mock.patch.object(remote_recovery, '_kill') as kill, \
                mock.patch.object(Path, 'rmdir', side_effect=lambda: self.remove_cgroup(self.cgroup)):
            report = self.recover(sleeper=lambda _: None)
        self.assertTrue(report['safe'])
        self.assertEqual(report['before'], [123])
        self.assertEqual(report['remaining'], [])
        kill.assert_called_once_with(self.cgroup)
        self.assertFalse(self.cgroup.exists())

    def test_live_cgroup_that_cannot_be_emptied_is_unsafe(self):
        self.create_cgroup('123\n', '1')
        with mock.patch.object(remote_recovery, '_kill'), \
                mock.patch.object(remote_recovery.time, 'monotonic', side_effect=[0, 0, 0, 3]):
            report = self.recover(sleeper=lambda _: None)
        self.assertFalse(report['safe'])
        self.assertEqual(report['remaining'], [123])
        self.assertTrue(self.cgroup.exists())

    def test_kill_failure_is_unsafe(self):
        self.create_cgroup('123\n', '1')
        with mock.patch.object(remote_recovery, '_kill', side_effect=PermissionError(errno.EACCES, 'denied')), \
                mock.patch.object(remote_recovery, '_signal_members') as fallback:
            report = self.recover()
        self.assertFalse(report['safe'])
        self.assertEqual(report['remaining'], [123])
        self.assertIn('denied', report['errors'][0])
        fallback.assert_not_called()

    def test_missing_kill_file_signals_only_members_and_waits_for_population(self):
        self.create_cgroup('123\n124\n', '1')
        procs = self.cgroup / 'cgroup.procs'

        def pin(pid):
            if pid == 124:
                # Preserve the empty list if PID 123 has already been signalled.
                if '124' in procs.read_text().split():
                    procs.write_text('123\n')
            return pid + 400

        def send(fd, signum):
            self.assertEqual((fd, signum), (523, signal.SIGKILL))
            procs.write_text('')
            (self.cgroup / 'cgroup.events').write_text('populated 0\n')

        real_close = os.close
        with mock.patch.object(os, 'pidfd_open', side_effect=pin, create=True), \
                mock.patch.object(signal, 'pidfd_send_signal', side_effect=send, create=True) as send_signal, \
                mock.patch.object(os, 'close', side_effect=lambda fd: real_close(fd) if fd < 500 else None) as close, \
                mock.patch.object(Path, 'rmdir', side_effect=lambda: self.remove_cgroup(self.cgroup)):
            report = self.recover(sleeper=lambda _: None)
        self.assertTrue(report['safe'], report)
        self.assertEqual(report['before'], [123, 124])
        self.assertEqual(report['remaining'], [])
        send_signal.assert_called_once_with(523, signal.SIGKILL)
        self.assertCountEqual([call for call in close.call_args_list if call.args[0] >= 500],
                              [mock.call(523), mock.call(524)])

    def test_empty_pid_list_while_populated_does_not_confirm_cleanup(self):
        self.create_cgroup(populated='1')
        with mock.patch.object(remote_recovery.time, 'monotonic', side_effect=[0, 0, 0, 3]), \
                mock.patch.object(Path, 'rmdir') as rmdir:
            report = self.recover(sleeper=lambda _: None)
        self.assertFalse(report['safe'])
        self.assertIn('could not be emptied', report['errors'][0])
        rmdir.assert_not_called()

    def test_pidfd_errors_do_not_skip_other_members(self):
        self.create_cgroup('123\n124\n125\n', '1')
        denied = PermissionError(errno.EPERM, 'open denied')

        def send(fd, signum):
            if fd == 524:
                raise PermissionError(errno.EPERM, 'signal denied')
            if fd == 525:
                (self.cgroup / 'cgroup.procs').write_text('123\n124\n126\n')
            if fd == 526:
                (self.cgroup / 'cgroup.procs').write_text('123\n124\n')

        real_close = os.close
        with mock.patch.object(os, 'pidfd_open', side_effect=[denied, 524, 525, denied, 524, 526], create=True) as pin, \
                mock.patch.object(signal, 'pidfd_send_signal', side_effect=send, create=True) as send_signal, \
                mock.patch.object(os, 'close', side_effect=lambda fd: real_close(fd) if fd < 500 else None) as close, \
                mock.patch.object(remote_recovery.time, 'monotonic', side_effect=[0, 0, 0, 1, 3]), \
                mock.patch.object(Path, 'rmdir') as rmdir:
            report = self.recover(sleeper=lambda _: None)

        self.assertFalse(report['safe'])
        self.assertIn('PID 123: [Errno 1] open denied', report['errors'])
        self.assertIn('PID 124: [Errno 1] signal denied', report['errors'])
        self.assertEqual(report['remaining'], [123, 124])
        self.assertEqual([call.args[0] for call in pin.call_args_list], [123, 124, 125, 123, 124, 126])
        self.assertEqual([call.args for call in send_signal.call_args_list],
                         [(fd, signal.SIGKILL) for fd in (524, 525, 524, 526)])
        self.assertEqual([call.args[0] for call in close.call_args_list if call.args[0] >= 500], [524, 525, 524, 526])
        rmdir.assert_not_called()

    def test_missing_kill_and_pidfd_stays_unsafe(self):
        self.create_cgroup('123\n', '1')
        with mock.patch.object(os, 'pidfd_open', None, create=True):
            report = self.recover()
        self.assertFalse(report['safe'])
        self.assertEqual(report['remaining'], [123])
        self.assertIn('without pidfds', report['errors'][0])

    def test_empty_cgroup_with_failed_removal_stays_unsafe(self):
        self.create_cgroup()
        with mock.patch.object(Path, 'rmdir', side_effect=PermissionError(errno.EACCES, 'denied')):
            report = self.recover()
        self.assertFalse(report['safe'])
        self.assertIn('denied', report['errors'][0])

    def test_invalid_case_id_is_rejected(self):
        report = self.recover('invalid')
        self.assertFalse(report['safe'])
        self.assertIn('Invalid recovery Case ID', report['errors'])

    def test_seal_only_cli_reports_success_and_rejects_late_launch(self):
        helper = self.root / 'remote_recovery.py'
        helper.write_text(Path(remote_recovery.__file__).read_text().replace(
            '"/tmp/pccl-case-admission"', repr(str(self.state))))
        command = [sys.executable, '-B', str(helper), '--cgroup-root', str(self.root), '--case-id']
        self.create_cgroup('123\n', '1')
        sealed = subprocess.run([*command, CASE_ID, '--seal-only'], capture_output=True, text=True, timeout=5)
        self.assertEqual(sealed.returncode, 0, sealed.stderr)
        self.assertEqual(json.loads(sealed.stdout), {'safe': True})
        self.assertEqual((self.cgroup / 'cgroup.procs').read_text(), '123\n')
        self.remove_cgroup(self.cgroup)
        marker = self.root / 'late-command-ran'
        late = subprocess.run([*command, CASE_ID, f'--launch=touch "{marker}"'],
                              capture_output=True, text=True, timeout=5)
        self.assertEqual(late.returncode, 1)
        self.assertIn('Case admission is sealed', late.stderr)
        self.assertFalse(marker.exists())
        self.assertFalse(self.cgroup.exists())

        invalid = subprocess.run([*command, 'invalid', '--seal-only'], capture_output=True, text=True, timeout=5)
        self.assertEqual(invalid.returncode, 1)
        self.assertEqual(json.loads(invalid.stdout), {'safe': False, 'errors': ['Invalid recovery Case ID']})

    def test_controller_launch_joins_case_cgroup_before_exec(self):
        self.create_cgroup()
        with mock.patch.object(remote_recovery.os, 'execv') as execute:
            remote_recovery.launch(CASE_ID, 'printf "literal command\\n"', self.root, self.state)
        self.assertEqual((self.cgroup / 'cgroup.procs').read_text(), f'{os.getpid()}\n')
        execute.assert_called_once_with('/bin/sh', ['/bin/sh', '-c', 'printf "literal command\\n"'])
        with self.assertRaisesRegex(ValueError, 'Invalid recovery Case ID'):
            remote_recovery.launch('invalid', 'true', self.root, self.state)

    def test_wrapper_installs_remote_command_in_case_cgroup(self):
        real_ssh = self.root / 'real-ssh'
        calls = self.root / 'calls'
        real_ssh.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CALLS_FILE"\n')
        real_ssh.chmod(0o755)
        wrapper = self.root / 'cluster_case_ssh.sh'
        wrapper.write_text(WRAPPER.read_text().replace(
            'REAL_SSH=/run/cluster/bin/cluster-ssh', f'REAL_SSH={real_ssh}'))
        wrapper.chmod(0o755)
        environment = dict(os.environ, PCCL_CASE_ID=CASE_ID, CALLS_FILE=str(calls))
        result = subprocess.run([str(wrapper), '/x/cluster-ssh', 'worker.example', 'sleep', '1'],
                                env=environment, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        command = calls.read_text()
        self.assertIn(f"remote_recovery.py' --case-id '{CASE_ID}' '--launch=sleep 1'", command)
        environment['PCCL_CASE_ID'] = 'invalid'
        result = subprocess.run([str(wrapper), '/x/cluster-ssh', 'worker.example', 'sleep', '1'],
                                env=environment, capture_output=True, text=True)
        self.assertEqual(result.returncode, 64)
        self.assertEqual(calls.read_text(), command)

    def test_wrapper_refuses_remote_command_when_cgroup_setup_fails(self):
        marker = self.root / 'must-not-run'
        real_ssh = self.root / 'real-ssh'
        real_ssh.write_text('#!/bin/bash\n/bin/bash -c "${@: -1}"\n')
        real_ssh.chmod(0o755)
        self.cgroup.write_text('')
        wrapper = self.root / 'cluster-bin/cluster_case_ssh.sh'
        wrapper.parent.mkdir()
        helper = self.root / 'remote_recovery.py'
        helper.write_text(Path(remote_recovery.__file__).read_text().replace(
            '"/sys/fs/cgroup"', repr(str(self.root))).replace('"/tmp/pccl-case-admission"', repr(str(self.state))))
        wrapper.write_text(WRAPPER.read_text().replace('REAL_SSH=/run/cluster/bin/cluster-ssh', f'REAL_SSH={real_ssh}'))
        wrapper.chmod(0o755)
        result = subprocess.run(
            [str(wrapper), '/x/cluster-ssh', 'worker.example', 'touch', str(marker)],
            env=dict(os.environ, PCCL_CASE_ID=CASE_ID), capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(marker.exists())


if __name__ == '__main__':
    unittest.main()
