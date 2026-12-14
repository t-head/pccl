# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest import mock

import remote_recovery


CASE_ID = 'a' * 32
WRAPPER = Path(__file__).resolve().parent / 'cluster-bin' / 'cluster_case_ssh.sh'


class RemoteRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.cgroup = self.root / f'pccl-recovery-{CASE_ID}'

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

    def test_missing_cgroup_is_clean(self):
        report = remote_recovery.recover(CASE_ID, self.root)
        self.assertTrue(report['safe'])
        self.assertEqual(report['before'], [])

    def test_empty_cgroup_is_removed(self):
        self.create_cgroup()
        with mock.patch.object(Path, 'rmdir', side_effect=lambda: self.remove_cgroup(self.cgroup)):
            report = remote_recovery.recover(CASE_ID, self.root)
        self.assertTrue(report['safe'])
        self.assertFalse(self.cgroup.exists())

    def test_live_cgroup_is_killed_and_removed(self):
        self.create_cgroup('123\n', '1')
        with mock.patch.object(remote_recovery, '_populated', side_effect=[True, False]), \
                mock.patch.object(remote_recovery, '_kill') as kill, \
                mock.patch.object(Path, 'rmdir', side_effect=lambda: self.remove_cgroup(self.cgroup)):
            report = remote_recovery.recover(CASE_ID, self.root, sleeper=lambda _: None)
        self.assertTrue(report['safe'])
        self.assertEqual(report['before'], [123])
        self.assertEqual(report['remaining'], [])
        kill.assert_called_once_with(self.cgroup)
        self.assertFalse(self.cgroup.exists())

    def test_live_cgroup_that_cannot_be_emptied_is_unsafe(self):
        self.create_cgroup('123\n', '1')
        with mock.patch.object(remote_recovery, '_kill'), \
                mock.patch.object(remote_recovery.time, 'monotonic', side_effect=[0, 0, 3]):
            report = remote_recovery.recover(CASE_ID, self.root, sleeper=lambda _: None)
        self.assertFalse(report['safe'])
        self.assertEqual(report['remaining'], [123])
        self.assertTrue(self.cgroup.exists())

    def test_kill_failure_is_unsafe(self):
        self.create_cgroup('123\n', '1')
        with mock.patch.object(remote_recovery, '_kill', side_effect=PermissionError(errno.EACCES, 'denied')), \
                mock.patch.object(remote_recovery, '_signal_members') as fallback:
            report = remote_recovery.recover(CASE_ID, self.root)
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

        with mock.patch.object(os, 'pidfd_open', side_effect=pin, create=True), \
                mock.patch.object(signal, 'pidfd_send_signal', side_effect=send, create=True) as send_signal, \
                mock.patch.object(os, 'close') as close, \
                mock.patch.object(Path, 'rmdir', side_effect=lambda: self.remove_cgroup(self.cgroup)):
            report = remote_recovery.recover(CASE_ID, self.root, sleeper=lambda _: None)
        self.assertTrue(report['safe'], report)
        self.assertEqual(report['before'], [123, 124])
        self.assertEqual(report['remaining'], [])
        send_signal.assert_called_once_with(523, signal.SIGKILL)
        self.assertCountEqual(close.call_args_list, [mock.call(523), mock.call(524)])

    def test_empty_pid_list_while_populated_does_not_confirm_cleanup(self):
        self.create_cgroup(populated='1')
        with mock.patch.object(remote_recovery.time, 'monotonic', side_effect=[0, 0, 3]), \
                mock.patch.object(Path, 'rmdir') as rmdir:
            report = remote_recovery.recover(CASE_ID, self.root, sleeper=lambda _: None)
        self.assertFalse(report['safe'])
        self.assertIn('could not be emptied', report['errors'][0])
        rmdir.assert_not_called()

    def test_pidfd_errors_do_not_skip_other_members(self):
        self.create_cgroup('123\n124\n125\n', '1')
        denied = PermissionError(errno.EPERM, 'open denied')

        def send(fd, signum):
            if fd == 524:
                raise PermissionError(errno.EPERM, 'signal denied')

        with mock.patch.object(os, 'pidfd_open', side_effect=[denied, 524, 525], create=True) as pin, \
                mock.patch.object(signal, 'pidfd_send_signal', side_effect=send, create=True) as send_signal, \
                mock.patch.object(os, 'close') as close, \
                mock.patch.object(Path, 'rmdir') as rmdir:
            report = remote_recovery.recover(CASE_ID, self.root, sleeper=lambda _: None)

        self.assertFalse(report['safe'])
        self.assertIn('PID 123: [Errno 1] open denied', report['errors'][0])
        self.assertIn('PID 124: [Errno 1] signal denied', report['errors'][0])
        self.assertEqual(pin.call_args_list, [mock.call(123), mock.call(124), mock.call(125)])
        self.assertEqual(send_signal.call_args_list, [mock.call(524, signal.SIGKILL), mock.call(525, signal.SIGKILL)])
        self.assertEqual(close.call_args_list, [mock.call(524), mock.call(525)])
        rmdir.assert_not_called()

    def test_missing_kill_and_pidfd_stays_unsafe(self):
        self.create_cgroup('123\n', '1')
        with mock.patch.object(os, 'pidfd_open', None, create=True):
            report = remote_recovery.recover(CASE_ID, self.root)
        self.assertFalse(report['safe'])
        self.assertEqual(report['remaining'], [123])
        self.assertIn('without pidfds', report['errors'][0])

    def test_empty_cgroup_with_failed_removal_stays_unsafe(self):
        self.create_cgroup()
        with mock.patch.object(Path, 'rmdir', side_effect=PermissionError(errno.EACCES, 'denied')):
            report = remote_recovery.recover(CASE_ID, self.root)
        self.assertFalse(report['safe'])
        self.assertIn('denied', report['errors'][0])

    def test_invalid_case_id_is_rejected(self):
        report = remote_recovery.recover('invalid', self.root)
        self.assertFalse(report['safe'])
        self.assertIn('Invalid recovery Case ID', report['errors'])

    def test_controller_launch_joins_case_cgroup_before_exec(self):
        with mock.patch.object(remote_recovery.os, 'execv') as execute:
            remote_recovery.launch(CASE_ID, 'printf "literal command\\n"', self.root)
        self.assertEqual((self.cgroup / 'cgroup.procs').read_text(), f'{os.getpid()}\n')
        execute.assert_called_once_with('/bin/sh', ['/bin/sh', '-c', 'printf "literal command\\n"'])
        with self.assertRaisesRegex(ValueError, 'Invalid recovery Case ID'):
            remote_recovery.launch('invalid', 'true', self.root)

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
        self.assertIn(f'pccl-recovery-{CASE_ID}', command)
        self.assertIn('cgroup.procs', command)
        self.assertIn("' || exit; sleep 1", command)
        self.assertIn("sleep 1", command)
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
        blocked_cgroup = self.root / 'not-a-directory'
        blocked_cgroup.write_text('')
        wrapper = self.root / 'cluster_case_ssh.sh'
        wrapper.write_text(WRAPPER.read_text().replace(
            'REAL_SSH=/run/cluster/bin/cluster-ssh', f'REAL_SSH={real_ssh}').replace(
            'cgroup="/sys/fs/cgroup/pccl-recovery-$PCCL_CASE_ID"', f'cgroup={blocked_cgroup}'))
        wrapper.chmod(0o755)
        result = subprocess.run(
            [str(wrapper), '/x/cluster-ssh', 'worker.example', 'touch', str(marker)],
            env=dict(os.environ, PCCL_CASE_ID=CASE_ID), capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(marker.exists())


if __name__ == '__main__':
    unittest.main()
