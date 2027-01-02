# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import csv
import errno
import io
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import run_cases

RELEASE_SCOPE = run_cases._release_scope


SOURCE = 'a' * 40
RUNNER = 'b' * 40
HEADER = '# size count type redop root cpu_time algbw busbw #wrong cpu_time algbw busbw #wrong'
UNITS = '#   (B)   (elements)   us   GB/s   us   GB/s'
SUMMARY = '# Out of bounds values : 0 OK'


def probe_child_enrollment(leaf):
    # Observe population while the child is still enrolled. Opening without
    # O_CREAT also rejects a non-cgroup directory instead of creating a file.
    child_code = '''
import os
from pathlib import Path
import sys

leaf = Path(sys.argv[1])
with os.fdopen(os.open(leaf / 'cgroup.procs', os.O_WRONLY), 'w') as stream:
    stream.write(f'{os.getpid()}\\n')
if 'populated 1' not in (leaf / 'cgroup.events').read_text().splitlines():
    raise RuntimeError('cgroup did not report the enrolled child')
'''
    completed = subprocess.run([sys.executable, '-SB', '-c', child_code, str(leaf)],
                               capture_output=True, text=True, timeout=5)
    if completed.returncode:
        raise OSError(f'cgroup child enrollment probe failed: {completed.stderr.strip()}')


class CsvRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not callable(getattr(os, 'pidfd_open', None)) or not callable(getattr(signal, 'pidfd_send_signal', None)):
                raise OSError('real containment tests require both pidfd APIs')
            # Symbols can exist even when the kernel or syscall policy rejects them.
            fd = os.pidfd_open(os.getpid())
            try:
                signal.pidfd_send_signal(fd, 0)
            finally:
                os.close(fd)
            leaf = run_cases._new_local_scope({})
            try:
                probe_child_enrollment(leaf)
            finally:
                RELEASE_SCOPE(leaf)
            cls.real_scope = True
        except (OSError, ValueError, subprocess.SubprocessError):
            cls.real_scope = False
            if os.getenv('PCCL_TEST_REQUIRE_CASE_CGROUP') == '1':
                raise

    def require_scope(self):
        if not self.real_scope:
            self.skipTest('requires usable pidfds and a delegated Linux cgroup v2')

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        if not self.real_scope:
            # Format/command tests still launch real shells on laptops and
            # unprivileged CI. Only kernel-containment tests require a worker.
            for patch in (mock.patch.object(run_cases, '_new_local_scope', return_value=self.root),
                          mock.patch.object(run_cases, '_release_scope', return_value=False)):
                patch.start()
                self.addCleanup(patch.stop)
        self.input = self.root / 'input'
        (self.input / 'envs').mkdir(parents=True)
        self.test_root = self.root / 'build-output'
        self.runner = self.test_root / 'pccl-tests'
        self.binary = self.runner / 'build'
        self.binary.mkdir(parents=True)
        (self.test_root / 'lib').mkdir()
        helpers = self.test_root / 'pccl' / '.github' / 'xtest'
        (helpers / 'cluster-bin').mkdir(parents=True)
        for name in ('cluster-ssh', 'cluster-exec', 'cluster_case_ssh.sh'):
            (helpers / 'cluster-bin' / name).write_text('# test helper\n')
        (helpers / 'remote_recovery.py').write_text(
            'import os, sys\n'
            "launch = next(arg for arg in sys.argv if arg.startswith('--launch='))\n"
            "os.execv('/bin/sh', ['/bin/sh', '-c', launch.partition('=')[2]])\n")
        (self.runner / 'run_test.py').write_text(
            'import os, sys\n'
            'print("arguments=" + repr(sys.argv[1:]))\n'
            'print("executable=" + sys.executable)\n'
            'print("version=" + ".".join(str(part) for part in sys.version_info[:2]))\n'
            'print("marker=" + os.environ.get("TEST_MARKER", ""))\n'
            'print("devices=" + os.environ.get("HGGC_VISIBLE_DEVICES", ""))\n', encoding='utf-8')
        (self.runner / 'run_test_config.py').write_text('# test fixture\n', encoding='utf-8')
        (self.input / 'export.json').write_text(json.dumps({
            'format_version': 1, 'source_revision': SOURCE, 'runner_revision': RUNNER,
            'xtest_version': '0.14.0'}) + '\n')
        (self.input / 'envs' / 'suite.env').write_text(
            'TEST_MARKER=from shared env\n'
            'PATH=/sdk/bin:$PATH\n'
            'LD_LIBRARY_PATH=/sdk/lib:$LD_LIBRARY_PATH\n')
        self.output_number = 0

    def tearDown(self):
        self.temporary.cleanup()

    def write_csv(self, name, fields, rows):
        with (self.input / name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)

    def inputs(self, cases, nodes=1, timeout=10, profile='standard'):
        suite = {'plan': 'plan', 'suite': 'suite', 'nodes': str(nodes),
                 'cards_per_node': '8', 'timeout': str(timeout), 'env': 'suite.env'}
        self.write_csv('suites.csv', run_cases.SUITE_FIELDS, [suite])
        rows = []
        for index, case in enumerate(cases):
            rows.append({'plan': 'plan', 'suite': 'suite', 'name': case.get('name', f'case_{index}'),
                         'check': case.get('check', 'exit_code'), 'cmd': case['cmd']})
            if 'timeout_cap_seconds' in case:
                rows[-1]['timeout_cap_seconds'] = case['timeout_cap_seconds']
        fields = run_cases.CAPPED_CASE_FIELDS if any('timeout_cap_seconds' in r for r in rows) else run_cases.CASE_FIELDS
        self.write_csv(f'{profile}.csv', fields, rows)
        return run_cases.load_inputs(self.input, profile)

    def execute(self, inputs, hostfile=None, mpi_interface=None, build_identity=None,
                map_nvidia_devices=False, nvidia_devices=None):
        self.output_number += 1
        if build_identity is None:
            build_identity = {'schema_version': 1, 'pccl_revision': 'c' * 40,
                              'pccl_tests_revision': inputs['metadata']['runner_revision'],
                              'build_profile': inputs['profile'], 'artifact_sha256': 'd' * 64}
        with mock.patch.object(run_cases, '_capture_dmesg') as self.capture_dmesg, self.mock_worker_transport():
            environment = {'PATH': '/usr/bin:/bin', 'LD_LIBRARY_PATH': '', 'PPU_HOME': '/sdk'}
            if nvidia_devices is not None:
                environment['NVIDIA_VISIBLE_DEVICES'] = nvidia_devices
            return run_cases.run_all(
                inputs, self.test_root, self.binary, self.root / f'output-{self.output_number}', hostfile,
                environment, mpi_interface=mpi_interface, build_identity=build_identity,
                map_nvidia_devices=map_nvidia_devices)

    def mock_worker_transport(self):
        run = subprocess.run

        def execute(command, *args, **kwargs):
            if command[:5] == ['timeout', '-k', '2s', '10s', 'cluster-exec']:
                return subprocess.CompletedProcess(command, 0, '{"safe": true}\n', '')
            return run(command, *args, **kwargs)

        return mock.patch.object(subprocess, 'run', side_effect=execute)

    def test_810e_device_allocation_is_mapped_and_forwarded(self):
        inputs = self.inputs([
            {'cmd': '/usr/bin/printenv HGGC_VISIBLE_DEVICES', 'name': 'default'},
            {'cmd': 'HGGC_VISIBLE_DEVICES=0,3 /usr/bin/printenv HGGC_VISIBLE_DEVICES', 'name': 'inline'},
            {'cmd': 'python run_test.py --devices 0,3', 'name': 'runner'},
        ])
        rows = self.execute(inputs, map_nvidia_devices=True, nvidia_devices='9,11,14,17')
        self.assertEqual([row['status'] for row in rows], ['PASSED'] * 3)
        self.assertEqual((self.root / 'output-1/plan/suite/default/raw.log').read_text().strip(), '9,11,14,17')
        self.assertEqual((self.root / 'output-1/plan/suite/inline/raw.log').read_text().strip(), '9,17')
        runner_log = (self.root / 'output-1/plan/suite/runner/raw.log').read_text()
        self.assertIn("'--devices', '9,17'", runner_log)
        self.assertIn('devices=9,11,14,17', runner_log)
        mpi = run_cases._with_device_environment('mpirun -np 2 true', '9,17')
        self.assertIn('mpirun -x HGGC_VISIBLE_DEVICES=9,17 -np 2', mpi)
        quoted = run_cases._with_device_environment("python run_test.py --mpi-options='-np 2'", '9,17')
        self.assertIn("--mpi-options='-x HGGC_VISIBLE_DEVICES=9,17 -np 2'", quoted)

        sparse = self.execute(self.inputs([{'cmd': 'HGGC_VISIBLE_DEVICES=0,3 /usr/bin/printenv HGGC_VISIBLE_DEVICES'}]),
                              map_nvidia_devices=True, nvidia_devices='8,13')
        self.assertEqual(sparse[0]['status'], 'FAILED')
        self.assertIn('requires 4 PPUs but only 2 were allocated', sparse[0]['error'])

    def test_810e_device_allocation_rejects_invalid_or_out_of_range_selection(self):
        with self.assertRaisesRegex(ValueError, 'finite'):
            run_cases._allocated_devices({'NVIDIA_VISIBLE_DEVICES': 'all'})
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            run_cases._allocated_devices({'NVIDIA_VISIBLE_DEVICES': '9,9'})
        rows = self.execute(self.inputs([{'cmd': 'HGGC_VISIBLE_DEVICES=0,1,4 true'}]),
                            map_nvidia_devices=True, nvidia_devices='9,11')
        self.assertEqual(rows[0]['status'], 'FAILED')
        self.assertIn('requires 5 PPUs but only 2 were allocated', rows[0]['error'])

    def test_quoted_device_selections_are_mapped_without_changing_topology(self):
        for quote in ("'", '"'):
            for prefix in ("HGGC_VISIBLE_DEVICES=", "--devices=", "--devices "):
                command = f"{prefix}{quote}0,3{quote}"
                for physical, expected in ((True, "9,17"), (False, "0,3")):
                    with self.subTest(command=command, physical=physical):
                        mapped, effective, _ = run_cases._map_case_devices(
                            command, [9, 11, 14, 17], physical=physical)
                        self.assertEqual(mapped, f"{prefix}{quote}{expected}{quote}")
                        self.assertEqual(effective, expected)
                        shlex.split(mapped)
                with self.assertRaisesRegex(ValueError, "requires 4 PPUs but only 2"):
                    run_cases._map_case_devices(command, [9, 11])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            run_cases._map_case_devices("HGGC_VISIBLE_DEVICES='0,1' run_test.py --devices=\"0,3\"",
                                       [9, 11, 14, 17])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run_cases._map_case_devices("HGGC_VISIBLE_DEVICES='0,0' true", [9, 11])

    def test_quoted_inline_device_assignment_cannot_override_pod_mapping(self):
        rows = self.execute(self.inputs([
            {"cmd": "HGGC_VISIBLE_DEVICES='0,1' /usr/bin/printenv HGGC_VISIBLE_DEVICES"},
            {"cmd": 'HGGC_VISIBLE_DEVICES="0,1" /usr/bin/printenv HGGC_VISIBLE_DEVICES'},
            {"cmd": "python run_test.py --devices '0,1'"},
            {"cmd": 'python run_test.py --devices="0,1"'},
        ]), map_nvidia_devices=True, nvidia_devices='9,11')
        self.assertEqual([row['status'] for row in rows], ['PASSED'] * 4)
        for index in (0, 1):
            self.assertEqual((self.root / f'output-1/plan/suite/case_{index}/raw.log')
                             .read_text().strip(), '9,11')
        for index in (2, 3):
            self.assertIn('9,11', (self.root / f'output-1/plan/suite/case_{index}/raw.log').read_text())

    def test_device_mapping_is_opt_in(self):
        rows = self.execute(self.inputs([{'cmd': 'HGGC_VISIBLE_DEVICES=0,3 /usr/bin/printenv HGGC_VISIBLE_DEVICES'}]),
                            nvidia_devices='9,11,14,17')
        self.assertEqual(rows[0]['status'], 'PASSED')
        self.assertEqual((self.root / 'output-1/plan/suite/case_0/raw.log').read_text().strip(), '0,3')

    def test_pccl_socket_environment_is_forwarded_when_explicitly_selected(self):
        selected = {'PCCL_SOCKET_FAMILY': 'AF_INET6', 'PCCL_SOCKET_IFNAME': 'bond0'}
        with mock.patch.dict(os.environ, selected, clear=False):
            direct = run_cases._with_pccl_socket_environment('mpirun -np 2 true')
            self.assertIn('mpirun -x PCCL_SOCKET_FAMILY=AF_INET6 -x PCCL_SOCKET_IFNAME=bond0 -np 2', direct)
            quoted = run_cases._with_pccl_socket_environment("python run_test.py --mpi-options='-np 2'")
            self.assertIn("--mpi-options='-x PCCL_SOCKET_FAMILY=AF_INET6 -x PCCL_SOCKET_IFNAME=bond0 -np 2'", quoted)
            existing = run_cases._with_pccl_socket_environment(
                'mpirun -x PCCL_SOCKET_FAMILY=AF_INET -x PCCL_SOCKET_IFNAME=eth0 -np 2 true')
            self.assertEqual(existing, 'mpirun -x PCCL_SOCKET_FAMILY=AF_INET -x PCCL_SOCKET_IFNAME=eth0 -np 2 true')

    def test_device_environment_preserves_terminal_mpi_options_path_quotes(self):
        for quote in ("'", '"'):
            with self.subTest(quote=quote):
                command = (f"python run_test.py --mpi-options={quote}--hostfile /hosts "
                           f"-x PATH=/usr/bin{quote} --cross-node gdr")
                rewritten = run_cases._with_device_environment(
                    command, "0,1", logical=True, path="/wrappers:/usr/bin")
                arguments = shlex.split(rewritten)
                mpi_options = next(arg.split("=", 1)[1] for arg in arguments
                                   if arg.startswith("--mpi-options="))
                self.assertEqual(shlex.split(mpi_options),
                                 ["-x", "HGGC_VISIBLE_DEVICES=0,1",
                                  "-x", "PCCL_LOGICAL_VISIBLE_DEVICES=0,1",
                                  "--hostfile", "/hosts", "-x", "PATH=/wrappers:/usr/bin"])
                self.assertEqual(arguments[-2:], ["--cross-node", "gdr"])

    def test_device_environment_replaces_direct_mpi_path(self):
        command = "mpirun -x PATH=/usr/bin -np 2 all_reduce_perf"
        rewritten = run_cases._with_device_environment(
            command, "0,1", logical=True, path="/wrappers:/usr/bin")
        self.assertEqual(shlex.split(rewritten),
                         ["mpirun", "-x", "HGGC_VISIBLE_DEVICES=0,1",
                          "-x", "PCCL_LOGICAL_VISIBLE_DEVICES=0,1",
                          "-x", "PATH=/wrappers:/usr/bin", "-np", "2", "all_reduce_perf"])

    def test_multi_node_device_selection_is_mapped_per_worker(self):
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        rows = self.execute(self.inputs([{'cmd': 'mpirun -x PATH={path} --hostfile {hostfile} -np 2 true'}], nodes=2), hostfile,
                            map_nvidia_devices=True, nvidia_devices='9,11')
        command = (self.root / 'output-1/plan/suite/case_0/command.txt').read_text()
        self.assertIn('PCCL_LOGICAL_VISIBLE_DEVICES=0,1', command)
        self.assertIn('device-map-wrappers', command)
        self.assertNotIn('-x HGGC_VISIBLE_DEVICES=9,11', command)

        real = self.root / 'real-bin'
        real.mkdir()
        benchmark = real / 'all_reduce_perf'
        benchmark.write_text('#!/bin/sh\nprintf "%s" "$HGGC_VISIBLE_DEVICES"\n')
        benchmark.chmod(0o755)
        wrappers = run_cases._stage_device_wrappers(self.test_root)
        for allocated, expected in (('9,11', '9,11'), ('2,4', '2,4'),
                                    (' 009 , 011 ', '9,11'), ('0,12', '0,12')):
            environment = dict(os.environ, NVIDIA_VISIBLE_DEVICES=allocated,
                               PCCL_LOGICAL_VISIBLE_DEVICES='0,1',
                               PATH=str(wrappers) + os.pathsep + str(real) + os.pathsep + '/usr/bin:/bin')
            result = subprocess.run(['all_reduce_perf'],
                                    env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, expected)
        environment = dict(os.environ, NVIDIA_VISIBLE_DEVICES='9',
                           PCCL_LOGICAL_VISIBLE_DEVICES='0,1',
                           PATH=str(wrappers) + os.pathsep + str(real) + os.pathsep + '/usr/bin:/bin')
        result = subprocess.run(['all_reduce_perf'], env=environment,
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('exceeds this worker', result.stderr)

    def test_multi_node_mapping_rejects_invalid_worker_allocations_before_exec(self):
        real = self.root / 'real-bin'
        real.mkdir()
        marker = self.root / 'benchmark-started'
        benchmark = real / 'all_reduce_perf'
        benchmark.write_text('#!/bin/sh\n: > "$BENCHMARK_MARKER"\n'
                             'printf "%s" "$HGGC_VISIBLE_DEVICES"\n')
        benchmark.chmod(0o755)
        wrappers = run_cases._stage_device_wrappers(self.test_root)
        invalid = ('', ' ', 'all', 'ALL', 'void', 'none', '9,9', '9,09', '09,9',
                   '0,00', '9,,11', ',9', '9,', '-1', '9,-1', '1.0', '1e1',
                   '9,eleven', '9\n11', '9,10\n11')
        for allocated in invalid:
            with self.subTest(allocated=allocated):
                with self.assertRaises(ValueError):
                    run_cases._allocated_devices({'NVIDIA_VISIBLE_DEVICES': allocated})
                environment = dict(os.environ, NVIDIA_VISIBLE_DEVICES=allocated,
                                   PCCL_LOGICAL_VISIBLE_DEVICES='0',
                                   BENCHMARK_MARKER=str(marker),
                                   PATH=str(wrappers) + os.pathsep + str(real) + os.pathsep + '/usr/bin:/bin')
                result = subprocess.run(['all_reduce_perf'], env=environment,
                                        capture_output=True, text=True, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('NVIDIA_VISIBLE_DEVICES', result.stderr)
                self.assertEqual(result.stdout, '')
                self.assertFalse(marker.exists(), 'Invalid allocation launched the benchmark')

    def test_multi_node_mapping_rejects_out_of_range_logical_indices(self):
        with self.assertRaisesRegex(ValueError, 'requires 4 PPUs but only 2 were allocated'):
            run_cases._map_case_devices('HGGC_VISIBLE_DEVICES=0,3 true', [9, 11], physical=False)

    def test_dmesg_is_captured_only_for_failed_cases(self):
        rows = self.execute(self.inputs([{'cmd': 'exit 1'}, {'cmd': 'true'}]))
        self.assertEqual([row['status'] for row in rows], ['FAILED', 'PASSED'])
        self.capture_dmesg.assert_called_once()
        case, runtime = self.capture_dmesg.call_args.args
        self.assertEqual(case['name'], 'case_0')
        self.assertEqual(runtime['output'], (self.root / 'output-1').resolve())

    def test_dmesg_capture_writes_local_and_worker_logs(self):
        case = {'plan': 'plan', 'suite': 'suite', 'name': 'case', 'suite_spec': {'nodes': 1}}
        runtime = {'output': self.root, 'hostfile': None}
        directory = self.root / 'plan/suite/case'
        directory.mkdir(parents=True)
        completed = mock.Mock(stdout=b'kernel diagnostic\n', returncode=0)
        with mock.patch.object(run_cases.subprocess, 'run', return_value=completed) as invoke:
            run_cases._capture_dmesg(case, runtime)
        self.assertEqual((directory / 'dmesg.log').read_bytes(), b'kernel diagnostic\n')
        self.assertEqual(invoke.call_args.args[0], ['dmesg'])

        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a slots=2\nworker-b slots=2\n')
        case['suite_spec']['nodes'] = 2
        runtime['hostfile'] = hostfile
        with mock.patch.object(run_cases.subprocess, 'run', return_value=completed) as invoke:
            run_cases._capture_dmesg(case, runtime)
        self.assertEqual((directory / 'dmesg-worker-0.log').read_bytes(), b'kernel diagnostic\n')
        self.assertEqual((directory / 'dmesg-worker-1.log').read_bytes(), b'kernel diagnostic\n')
        self.assertCountEqual([call.args[0] for call in invoke.call_args_list],
                              [['cluster-ssh', 'worker-a', 'dmesg'], ['cluster-ssh', 'worker-b', 'dmesg']])

    def test_dmesg_capture_is_concurrent_and_best_effort(self):
        case = {'plan': 'plan', 'suite': 'suite', 'name': 'case', 'suite_spec': {'nodes': 2}}
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        directory = self.root / 'plan/suite/case'
        directory.mkdir(parents=True)
        runtime = {'output': self.root, 'hostfile': hostfile}
        barrier = threading.Barrier(2)

        def capture(*args, **kwargs):
            barrier.wait(timeout=2)
            return mock.Mock(stdout=b'kernel diagnostic\n', returncode=0)

        with mock.patch.object(run_cases.subprocess, 'run', side_effect=capture):
            run_cases._capture_dmesg(case, runtime)
        self.assertTrue((directory / 'dmesg-worker-0.log').is_file())
        self.assertTrue((directory / 'dmesg-worker-1.log').is_file())

        runtime['hostfile'] = self.root / 'missing-hosts'
        run_cases._capture_dmesg(case, runtime)
        self.assertIn('Unable to capture dmesg', (directory / 'dmesg.log').read_text())
        hostfile.write_text('# no workers\n')
        runtime['hostfile'] = hostfile
        run_cases._capture_dmesg(case, runtime)
        self.assertIn('No workers are available', (directory / 'dmesg.log').read_text())

    def test_verified_build_identity_is_retained_with_results(self):
        inputs = self.inputs([{'cmd': 'printf "build identity\\n"'}])
        record = {'schema_version': 1, 'pccl_revision': 'c' * 40, 'pccl_tests_revision': RUNNER,
                  'build_profile': 'standard', 'artifact_sha256': 'd' * 64}
        path = self.root / 'output_standard.build.json'
        path.write_text(json.dumps(record))
        identity = run_cases._verified_build_identity(inputs, path, 'c' * 40, RUNNER, 'd' * 64)
        rows = self.execute(inputs, build_identity=identity)
        self.assertEqual(rows[0]['status'], 'PASSED')
        retained = json.loads((self.root / 'output-1/build.json').read_text())
        self.assertEqual(retained, record)
        with self.assertRaisesRegex(ValueError, 'Build record differs'):
            run_cases._verified_build_identity(inputs, path, 'e' * 40, RUNNER, 'd' * 64)

    def test_build_identity_uses_the_archive_pccl_tests_revision_not_the_fixture(self):
        # A build paired with a pccl-tests branch records that revision, not the fixture's
        # runner_revision, so the comparison must take the revision the workflow resolved.
        inputs = self.inputs([{'cmd': 'printf "build identity\\n"'}])
        record = {'schema_version': 1, 'pccl_revision': 'c' * 40, 'pccl_tests_revision': 'e' * 40,
                  'build_profile': 'standard', 'artifact_sha256': 'd' * 64}
        path = self.root / 'output_standard.build.json'
        path.write_text(json.dumps(record))
        identity = run_cases._verified_build_identity(inputs, path, 'c' * 40, 'e' * 40, 'd' * 64)
        self.assertEqual(identity, record)
        with self.assertRaisesRegex(ValueError, 'Build record differs'):
            run_cases._verified_build_identity(inputs, path, 'c' * 40, RUNNER, 'd' * 64)

    def test_csv_shell_text_and_raw_log_are_preserved(self):
        command = "printf '%s\\n' 'USER=root NCCL WARN https://example.invalid/a,b \"quoted\" @tag'"
        rows = self.execute(self.inputs([{'cmd': command}]))
        self.assertEqual(rows[0]['status'], 'PASSED')
        raw = self.root / 'output-1/plan/suite/case_0/raw.log'
        self.assertEqual(raw.read_text(), 'USER=root NCCL WARN https://example.invalid/a,b "quoted" @tag\n')
        selected = self.inputs([{'cmd': command}])['cases'][0]['cmd']
        self.assertEqual(selected, command)
        self.assertNotIn('xtest', sys.modules)
        self.assertNotIn('mmengine', sys.modules)

    def test_single_node_failure_does_not_stop_following_case(self):
        rows = self.execute(self.inputs([{'cmd': 'printf "first failed\\n"; exit 7'},
                                     {'cmd': 'printf "second ran\\n"'}]))
        self.assertEqual([row['status'] for row in rows], ['FAILED', 'PASSED'])
        self.assertEqual(rows[0]['return_code'], 7)
        self.assertTrue((self.root / 'output-1/plan/suite/case_1/raw.log').is_file())

    def test_runner_staging_and_shared_environment(self):
        rows = self.execute(self.inputs([{'cmd': "python3 run_test.py --value 'a,b \"quoted\"'"}]))
        self.assertEqual(rows[0]['status'], 'PASSED')
        text = (self.root / 'output-1/plan/suite/case_0/raw.log').read_text()
        self.assertIn('arguments=' + repr(['--value', 'a,b "quoted"']), text)
        self.assertIn('marker=from shared env', text)
        self.assertIn('version=' + '.'.join(str(part) for part in sys.version_info[:2]), text)
        work = self.root / 'output-1/plan/suite/case_0/work'
        self.assertEqual((work / 'run_test.py').resolve(), (self.runner / 'run_test.py').resolve())
        self.assertEqual((work / 'run_test_config.py').resolve(), (self.runner / 'run_test_config.py').resolve())
        self.assertEqual((work / 'build').resolve(), self.binary.resolve())

    def test_validation_summary_is_required(self):
        passing = self.execute(self.inputs([{'cmd': f"printf '%s\\n' '{SUMMARY}'", 'check': 'validation_summary'}]))
        self.assertEqual(passing[0]['status'], 'PASSED')
        failing = self.execute(self.inputs([{'cmd': 'printf "no summary\\n"', 'check': 'validation_summary'}]))
        self.assertEqual(failing[0]['status'], 'FAILED')
        self.assertIn('validation summary', failing[0]['error'])

    def performance_command(self, rows='16 4 float sum -1 12.5 1.25 0.75 0 10.0 1.5 0.9 0'):
        log = self.test_root / 'performance.log'
        log.write_text('\n'.join([
            'NCCL WARN this warning must stay verbatim', '# out-of-place in-place', HEADER, UNITS,
            rows, SUMMARY, '# Avg bus bandwidth : 0.9', 'NO_BASELINE sample_spread=200%']) + '\n')
        return f'cat {log}'

    def test_gin_binaries_stage_rank_local_device_wrappers(self):
        expected = {
            'ginGetBW_perf', 'ginGetLatency_ping_perf', 'ginPutBW_perf',
            'ginPutLatency_ping_perf', 'ginPutLatency_pingPong_perf', 'ginSignalBW_perf',
            'ginSignalLatency_ping_perf', 'ginSignalLatency_pingPong_perf',
        }
        self.assertLessEqual(expected, set(run_cases.DEVICE_WRAPPER_BINARIES))
        directory = run_cases._stage_device_wrappers(self.test_root)
        for name in expected:
            with self.subTest(binary=name):
                wrapper = directory / name
                self.assertTrue(wrapper.is_symlink())
                self.assertEqual(wrapper.resolve(), run_cases.Path(__file__).with_name('device_map_exec.sh').resolve())

    def test_performance_is_recorded_without_baseline_or_stability_gate(self):
        rows = self.execute(self.inputs([{'cmd': self.performance_command(), 'check': 'performance'}]))
        self.assertEqual(rows[0]['status'], 'PASSED')
        metrics = self.root / 'output-1/plan/suite/case_0/metrics.csv'
        with metrics.open(newline='') as stream:
            values = list(csv.DictReader(stream))
        self.assertEqual(len(values), 2)
        self.assertEqual({row['placement'] for row in values}, {'out-of-place', 'in-place'})
        self.assertEqual(values[0]['time_kind'], 'cpu_time')
        raw = (self.root / 'output-1/plan/suite/case_0/raw.log').read_text()
        self.assertIn('NCCL WARN this warning must stay verbatim', raw)
        self.assertIn('NO_BASELINE sample_spread=200%', raw)

    def test_rma_single_layout_is_scoped_away_from_other_performance_suites(self):
        log = self.test_root / 'rma-single-layout.log'
        measurement = '64 8 float null -1 31.33 1.25 0.75 0'
        log.write_text('\n'.join([HEADER, measurement, SUMMARY]) + '\n')
        rma_case = {'suite': 'rma_perf_shm_single_node_suite', 'check': 'performance'}
        rows = run_cases._check_result(rma_case, 0, log)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['placement'], 'out-of-place')
        self.assertEqual(rows[0]['size'], '64')
        self.assertEqual(rows[0]['algbw'], '1.25')
        with self.assertRaisesRegex(ValueError, 'Truncated or malformed performance table row'):
            run_cases._check_result(
                {'suite': 'op_perf_shm_single_node_suite', 'check': 'performance'}, 0, log)
        log.write_text('\n'.join([HEADER, '64 8 float null', SUMMARY]) + '\n')
        with self.assertRaisesRegex(ValueError, 'Truncated or malformed performance table row'):
            run_cases._check_result(rma_case, 0, log)

    def test_performance_requires_measurements_and_valid_data(self):
        rows = self.execute(self.inputs([{'cmd': f"printf '%s\\n' '{SUMMARY}'", 'check': 'performance'}]))
        self.assertEqual(rows[0]['status'], 'FAILED')
        self.assertIn('Missing performance table', rows[0]['error'])
        command = self.performance_command('16 4 float sum -1 12.5 1.25 0.75 1 10.0 1.5 0.9 0')
        rows = self.execute(self.inputs([{'cmd': command, 'check': 'performance'}]))
        self.assertEqual(rows[0]['status'], 'FAILED')
        self.assertIn('wrong values', rows[0]['error'])

    def test_timeout_terminates_case_and_preserves_log(self):
        rows = self.execute(self.inputs([{'cmd': 'printf "before timeout\\n"; exec sleep 30'}], timeout=1))
        self.assertEqual(rows[0]['status'], 'TIMEOUT')
        self.assertLess(rows[0]['duration_seconds'], 5)
        self.assertIn('before timeout', (self.root / 'output-1/plan/suite/case_0/raw.log').read_text())

    def test_capped_timeout_reaps_runner_subgroup_before_next_case(self):
        self.require_scope()
        # A real subgroup owns a resource and ignores TERM. The following
        # Case must be able to acquire it immediately, not after a grace sleep.
        lock = self.root / 'device.lock'
        (self.runner / 'run_test.py').write_text(
            'import fcntl, os, signal, sys, time\n'
            f'f = open({str(lock)!r}, "a")\n'
            'if "--check-lock" in sys.argv:\n'
            '    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
            '    sys.exit(0)\n'
            'os.setpgrp()\n'
            'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
            'fcntl.flock(f, fcntl.LOCK_EX)\n'
            'print("isolated runner started", flush=True)\n'
            'time.sleep(8)\n')
        rows = self.execute(self.inputs([
            {'cmd': 'python3 run_test.py; :', 'timeout_cap_seconds': 3},
            {'cmd': 'python3 run_test.py --check-lock'},
        ], timeout=10))
        self.assertIn('isolated runner started',
                      (self.root / 'output-1/plan/suite/case_0/raw.log').read_text())
        self.assertEqual([row['status'] for row in rows], ['TIMEOUT', 'PASSED'])
        self.assertEqual(rows[0]['error'], 'Case exceeded 3 seconds')

    def test_optional_cap_can_never_extend_the_suite_deadline(self):
        inputs = self.inputs([{'cmd': 'exec sleep 2', 'timeout_cap_seconds': 180}, {'cmd': 'true'}], timeout=1)
        self.assertNotIn('timeout_cap_seconds', inputs['cases'][1])
        rows = self.execute(inputs)
        self.assertEqual([row['status'] for row in rows], ['TIMEOUT', 'PASSED'])
        self.assertIn('Case exceeded 1 seconds', rows[0]['error'])

    def test_invalid_case_timeout_caps_are_rejected_during_prepare(self):
        for value in ('0', '-1', '+1', '01', '1.5', ' 2', 'true'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'Case timeout cap'):
                self.inputs([{'cmd': 'true', 'timeout_cap_seconds': value}])

    def test_missing_delegation_stops_before_launch(self):
        with mock.patch.object(run_cases, '_new_local_scope', side_effect=PermissionError('no delegation')), \
                mock.patch.object(subprocess, 'Popen') as launch:
            rows = self.execute(self.inputs([{'cmd': 'true'}, {'cmd': 'true'}]))
        launch.assert_not_called()
        self.assertEqual([r['status'] for r in rows], ['FAILED', 'NOT_RUN'])
        self.assertIn('no delegation', rows[1]['error'])

    def test_own_cgroup_resolves_mounts_and_checks_membership(self):
        mount_point = self.root / 'cgroup view'
        escaped_mount_point = str(mount_point).replace(' ', r'\040')
        (mount_point / 'job').mkdir(parents=True)
        procs = mount_point / 'job/cgroup.procs'
        procs.write_text(f'{os.getpid()}\n')
        read_text = Path.read_text

        def read_proc(path, *args, **kwargs):
            if str(path) == '/proc/self/cgroup':
                return f'0::{membership}\n'
            if str(path) == '/proc/self/mountinfo':
                return f'42 21 0:26 {mount_root} {escaped_mount_point} rw - {fs_type} cgroup rw\n'
            return read_text(path, *args, **kwargs)

        with mock.patch.object(Path, 'read_text', read_proc):
            for membership, mount_root in (('/delegated/job', '/delegated'),
                                           ('/job', '/'), ('/job', '/..')):
                with self.subTest(membership=membership, mount_root=mount_root):
                    fs_type = 'cgroup2'
                    self.assertEqual(run_cases._own_cgroup(), mount_point / 'job')
                    fs_type = 'cgroup'
                    with self.assertRaisesRegex(OSError, 'Cannot identify'):
                        run_cases._own_cgroup()
            membership, mount_root, fs_type = '/delegated/job', '/delegated', 'cgroup2'
            procs.write_text(f'{os.getpid()}0\n')
            with self.assertRaisesRegex(OSError, 'Cannot identify'):
                run_cases._own_cgroup()

    def test_own_cgroup_skips_read_only_views_before_writable_mount(self):
        views = [self.root / name for name in ('ro-mount', 'ro-superblock', 'writable')]
        for view in views:
            (view / 'job').mkdir(parents=True)
            (view / 'job/cgroup.procs').write_text(f'{os.getpid()}\n')
        entries = [
            f'42 21 0:26 /delegated {views[0]} ro,nosuid - cgroup2 cgroup rw',
            f'43 21 0:27 /delegated {views[1]} rw,nosuid - cgroup2 cgroup ro',
            f'44 21 0:26 /delegated {views[2]} rw,nosuid - cgroup2 cgroup rw',
        ]
        read_text = Path.read_text

        def read_proc(path, *args, **kwargs):
            if str(path) == '/proc/self/cgroup':
                return '0::/delegated/job\n'
            if str(path) == '/proc/self/mountinfo':
                return '\n'.join(entries)
            return read_text(path, *args, **kwargs)

        with mock.patch.object(Path, 'read_text', read_proc):
            self.assertEqual(run_cases._own_cgroup(), views[2] / 'job')
            entries.pop()
            with self.assertRaisesRegex(OSError, 'Cannot identify'):
                run_cases._own_cgroup()

    def test_rejected_enrollment_never_executes_the_command(self):
        leaf = self.root / 'reject-attach'
        (leaf / 'cgroup.procs').mkdir(parents=True)
        marker = self.root / 'not-started'
        with mock.patch.object(run_cases, '_new_local_scope', return_value=leaf), \
                mock.patch.object(run_cases, '_release_scope', return_value=False):
            rows = self.execute(self.inputs([{'cmd': f'touch {marker}'}, {'cmd': 'true'}]))
        self.assertFalse(marker.exists())
        self.assertEqual([r['status'] for r in rows], ['FAILED', 'NOT_RUN'])
        self.assertIn('could not join', rows[1]['error'])

    def test_background_process_fails_case_but_not_the_next_one(self):
        self.require_scope()
        rows = self.execute(self.inputs([{'cmd': 'sleep 10 & exit 0'}, {'cmd': 'true'}]))
        self.assertEqual([r['status'] for r in rows], ['FAILED', 'PASSED'])
        self.assertIn('residual local processes', rows[0]['error'])

    def test_empty_pid_sample_does_not_prove_empty_cgroup(self):
        leaf = mock.MagicMock()
        procs = (leaf / 'cgroup.procs').read_text
        procs.side_effect = ['', '41', '41']
        # Use the real cleanup function even on an unprivileged runner.
        with mock.patch.object(run_cases, '_populated', side_effect=[True, True, False]), \
                mock.patch.object(run_cases.time, 'sleep'), \
                mock.patch.object(os, 'pidfd_open', return_value=64, create=True), \
                mock.patch.object(signal, 'pidfd_send_signal', create=True) as send, \
                mock.patch.object(os, 'close'):
            self.assertTrue(RELEASE_SCOPE(leaf))
        send.assert_called_once_with(64, signal.SIGKILL)
        leaf.rmdir.assert_called_once()

    def test_enrollment_race_retries_until_leaf_is_sealed(self):
        leaf = mock.MagicMock()
        leaf.rmdir.side_effect = [OSError(errno.EBUSY, 'launcher joining'), None]
        (leaf / 'cgroup.procs').read_text.return_value = '17'
        with mock.patch.object(run_cases, '_populated', side_effect=[False, True, False]), \
                mock.patch.object(os, 'pidfd_open', return_value=53, create=True), \
                mock.patch.object(signal, 'pidfd_send_signal', create=True) as send, \
                mock.patch.object(os, 'close'), mock.patch.object(run_cases.time, 'sleep'):
            self.assertTrue(RELEASE_SCOPE(leaf))
        send.assert_called_once_with(53, signal.SIGKILL)
        self.assertEqual(leaf.rmdir.call_count, 2)

    def test_detached_forking_worker_is_gone_before_next_case(self):
        self.require_scope()
        lock = self.root / 'inherited.lock'
        (self.runner / 'run_test.py').write_text(
            'import fcntl, os, sys, time\n'
            f'f = open({str(lock)!r}, "a")\n'
            'fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
            'if "check" in sys.argv: sys.exit(0)\n'
            'if os.fork(): sys.exit(0)\n'
            'os.setsid()\n'
            'if os.fork(): os._exit(0)\n'
            'time.sleep(10)\n')
        rows = self.execute(self.inputs([{'cmd': 'python3 run_test.py'}, {'cmd': 'python3 run_test.py check'}]))
        self.assertEqual([r['status'] for r in rows], ['FAILED', 'PASSED'])
        self.assertIn('residual', rows[0]['error'])

    def test_inaccessible_member_does_not_prevent_peer_cleanup_or_confirm_empty(self):
        leaf = mock.MagicMock()
        (leaf / 'cgroup.procs').read_text.return_value = '41 42'
        def send(fd, sig):
            if fd == 41:
                raise PermissionError('denied')
        with mock.patch.object(run_cases, '_populated', return_value=True), \
                mock.patch.object(run_cases.time, 'monotonic', side_effect=[0, 0, 4]), \
                mock.patch.object(run_cases.time, 'sleep'), \
                mock.patch.object(os, 'pidfd_open', side_effect=int, create=True), \
                mock.patch.object(signal, 'pidfd_send_signal', side_effect=send, create=True) as signals, \
                mock.patch.object(os, 'close'):
            with self.assertRaisesRegex(OSError, '41.*denied'):
                RELEASE_SCOPE(leaf)
        self.assertCountEqual(signals.call_args_list, [mock.call(41, signal.SIGKILL), mock.call(42, signal.SIGKILL)])
        leaf.rmdir.assert_not_called()

    def test_without_pidfds_rechecks_scope_after_reaping_only_owned_launcher(self):
        # Use a real child and model the kernel's population flag (also on macOS).
        for surviving_peer in (False, True):
            with self.subTest(peer=surviving_peer), subprocess.Popen(['sleep', '10']) as child:
                leaf = mock.MagicMock()
                (leaf / 'cgroup.procs').read_text.return_value = '123'
                def populated(_):
                    self.assertIsNotNone(child.returncode, 'scope was checked before the child was reaped')
                    return surviving_peer
                with mock.patch.object(run_cases, '_populated', side_effect=populated), \
                        mock.patch.object(run_cases, '_release_scope', wraps=RELEASE_SCOPE), \
                        mock.patch.object(os, 'pidfd_open', None, create=True), \
                        mock.patch.object(signal, 'pidfd_send_signal', None, create=True):
                    if surviving_peer:
                        with self.assertRaisesRegex(OSError, 'without pidfds'):
                            run_cases._finish_local_case(leaf, child)
                        leaf.rmdir.assert_not_called()
                    else:
                        self.assertFalse(run_cases._finish_local_case(leaf, child))
                        leaf.rmdir.assert_called_once()

    def test_real_scope_probe_checks_both_pidfd_apis_and_syscall_permissions(self):
        class Probe(CsvRunnerTests):
            pass
        for missing in ('open', 'send', 'denied'):
            for required in (False, True):
                with self.subTest(missing=missing, required=required), \
                        mock.patch.dict(os.environ, PCCL_TEST_REQUIRE_CASE_CGROUP=str(int(required))), \
                        mock.patch.object(os, 'pidfd_open', None if missing == 'open' else mock.Mock(return_value=41),
                                          create=True), \
                        mock.patch.object(signal, 'pidfd_send_signal', None if missing == 'send' else
                                          mock.Mock(side_effect=PermissionError('denied')), create=True), \
                        mock.patch.object(os, 'close') as close, \
                        mock.patch.object(run_cases, '_new_local_scope') as new_scope:
                    if required:
                        with self.assertRaises(OSError):
                            Probe.setUpClass()
                    else:
                        Probe.setUpClass()
                    self.assertFalse(Probe.real_scope)
                    new_scope.assert_not_called()
                    if missing == 'denied':
                        close.assert_called_once_with(41)

    def test_reap_and_signal_errors_preserve_first_cleanup_error(self):
        child = mock.Mock(returncode=None)
        child.kill.side_effect = PermissionError('signal denied')
        child.wait.side_effect = subprocess.TimeoutExpired('wait', 2)
        with mock.patch.object(run_cases, '_release_scope', side_effect=OSError('remaining PID 123')):
            with self.assertRaisesRegex(OSError, 'remaining PID 123.*signal denied.*launcher reap:.*timed out'):
                run_cases._finish_local_case(self.root, child)

    def test_real_scope_probe_checks_child_enrollment_and_population(self):
        module = sys.modules[__name__]

        class Probe(CsvRunnerTests):
            pass

        for result, failure in ((subprocess.CompletedProcess([], 0, '', ''), None),
                                (subprocess.CompletedProcess([], 1, '', 'migration denied'), 'migration denied'),
                                (subprocess.CompletedProcess([], 1, '', 'not populated'), 'not populated'),
                                (subprocess.TimeoutExpired('enrollment probe', 5), 'timed out')):
            for required in (False, True):
                with self.subTest(failure=failure, required=required), \
                        mock.patch.dict(os.environ, PCCL_TEST_REQUIRE_CASE_CGROUP=str(int(required))), \
                        mock.patch.object(os, 'pidfd_open', return_value=41, create=True), \
                        mock.patch.object(signal, 'pidfd_send_signal', create=True), \
                        mock.patch.object(os, 'close'), \
                        mock.patch.object(run_cases, '_new_local_scope', return_value=self.root), \
                        mock.patch.object(module, 'RELEASE_SCOPE') as release, \
                        mock.patch.object(subprocess, 'run') as execute:
                    if isinstance(result, Exception):
                        execute.side_effect = result
                    else:
                        execute.return_value = result
                    if required and failure:
                        with self.assertRaisesRegex((OSError, subprocess.TimeoutExpired), failure):
                            Probe.setUpClass()
                    else:
                        Probe.setUpClass()
                    self.assertEqual(Probe.real_scope, failure is None)
                    release.assert_called_once_with(self.root)
                    self.assertEqual(execute.call_args.args[0][-1], str(self.root))

    def test_cancellation_during_publication_consistent_with_summary_and_exit(self):
        write = run_cases._write_json
        for target in ('result.json', 'summary.json'):
            delivered = False
            def cancel_during_write(path, data):
                nonlocal delivered
                if path.name == target and not delivered:
                    delivered = True
                    signal.raise_signal(signal.SIGTERM)
                write(path, data)
            with self.subTest(file=target), mock.patch.object(run_cases, '_write_json', side_effect=cancel_during_write):
                rows = self.execute(self.inputs([{'cmd': 'true'}]))
                root = self.root / f'output-{self.output_number}'
                self.assertEqual(rows[0]['status'], 'CANCELLED')
                self.assertEqual(rows[0]['return_code'], 0)
                self.assertEqual(json.loads((root / 'plan/suite/case_0/result.json').read_text()), rows[0])
                self.assertEqual(json.loads((root / 'summary.json').read_text())['counts'], {'CANCELLED': 1})
                with (root / 'results.csv').open() as f:
                    self.assertEqual(next(csv.DictReader(f))['status'], 'CANCELLED')

    def test_cancellation_during_wait_preserves_cleanup_error(self):
        wait = subprocess.Popen.wait
        def cancel_on_exit(proc, *args, **kwargs):
            rc = wait(proc, *args, **kwargs)
            signal.raise_signal(signal.SIGTERM)
            return rc
        with mock.patch.object(subprocess.Popen, 'wait', cancel_on_exit), \
                mock.patch.object(run_cases, '_new_local_scope', return_value=self.root), \
                mock.patch.object(run_cases, '_release_scope', side_effect=OSError('population unavailable')):
            rows = self.execute(self.inputs([{'cmd': 'true'}, {'cmd': 'true'}]))
        self.assertEqual([r['status'] for r in rows], ['CANCELLED', 'NOT_RUN'])
        self.assertIn('population unavailable', rows[0]['error'])
        self.assertIn('not confirmed', rows[1]['error'])

    def test_unexpected_error_before_launch_is_not_replaced_by_a_result(self):
        failure = KeyError('stage failed')
        with mock.patch.object(run_cases, '_stage_work', side_effect=failure), self.assertRaises(KeyError) as cm:
            self.execute(self.inputs([{'cmd': 'true'}]))
        self.assertIs(cm.exception, failure)
        self.assertFalse((self.root / 'output-1/plan/suite/case_0/result.json').exists())

    def test_unexpected_wait_error_is_preserved_after_cleanup(self):
        failure = KeyError('wait failed')
        for secondary in (None, OSError('reap failed')):
            with self.subTest(secondary=secondary), mock.patch.object(subprocess, 'Popen') as popen, \
                    mock.patch.object(run_cases, '_new_local_scope', return_value=self.root), \
                    mock.patch.object(run_cases, '_release_scope') as scope, \
                    mock.patch.object(sys, 'stderr', new_callable=io.StringIO) as diagnostics:
                child = popen.return_value
                child.pid, child.returncode = 40, None
                child.wait.side_effect = [failure, secondary]
                with self.assertRaises(KeyError) as cm:
                    self.execute(self.inputs([{'cmd': 'true'}]))
                self.assertIs(cm.exception, failure)
                scope.assert_called_once()
                self.assertEqual(child.wait.call_args_list[-1], mock.call(timeout=2))
                if secondary:
                    self.assertIn('reap failed', diagnostics.getvalue())
                directory = self.root / f'output-{self.output_number}/plan/suite/case_0'
                self.assertTrue((directory / 'raw.log').exists())
                self.assertFalse((directory / 'result.json').exists())

    def test_timed_out_zombie_leader_with_live_worker_releases_lock(self):
        self.require_scope()
        lock = self.root / 'worker.lock'
        (self.runner / 'run_test.py').write_text(
            'import ctypes, fcntl, os, signal, sys, threading, time\n'
            f'path = {str(lock)!r}\n'
            'if "--check" in sys.argv:\n'
            '    fcntl.flock(open(path, "a"), fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
            '    sys.exit(0)\n'
            'os.setpgrp()\n'
            'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
            'def worker():\n'
            '    with open(path, "a") as f:\n'
            '        fcntl.flock(f, fcntl.LOCK_EX)\n'
            '        for _ in range(200):\n'
            '            with open("/proc/self/stat") as stat:\n'
            '                if stat.read().rsplit(") ", 1)[1].startswith("Z "):\n'
            '                    print("zombie leader; worker holds lock", flush=True)\n'
            '                    break\n'
            '            time.sleep(0.01)\n'
            '        time.sleep(10)\n'
            '    os._exit(1)\n'
            'threading.Thread(target=worker).start()\n'
            'ctypes.CDLL(None).pthread_exit(None)\n')
        rows = self.execute(self.inputs([{'cmd': 'python3 run_test.py; :', 'timeout_cap_seconds': 3},
                                         {'cmd': 'python3 run_test.py --check'}]))
        self.assertIn('zombie leader; worker holds lock',
                      (self.root / 'output-1/plan/suite/case_0/raw.log').read_text())
        self.assertEqual([row['status'] for row in rows], ['TIMEOUT', 'PASSED'])
        self.assertEqual(rows[0]['error'], 'Case exceeded 3 seconds')

    def test_multinode_binds_real_hostfile_and_runs_on_controller(self):
        hostfile = self.root / 'allocated-hosts.cfg'
        hostfile.write_text('worker-a slots=8\nworker-b slots=8\n')
        command = "test -f {hostfile} && printf '%s\\n' '{path}' '{ld_library_path}' '{mpi_interface}'"
        rows = self.execute(self.inputs([{'cmd': command}], nodes=2), hostfile, mpi_interface='eth0')
        self.assertEqual(rows[0]['status'], 'PASSED')
        raw = (self.root / 'output-1/plan/suite/case_0/raw.log').read_text()
        self.assertIn('/sdk/bin:', raw)
        self.assertIn('eth0', raw)
        self.assertTrue((self.root / 'output-1/plan/suite/case_0/work/hosts.cfg').is_symlink())
        with mock.patch.dict(os.environ, {'NODE_RANK': '1'}):
            with self.assertRaisesRegex(ValueError, 'master/controller'):
                self.execute(self.inputs([{'cmd': 'true'}], nodes=2), hostfile)

    def test_multinode_failure_recovers_and_continues(self):
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        marker = self.root / 'must-not-exist'
        with mock.patch.object(run_cases, '_recover_multinode', return_value=True) as recovery:
            rows = self.execute(self.inputs([{'cmd': 'exit 1'}, {'cmd': f'touch {marker}'}], nodes=2), hostfile)
        self.assertEqual([row['status'] for row in rows], ['FAILED', 'PASSED'])
        self.assertTrue(marker.exists())
        self.assertEqual(recovery.call_count, 2)

    def test_invalid_multinode_hostfile_is_rejected_before_launch(self):
        hostfile = self.root / 'hosts.cfg'
        inputs = self.inputs([{'cmd': 'true'}], nodes=2)
        for contents in ('worker-a slots=2\nworker-a slots=2\n', '# no workers\n',
                         'worker-a\n', 'worker-a\nworker-b\nworker-c\n'):
            with self.subTest(contents=contents), mock.patch.object(run_cases, 'run_case') as launch:
                hostfile.write_text(contents)
                with self.assertRaisesRegex(ValueError, 'one distinct worker per requested node'):
                    self.execute(inputs, hostfile)
                launch.assert_not_called()
                self.assertFalse((self.root / f'output-{self.output_number}').exists())

    def test_multinode_launch_and_recovery_share_validated_hostfile_snapshot(self):
        hostfile = self.root / 'hosts.cfg'
        contents = '# allocated workers\nworker-a slots=4\nworker-b slots=4\n'
        hostfile.write_text(contents)
        original_run = run_cases.run_case

        def launch(case, runtime, interrupted):
            hostfile.write_text('wrong-worker\n')
            self.assertEqual(runtime['hostfile'].read_text(), contents)
            return original_run(case, runtime, interrupted)

        inputs = self.inputs([{'cmd': 'cmp {hostfile} hosts.cfg && grep -q "worker-b slots=4" hosts.cfg'}], nodes=2)
        with mock.patch.object(run_cases, 'run_case', side_effect=launch), \
                mock.patch.object(run_cases, '_remote_recovery', return_value={'safe': True}) as recover:
            rows = self.execute(inputs, hostfile)
        self.assertEqual(rows[0]['status'], 'PASSED')
        self.assertCountEqual([call.args[0] for call in recover.call_args_list], ['worker-a', 'worker-b'] * 2)

    def test_late_multinode_cancel_recovers_each_worker_exactly_once(self):
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        for command, safe in [('true', True), ('true', False), ('exit 1', True)]:
            delivered = False
            write = run_cases._write_json
            def cancel_during_summary(path, data):
                nonlocal delivered
                if path.name == 'summary.json' and not delivered:
                    delivered = True
                    signal.raise_signal(signal.SIGTERM)
                return write(path, data)
            def report(host, script, case_id, *, seal_only=False):
                first_result = self.root / f'output-{self.output_number}/plan/suite/case_0/result.json'
                return {'safe': seal_only or not first_result.exists() or safe or host == 'worker-a'}
            with self.subTest(cmd=command, safe=safe), \
                    mock.patch.object(run_cases, '_write_json', side_effect=cancel_during_summary), \
                    mock.patch.object(run_cases, '_remote_recovery', side_effect=report) as recover:
                rows = self.execute(self.inputs([{'cmd': 'true'}, {'name': 'final', 'cmd': command}], nodes=2), hostfile)
                root = self.root / f'output-{self.output_number}'
                last = root / 'plan/suite/final'
                self.assertEqual([r['status'] for r in rows], ['PASSED', 'CANCELLED'])
                drains = [call for call in recover.call_args_list if not call.kwargs.get('seal_only')]
                self.assertCountEqual([call.args[0] for call in drains], ['worker-a', 'worker-b'] * 2)
                self.assertEqual(len({call.args[2] for call in drains}), 2)
                self.capture_dmesg.assert_called_once()
                self.assertEqual(self.capture_dmesg.call_args.args[0]['name'], 'final')
                self.assertEqual(json.loads((last / 'recovery.json').read_text())['safe'], safe)
                self.assertEqual(json.loads((last / 'result.json').read_text()), rows[-1])
                self.assertEqual(json.loads((root / 'summary.json').read_text())['counts'], {'PASSED': 1, 'CANCELLED': 1})
                if not safe:
                    self.assertIn('Remote process cleanup not confirmed', rows[-1]['error'])

    def test_cancel_between_multinode_cases_recovers_last_executed_case(self):
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        run_case = run_cases.run_case

        def cancel_after_case(*args):
            row = run_case(*args)
            signal.raise_signal(signal.SIGTERM)
            return row

        inputs = self.inputs([{'cmd': 'true'}, {'cmd': 'true'}, {'cmd': 'true'}], nodes=2)
        with mock.patch.object(run_cases, 'run_case', side_effect=cancel_after_case) as execute, \
                mock.patch.object(run_cases, '_recover_multinode', return_value=True) as recover:
            rows = self.execute(inputs, hostfile)
        root = self.root / 'output-1'
        execute.assert_called_once()
        recover.assert_called_once()
        self.assertIs(recover.call_args.args[0], inputs['cases'][0])
        self.assertEqual([row['status'] for row in rows], ['CANCELLED', 'NOT_RUN', 'NOT_RUN'])
        self.assertEqual(json.loads((root / 'plan/suite/case_0/result.json').read_text()), rows[0])
        self.assertEqual(json.loads((root / 'summary.json').read_text())['counts'],
                         {'CANCELLED': 1, 'NOT_RUN': 2})
        with (root / 'results.csv').open() as stream:
            self.assertEqual([row['status'] for row in csv.DictReader(stream)],
                             ['CANCELLED', 'NOT_RUN', 'NOT_RUN'])

    def test_signal_handlers_stay_installed_during_late_multinode_recovery(self):
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        write_summary = run_cases._write_summary
        previous = mock.Mock()
        delivered = False

        def cancel_after_summary(*args):
            nonlocal delivered
            write_summary(*args)
            if not delivered:
                delivered = True
                signal.raise_signal(signal.SIGTERM)

        def recover_with_second_signal(*args):
            signal.raise_signal(signal.SIGINT)
            return True

        old_int = signal.signal(signal.SIGINT, previous)
        try:
            with mock.patch.object(run_cases, '_write_summary', side_effect=cancel_after_summary) as publish, \
                    mock.patch.object(run_cases, '_recover_multinode', side_effect=recover_with_second_signal) as recover:
                rows = self.execute(self.inputs([{'cmd': 'true'}], nodes=2), hostfile)
            self.assertIs(signal.getsignal(signal.SIGINT), previous)
        finally:
            signal.signal(signal.SIGINT, old_int)
        previous.assert_not_called()
        recover.assert_called_once()
        self.assertEqual(publish.call_count, 1)
        self.assertEqual(rows[0]['status'], 'CANCELLED')
        root = self.root / 'output-1'
        self.assertEqual(json.loads((root / 'plan/suite/case_0/result.json').read_text()), rows[0])
        self.assertEqual(json.loads((root / 'summary.json').read_text())['counts'], {'CANCELLED': 1})

    def test_signal_during_handler_handoff_reaches_previous_handler(self):
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        install_handler = signal.signal
        previous = mock.Mock()

        def signal_before_restore(signum, handler):
            if signum == signal.SIGTERM and handler is previous:
                signal.raise_signal(signal.SIGTERM)
                previous.assert_not_called()
            return install_handler(signum, handler)

        old_term = install_handler(signal.SIGTERM, previous)
        old_mask = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        try:
            expected_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT}) | {signal.SIGINT}
            with mock.patch.object(run_cases.signal, 'signal', side_effect=signal_before_restore), \
                    mock.patch.object(run_cases, '_recover_multinode') as recover:
                rows = self.execute(self.inputs([{'cmd': 'true'}], nodes=2), hostfile)
            self.assertIs(signal.getsignal(signal.SIGTERM), previous)
            self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, set()), expected_mask)
        finally:
            install_handler(signal.SIGTERM, old_term)
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        previous.assert_called_once()
        self.assertEqual(previous.call_args.args[0], signal.SIGTERM)
        recover.assert_called_once()
        self.assertEqual(rows[0]['status'], 'PASSED')

    def test_multinode_recovery_failure_stops_remaining_cases(self):
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        marker = self.root / 'must-not-exist'
        with mock.patch.object(run_cases, '_recover_multinode', return_value=False):
            rows = self.execute(self.inputs([{'cmd': 'true'}, {'cmd': f'touch {marker}'}], nodes=2), hostfile)
        self.assertEqual([row['status'] for row in rows], ['FAILED', 'NOT_RUN'])
        self.assertIn('Remote process cleanup not confirmed', rows[0]['error'])
        self.assertFalse(marker.exists())

    def test_multinode_cleanup_precedes_failed_cancellation_result_write(self):
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        marker = self.root / 'must-not-start'
        write = run_cases._write_json
        write_error = OSError('corrective result write failed')
        states = []

        def publish(path, row):
            if path.name != 'result.json':
                return write(path, row)
            self.assertEqual(cleanup.call_count, 1)
            states.append(row['status'])
            if row['status'] == 'CANCELLED':
                raise write_error
            write(path, row)
            signal.raise_signal(signal.SIGTERM)

        inputs = self.inputs([{'cmd': 'true'}, {'cmd': f'touch {marker}'}], nodes=2)
        with mock.patch.object(run_cases, '_recover_multinode', return_value=True) as cleanup, \
                mock.patch.object(run_cases, '_write_json', side_effect=publish), \
                self.assertRaises(OSError) as raised:
            self.execute(inputs, hostfile)
        self.assertIs(raised.exception, write_error)
        self.assertEqual(states, ['PASSED', 'CANCELLED'])
        cleanup.assert_called_once()
        self.assertFalse(marker.exists())
        self.assertFalse((self.root / 'output-1/summary.json').exists())

    def test_multinode_launcher_reap_failure_stops_even_after_remote_recovery(self):
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        marker = self.root / 'must-not-exist'
        stop_group = run_cases._stop_group

        def stop_then_fail(process):
            # Reap the real fixture process before simulating a failed reap.
            stop_group(process)
            raise subprocess.TimeoutExpired('launcher wait', 2)

        inputs = self.inputs([{'cmd': 'exec sleep 4'}, {'cmd': f'touch {marker}'}], nodes=2, timeout=1)
        with mock.patch.object(run_cases, '_stop_group', side_effect=stop_then_fail), \
                mock.patch.object(run_cases, '_recover_multinode', return_value=True) as recover:
            rows = self.execute(inputs, hostfile)
        recover.assert_called_once()
        self.assertFalse(marker.exists())
        self.assertEqual([row['status'] for row in rows], ['TIMEOUT', 'NOT_RUN'])
        self.assertIn('Case exceeded 1 seconds', rows[0]['error'])
        self.assertIn('launcher wait', rows[0]['error'])
        self.assertIn('Multi-node local process cleanup not confirmed', rows[1]['error'])
        result = self.root / 'output-1/plan/suite/case_0/result.json'
        self.assertEqual(json.loads(result.read_text()), rows[0])

    def test_remote_recovery_faults_are_unsafe_and_controller_forwards_seal_flag(self):
        script = self.root / 'remote_recovery.py'
        completed = mock.Mock(stdout='{"safe": true}\n', stderr='', returncode=0)
        with mock.patch.object(run_cases.subprocess, 'run', return_value=completed) as invoke:
            result = run_cases._remote_recovery('worker-a', script, 'a' * 32)
        self.assertTrue(result['safe'])
        command = invoke.call_args.args[0]
        self.assertEqual(command[-2:], ['--case-id', 'a' * 32])
        self.assertNotIn('--seal-only', command)
        with mock.patch.object(run_cases.subprocess, 'run', return_value=completed) as invoke:
            self.assertTrue(run_cases._remote_recovery('worker-a', script, 'a' * 32, seal_only=True)['safe'])
        self.assertEqual(invoke.call_args.args[0], [*command, '--seal-only'])
        for result_value in (
                mock.Mock(stdout='not-json\n', stderr='', returncode=0),
                mock.Mock(stdout='{"safe": false, "errors": ["worker failed"]}\n',
                          stderr='worker failed', returncode=1)):
            with self.subTest(result=result_value):
                with mock.patch.object(run_cases.subprocess, 'run', return_value=result_value):
                    self.assertFalse(run_cases._remote_recovery('worker-a', script, 5)['safe'])
        with mock.patch.object(run_cases.subprocess, 'run',
                               side_effect=subprocess.TimeoutExpired('cluster-exec', 15)):
            self.assertFalse(run_cases._remote_recovery('worker-a', script, 5)['safe'])

    def test_recover_multinode_uses_one_group_case_id(self):
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        script = self.test_root / 'pccl' / '.github' / 'xtest' / 'remote_recovery.py'
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text('# helper\n')
        case = self.inputs([{'cmd': 'exit 1'}], nodes=2)['cases'][0]
        output = self.root / 'recovery-output'
        directory = output / case['plan'] / case['suite'] / case['name']
        directory.mkdir(parents=True)
        runtime = {'hostfile': hostfile, 'workers': ('worker-a', 'worker-b'),
                   'test_root': self.test_root, 'output': output,
                   'recovery_id': 'a' * 32}
        with mock.patch.object(run_cases, '_remote_recovery', return_value={'safe': True}) as recover:
            safe = run_cases._recover_multinode(case, runtime)
        self.assertTrue(safe)
        seals, drains = recover.call_args_list[:2], recover.call_args_list[2:]
        for phase in (seals, drains):
            self.assertCountEqual([call.args[0] for call in phase], ['worker-a', 'worker-b'])
            self.assertTrue(all(call.args[-1] == 'a' * 32 for call in phase))
        self.assertTrue(all(call.kwargs.get('seal_only') for call in seals))
        self.assertTrue(all(not call.kwargs.get('seal_only') for call in drains))
        self.assertTrue((directory / 'recovery.json').is_file())
        with mock.patch.object(run_cases, '_remote_recovery', side_effect=[{'safe': True}, {'safe': False},
                                                                           {'safe': True}, {'safe': True}]) as remote:
            self.assertFalse(run_cases._recover_multinode(case, runtime))
            self.assertEqual(remote.call_count, 4)

    def test_seal_transport_errors_do_not_skip_worker_drains(self):
        output = self.root / 'recovery-output'
        directory = output / 'plan/suite/case_0'
        directory.mkdir(parents=True)
        case = self.inputs([{'cmd': 'true'}], nodes=2)['cases'][0]
        runtime = {'workers': ('worker-a', 'worker-b'), 'test_root': self.test_root,
                   'output': output, 'recovery_id': 'a' * 32}
        calls = []

        def transport(command, **kwargs):
            host, sealing = command[5], '--seal-only' in command
            calls.append((host, sealing))
            if not sealing:
                return subprocess.CompletedProcess(command, 0, '{"safe": true}\n', '')
            if host == 'worker-a':
                raise UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid SSH diagnostic')
            raise OSError('SSH unavailable')

        with mock.patch.object(subprocess, 'run', side_effect=transport):
            self.assertFalse(run_cases._recover_multinode(case, runtime))
        self.assertCountEqual(calls[:2], [('worker-a', True), ('worker-b', True)])
        self.assertCountEqual(calls[2:], [('worker-a', False), ('worker-b', False)])
        report = json.loads((directory / 'recovery.json').read_text())
        self.assertFalse(report['safe'])
        self.assertIn('invalid SSH diagnostic', report['admission']['worker-a']['errors'][0])
        self.assertIn('SSH unavailable', report['admission']['worker-b']['errors'][0])
        self.assertTrue(all(worker['safe'] for worker in report['workers'].values()))

    def test_environment_is_data_not_a_shell_script(self):
        marker = self.root / 'env-was-executed'
        with self.assertRaisesRegex(ValueError, 'Shell evaluation'):
            run_cases._expand_environment([('BAD', f'$(touch {marker})')], {}, {})
        self.assertFalse(marker.exists())

    def test_standard_and_notsm_are_independent_profiles(self):
        standard = self.inputs([{'cmd': 'true'}])
        self.write_csv('notsm.csv', run_cases.CASE_FIELDS, [
            {'plan': 'plan', 'suite': 'suite', 'name': 'notsm_only', 'check': 'exit_code', 'cmd': 'true'},
            {'plan': 'plan', 'suite': 'suite', 'name': 'notsm_other', 'check': 'exit_code', 'cmd': 'true'}])
        notsm = run_cases.load_inputs(self.input, 'notsm')
        self.assertEqual(len(standard['cases']), 1)
        self.assertEqual([row['name'] for row in notsm['cases']], ['notsm_only', 'notsm_other'])

    def test_source_aligned_perf_cases_do_not_inject_ib_tuning(self):
        launcher = self.binary / 'mpirun'
        launcher.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n'
                            'printf "ROUTING=%s OOO=%s\\n" "$NCCL_IB_ADAPTIVE_ROUTING" "$NCCL_IB_OOO_RQ"\n')
        launcher.chmod(0o755)
        for suite, name, expect_tuning in (
            ('device_api_perf_810e_single_node_single_process_suite', 'alltoall_D3', False),
            ('device_api_perf_810e_multi_nodes2_suite', 'alltoall_D4', False),
            ('gin_p2p_func_810e_multi_nodes2_suite', 'gin_func_D3', False),
            ('gin_p2p_perf_810e_multi_nodes2_suite', 'gin_perf_D3', False),
            ('copyengine_perf_shm_single_node_suite', 'test_op_copyengine_broadcast_perf_ranks_2_nnodes1', False),
            ('copyengine_perf_shm_single_node_suite', 'test_op_copyengine_alltoall_perf_ranks_2_nnodes1', True),
        ):
            with self.subTest(suite=suite, name=name):
                inputs = self.inputs([{'name': name, 'cmd': 'mpirun --allow-run-as-root true'}])
                case = inputs['cases'][0]
                case['suite'] = suite
                self.assertEqual(self.execute(inputs)[0]['status'], 'PASSED')
                output = self.root / f'output-{self.output_number}' / 'plan' / suite / name
                raw = (output / 'raw.log').read_text()
                command = (output / 'command.txt').read_text()
                for flag in ('NCCL_IB_ADAPTIVE_ROUTING=1', 'NCCL_IB_OOO_RQ=1'):
                    self.assertEqual(flag in command, expect_tuning)
                self.assertIn('ROUTING=1 OOO=1' if expect_tuning else 'ROUTING= OOO=', raw)

    def test_node_filter_separates_mixed_profile_without_rewriting_csv(self):
        hostfile = self.root / 'hosts.cfg'
        hostfile.write_text('worker-a\nworker-b\n')
        self.inputs([{'cmd': 'true', 'name': 'single'}])
        self.write_csv('suites.csv', run_cases.SUITE_FIELDS, [
            {'plan': 'plan', 'suite': 'suite', 'nodes': '1', 'cards_per_node': '8',
             'timeout': '10', 'env': 'suite.env'},
            {'plan': 'plan', 'suite': 'cluster', 'nodes': '2', 'cards_per_node': '8',
             'timeout': '10', 'env': 'suite.env'}])
        self.write_csv('standard.csv', run_cases.CASE_FIELDS, [
            {'plan': 'plan', 'suite': 'suite', 'name': 'single', 'check': 'exit_code', 'cmd': 'true'},
            {'plan': 'plan', 'suite': 'cluster', 'name': 'cluster', 'check': 'exit_code', 'cmd': 'true'}])
        single = run_cases.load_inputs(self.input, 'standard', nodes=1)
        cluster = run_cases.load_inputs(self.input, 'standard', nodes=2)
        self.assertEqual([case['name'] for case in single['cases']], ['single'])
        self.assertEqual([case['name'] for case in cluster['cases']], ['cluster'])
        selected = run_cases.load_inputs(self.input, 'standard', nodes=1, suite='suite')
        self.assertEqual([case['name'] for case in selected['cases']], ['single'])
        both = run_cases.load_inputs(self.input, 'standard', suite='suite, cluster')
        self.assertEqual([case['name'] for case in both['cases']], ['single', 'cluster'])
        with self.assertRaisesRegex(ValueError, 'portable'):
            run_cases.load_inputs(self.input, 'standard', suite='suite,')
        with self.assertRaisesRegex(ValueError, 'no Cases'):
            run_cases.load_inputs(self.input, 'standard', nodes=1, suite='missing')
        with self.assertRaisesRegex(ValueError, 'portable'):
            run_cases.load_inputs(self.input, 'standard', suite='bad suite')
        self.assertEqual(self.execute(single)[0]['status'], 'PASSED')
        self.assertEqual(self.execute(cluster, hostfile)[0]['status'], 'PASSED')
        missing = self.inputs([{'cmd': 'printf {mpi_interface}', 'name': 'missing_interface'}], nodes=2)
        self.assertEqual(self.execute(missing, hostfile)[0]['status'], 'FAILED')

    def test_daily_python_launcher_and_unit_test_staging(self):
        (self.runner / 'unit_test.py').write_text('# compatibility fixture\n')
        command = "{python_env}/bin/python3.11 -c 'import sys; print(sys.version_info[:2])'"
        rows = self.execute(self.inputs([{'cmd': command}]))
        self.assertEqual(rows[0]['status'], 'PASSED')
        raw = self.root / 'output-1/plan/suite/case_0/raw.log'
        self.assertIn(str(sys.version_info[:2]), raw.read_text())
        work = self.root / 'output-1/plan/suite/case_0/work'
        self.assertEqual((work / 'unit_test.py').resolve(), (self.runner / 'unit_test.py').resolve())

    def test_structural_validation_fails_closed(self):
        scenarios = {
            'missing_suite': {'plan': 'other', 'suite': 'suite', 'name': 'case', 'check': 'exit_code', 'cmd': 'true'},
            'unknown_check': {'plan': 'plan', 'suite': 'suite', 'name': 'case', 'check': 'guess', 'cmd': 'true'},
            'empty_command': {'plan': 'plan', 'suite': 'suite', 'name': 'case', 'check': 'exit_code', 'cmd': ' '},
            'newline': {'plan': 'plan', 'suite': 'suite', 'name': 'case', 'check': 'exit_code', 'cmd': 'true\nfalse'},
        }
        for name, row in scenarios.items():
            with self.subTest(name=name):
                self.write_csv('suites.csv', run_cases.SUITE_FIELDS, [
                    {'plan': 'plan', 'suite': 'suite', 'nodes': '1', 'cards_per_node': '8',
                     'timeout': '10', 'env': 'suite.env'}])
                self.write_csv('standard.csv', run_cases.CASE_FIELDS, [row])
                with self.assertRaises(ValueError):
                    run_cases.load_inputs(self.input, 'standard')
        self.write_csv('standard.csv', run_cases.CASE_FIELDS, [
            {'plan': 'plan', 'suite': 'suite', 'name': 'duplicate', 'check': 'exit_code', 'cmd': 'true'},
            {'plan': 'plan', 'suite': 'suite', 'name': 'duplicate', 'check': 'exit_code', 'cmd': 'true'}])
        with self.assertRaisesRegex(ValueError, 'Duplicate Case'):
            run_cases.load_inputs(self.input, 'standard')

    def test_unknown_placeholder_and_unsafe_binding_are_rejected(self):
        rows = self.execute(self.inputs([{'cmd': 'printf {unknown_placeholder}'}]))
        self.assertEqual(rows[0]['status'], 'FAILED')
        self.assertIn('Unsupported placeholder', rows[0]['error'])
        with self.assertRaisesRegex(ValueError, 'shell-unsafe'):
            run_cases._command_binding('/tmp/path with spaces')


if __name__ == '__main__':
    unittest.main()
