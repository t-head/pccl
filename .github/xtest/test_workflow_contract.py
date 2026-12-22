# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import sys
import textwrap
import unittest

import artifact_cache
import reconcile_results
import run_cases


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / '.github/workflows/source-sanity.yml'
PR_JOBS = ('precheck', 'commit-checks', 'ai-code-review', 'human-review')
REQUIRED_JOBS = ('prepare', 'build-standard', 'build-notsm', 'stage-cache',
                 'single-node', 'two-node', 'results')


class WorkflowContractTests(unittest.TestCase):
    def test_all_artifact_downloads_use_bounded_retries(self):
        action = (ROOT / '.github/actions/download-artifact-retry/action.yml').read_text()
        self.assertEqual(action.count('uses: actions/download-artifact@v4'), 3)
        self.assertEqual(action.count('continue-on-error: true'), 4)
        self.assertIn('PREFLIGHT_ONLY', action)
        self.assertIn('VALIDATOR_PATH', action)
        self.assertNotIn('github.action_path', action)
        self.assertEqual(action.count('validation.outcome'), 4)
        self.assertIn('sleep 15', action)
        self.assertIn('sleep 30', action)
        self.assertIn('shutil.rmtree(target)', action)
        self.assertIn("parent.relative_to(workspace)", action)
        self.assertIn("target = parent / relative.name", action)
        workflow = (ROOT / '.github/workflows/source-sanity.yml').read_text()
        self.assertNotIn('uses: actions/download-artifact@v4', workflow)
        self.assertEqual(workflow.count('uses: t-head/pccl/.github/actions/download-artifact-retry@'
                                        '42c06876282e700ae0434b4577fedd757b6f2db1'), 5)
        self.assertEqual(workflow.count('expected-sha256: ${{ env.EXPECTED_SHA }}'), 3)
        self.assertEqual(workflow.count('sha256-file: output_'), 3)

    @classmethod
    def setUpClass(cls):
        cls.text = WORKFLOW.read_text(encoding='utf-8')

    def job(self, name):
        return re.search(rf'^  {re.escape(name)}:\n.*?(?=^  [\w-]+:|\Z)',
                         self.text, re.M | re.S).group()

    def needs(self, event='pull_request'):
        values = {name: {'result': 'success'} for name in PR_JOBS + REQUIRED_JOBS}
        if event != 'pull_request':
            for name in PR_JOBS:
                values[name]['result'] = 'skipped'
        return values

    def test_810e_pr_allocation_splits_two_and_four_card_suites(self):
        self.assertIn("Path('.github/xtest/minimal-csv-oam810e-eic'), 4)", self.text)
        self.assertEqual(self.text.count('platform: oam810e_eic, cards_per_node: 2'), 2)
        self.assertEqual(self.text.count('platform: oam810e_eic, cards_per_node: 4'), 1)
        self.assertNotIn('platform: oam810e_eic, cards_per_node: 16', self.text)
        self.assertIn("--cards-per-node '4'", self.text)

    def test_all_platforms_map_allocated_devices_in_daily_and_sanity(self):
        daily = (ROOT / '.github/workflows/pccl-daily-full.yml').read_text(encoding='utf-8')
        self.assertEqual(self.text.count('--map-nvidia-devices'), 2)
        self.assertEqual(daily.count('--map-nvidia-devices'), 3)
        for workflow in (self.text, daily):
            self.assertNotIn("matrix.platform == 'oam810e_eic' && '--map-nvidia-devices'", workflow)

    def results_eligible(self, needs, event='pull_request', repository='t-head/pccl',
                         head_repository='t-head/pccl', job='results'):
        condition = re.search(r'^    if: >-\n((?:      .+\n)+)', self.job(job), re.M).group(1)
        expression = ' '.join(line.strip() for line in condition.splitlines())
        for key, value in (('github.event.pull_request.head.repo.full_name', head_repository),
                           ('github.event_name', event), ('github.repository', repository)):
            expression = expression.replace(key, repr(value))
        expression = re.sub(r'needs\.([\w-]+)\.result',
                            lambda match: repr(needs[match.group(1)]['result']), expression)
        expression = (expression.replace('always()', 'True').replace('!cancelled()', 'True')
                      .replace('&&', ' and ').replace('||', ' or '))

        def evaluate(node):
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.BoolOp):
                operation = all if isinstance(node.op, ast.And) else any
                return operation(evaluate(value) for value in node.values)
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                left, right = evaluate(node.left), evaluate(node.comparators[0])
                if isinstance(node.ops[0], ast.Eq):
                    return left == right
                if isinstance(node.ops[0], ast.NotEq):
                    return left != right
            self.fail(f'Unexpected workflow condition syntax: {ast.dump(node)}')

        return evaluate(ast.parse(expression, mode='eval').body)

    def run_gate(self, needs, event='pull_request'):
        section = self.job('summary')
        script = textwrap.dedent(section.split("python3 - <<'PY'\n", 1)[1].rsplit('          PY', 1)[0])
        return subprocess.run([sys.executable, '-S', '-B', '-c', script],
                              env={**os.environ, 'NEEDS': json.dumps(needs), 'EVENT_NAME': event},
                              capture_output=True, text=True)

    def test_supported_events_and_review_gates_are_preserved(self):
        for expected in ('pull_request:', "branches: [main, 'release/**']", 'branches: [main]',
                         'pull-requests: write', 'statuses: read',
                         'workflow_dispatch:', 'cancel-in-progress: true',
                         't-head/.github/.github/workflows/user-precheck.yml@main',
                         't-head/.github/.github/workflows/ai-code-review.yml@main',
                         't-head/.github/.github/workflows/human-review.yml@main',
                         'Reject unsupported repository or event',
                         'Require successful results, cleanup and all prerequisite jobs'):
            self.assertIn(expected, self.text)
        self.assertNotIn('github.event.pull_request.head.repo.full_name', self.text)

    def test_artifact_upload_download_retention_and_cleanup_are_connected(self):
        for expected in ('name: pccl-build-standard', 'name: pccl-build-notsm',
                         'name: Stage ${{ matrix.profile }} from artifact or valid NAS cache',
                         't-head/pccl/.github/actions/download-artifact-retry@', 'retention-days: 90',
                         'artifact_cache.py publish', 'artifact_cache.py validate',
                         'artifact_cache.py cleanup', 'trap cleanup_shared_build EXIT'):
            self.assertIn(expected, self.text)
        self.assertLess(self.text.index('name: Stage ${{ matrix.profile }} from artifact or valid NAS cache'),
                        self.text.index('name: Single-node CSV'))
        self.assertLess(self.text.index('name: Reconcile all selected hardware results'),
                        self.text.index('name: Remove run-owned NAS build artifacts'))
        self.assertIn("needs: [precheck, commit-checks, prepare, ai-code-review, human-review", self.text)

    def test_build_publishes_nas_before_backup_and_consumers_probe_without_chmod(self):
        for profile in ('standard', 'notsm'):
            publish = self.text.index(f'name: Publish the {profile} NAS cache')
            upload = self.text.index(f'name: pccl-build-{profile}', publish)
            self.assertLess(publish, upload)
            self.assertIn(f'cache/{profile}/${{{{ steps.identity.outputs.artifact_sha256 }}}}', self.text[publish:upload])
        self.assertEqual(self.text.count('artifact_cache.py probe'), 4)
        self.assertNotIn('chmod -R a+rwX "$CACHE_DIR"', self.text)
        self.assertIn('--preserve-cache', self.text)
        self.assertIn('id: results-upload', self.text)
        upload = self.text[self.text.index('id: results-upload'):]
        upload = upload[:upload.index('- id: cleanup')]
        self.assertIn('if: always()', upload)
        self.assertIn('/results/**/raw.log', upload)
        self.assertIn('/results/**/dmesg*.log', upload)
        self.assertIn('if-no-files-found: warn', upload)
        self.assertIn('RESULTS_UPLOAD_OUTCOME', self.text)
        self.assertIn('[ "$PRESERVE" = 1 ]', self.text)
        self.assertNotIn('[[ "$PRESERVE" == 1 ]]', self.text)
        self.assertIn("names = ('prepare', 'build-standard', 'build-notsm', 'stage-cache',", self.text)

    def test_required_gate_is_preserved_and_support_check_always_runs(self):
        self.assertIn('  summary:\n    name: PCCL Tests Gate\n', self.text)
        summary = self.job('summary')
        support = summary[summary.index('      - id: support'):summary.index('      - name: Require successful')]
        self.assertNotIn('        if:', support)
        self.assertIn('shell: bash', support)
        self.assertIn('if [ "$SUPPORTED" != \'true\' ]', support)
        script = textwrap.dedent(support.split('        run: |\n', 1)[1])
        shells = ['/bin/sh', '/bin/bash']
        if Path('/bin/dash').is_file():
            shells.append('/bin/dash')
        for shell in shells:
            for value, status in (('true', 0), ('false', 1), ('', 1)):
                with self.subTest(shell=shell, supported=value):
                    result = subprocess.run([shell, '-e', '-c', script], env={'SUPPORTED': value},
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, status, result.stderr)
        self.assertNotIn('42478314103', self.text)
        self.assertNotIn('42480089838', self.text)

    def test_final_gate_is_hosted_and_never_executes_repository_code(self):
        summary = self.job('summary')
        self.assertIn('    if: always()', summary)
        self.assertIn('    runs-on: ubuntu-24.04', summary)
        self.assertIn('    permissions: {}', summary)
        for unsafe in ('actions/checkout', '.github/xtest/', '/wl_nas/', 'k8s-runner', 'container:'):
            self.assertNotIn(unsafe, summary)
        dependencies = re.search(r'    needs: \[(.+)\]', summary).group(1).split(', ')
        self.assertEqual(set(dependencies), set(PR_JOBS + REQUIRED_JOBS))

    def test_internal_results_require_pr_approval_and_supported_events(self):
        self.assertTrue(self.results_eligible(self.needs()))
        for name in PR_JOBS + ('prepare',):
            for status in ('failure', 'cancelled', 'skipped'):
                with self.subTest(job=name, result=status):
                    needs = self.needs()
                    needs[name]['result'] = status
                    self.assertFalse(self.results_eligible(needs))
        self.assertTrue(self.results_eligible(self.needs(), head_repository='someone/fork'))
        self.assertFalse(self.results_eligible(self.needs(), repository='someone/pccl'))
        self.assertFalse(self.results_eligible(self.needs(), event='pull_request_target'))
        for event in ('push', 'workflow_dispatch'):
            self.assertTrue(self.results_eligible(self.needs(event), event))
        for name in ('build-standard', 'single-node', 'two-node'):
            needs = self.needs()
            needs[name]['result'] = 'failure'
            self.assertTrue(self.results_eligible(needs), 'Approved failed runs still need cleanup')
        results = self.job('results')
        self.assertIn("if: always() && steps.checkout.outcome == 'success'", results)

    def test_fork_prs_run_hosted_prechecks_and_require_approval(self):
        for job in ('precheck', 'commit-checks'):
            self.assertTrue(self.results_eligible(self.needs(), job=job))
            self.assertTrue(self.results_eligible(self.needs(), head_repository='someone/fork', job=job))
            self.assertFalse(self.results_eligible(self.needs(), event='workflow_dispatch', job=job))
        for job in ('build-standard', 'build-notsm'):
            self.assertTrue(self.results_eligible(self.needs(), head_repository='someone/fork', job=job))
            needs = self.needs()
            needs['human-review']['result'] = 'failure'
            self.assertFalse(self.results_eligible(needs, head_repository='someone/fork', job=job))

    def test_final_gate_rejects_failed_cancelled_or_skipped_required_jobs(self):
        self.assertEqual(self.run_gate(self.needs()).returncode, 0)
        for name in PR_JOBS + REQUIRED_JOBS:
            for status in ('failure', 'cancelled', 'skipped'):
                with self.subTest(job=name, result=status):
                    needs = self.needs()
                    needs[name]['result'] = status
                    result = self.run_gate(needs)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f'{name}: {status}', result.stdout)

    def test_final_gate_allows_only_expected_non_pr_review_skips(self):
        for event in ('push', 'workflow_dispatch'):
            with self.subTest(event=event):
                self.assertEqual(self.run_gate(self.needs(event), event).returncode, 0)
                needs = self.needs(event)
                needs['results']['result'] = 'skipped'
                self.assertNotEqual(self.run_gate(needs, event).returncode, 0)

    def test_non_pr_review_skips_do_not_skip_hardware_jobs(self):
        expected = "(github.event_name != 'pull_request' && needs.human-review.result == 'skipped')"
        self.assertEqual(self.text.count(expected), 4)
        single = self.text[self.text.index('  single-node:'):self.text.index('  two-node:')]
        cluster = self.job('two-node')
        for section in (single, cluster):
            self.assertIn(expected, section)
            self.assertIn("needs.stage-cache.result == 'success'", section)

    def test_retried_consumers_restore_a_verified_cache_and_record_build_identity(self):
        single = self.text[self.text.index('  single-node:'):self.text.index('  two-node:')]
        cluster = self.job('two-node')
        for section in (single, cluster):
            self.assertIn('name: Check the NAS cache before hardware allocation', section)
            self.assertIn('name: Restore a cleaned NAS cache from the build artifact', section)
            self.assertIn('artifact_cache.py publish', section)
            self.assertIn('path: build-download', section)
            self.assertIn('--build-record "$CACHE_DIR/output_', section)
            self.assertIn("--pccl-revision '${{ github.sha }}'", section)
            self.assertIn("--pccl-tests-revision '${{ needs.prepare.outputs.pccl_tests_revision }}'",
                          section)
            self.assertIn("--expected-sha256 '${{ env.EXPECTED_SHA }}'", section)

    def test_final_reconciliation_uses_exact_case_and_build_identity_checks(self):
        results = self.job('results')
        for expected in ('.github/xtest/reconcile_results.py',
                         '--pccl-revision',
                         '--pccl-tests-revision',
                         '--standard-sha256',
                         '--notsm-sha256'):
            self.assertIn(expected, results)
        prepare = self.text[self.text.index('  prepare:'):self.text.index('  ai-code-review:')]
        for module in ('test_generate_cases.py', 'test_group_cases.py', 'test_daily_smoke.py'):
            self.assertIn(f"-p '{module}'", prepare)
        self.assertIn("test_reconcile_results.py", prepare)
        self.assertIn("test_workflow_contract.py", prepare)
        self.assertIn('reconcile_results.load_selections(', prepare)
        self.assertIn('--cards-per-node', results)

    def test_prepare_runs_eic_cpu_regression(self):
        prepare = self.text[self.text.index('  prepare:'):self.text.index('  ai-code-review:')]
        self.assertIn('python3 -S -B plugins/gin/eic/test_va_segments.py', prepare)
        sdk_build = (ROOT / '.github/workflows/scripts/pccl_build.sh').read_text()
        self.assertIn('make -C plugins/gin/eic check-headers check-host', sdk_build)

    def test_prepare_runs_every_xtest_regression_module(self):
        prepare = self.text[self.text.index('  prepare:'):self.text.index('  ai-code-review:')]
        modules = sorted(path.name for path in (ROOT / '.github/xtest').glob('test_*.py'))
        self.assertTrue(modules)
        for module in modules:
            with self.subTest(module=module):
                self.assertIn(f"-p '{module}'", prepare)

    def test_hpn_sdk_defaults_to_installation_and_reaches_every_hardware_step(self):
        daily = (ROOT / '.github/workflows/pccl-daily-full.yml').read_text(encoding='utf-8')
        url = ('https://zone-ci.oss-cn-hangzhou.aliyuncs.com/hpn-sdk/2.1.3/'
               'hpnsdk2.1.3-ubuntu2404-202611121836-x86_64.bin')
        for workflow, installs in ((self.text, 4), (daily, 3)):
            self.assertIn('hpn_sdk_url:', workflow)
            self.assertIn(f'default: {url}', workflow)
            self.assertIn('  HPN_SDK_URL: ' + url, workflow)
            self.assertNotIn('inputs.hpn_sdk_url', workflow)
            self.assertIn('context.payload.inputs?.hpn_sdk_url || process.env.HPN_SDK_URL', workflow)
            self.assertIn('hpn_sdk_url: ${{ steps.sdk-selection.outputs.hpn_sdk_url }}', workflow)
            self.assertEqual(workflow.count('scripts/install_hpn_sdk.sh'), installs)
            self.assertEqual(workflow.count('HPN_SDK_URL:?Selected HPN SDK URL'), installs)
            self.assertEqual(workflow.count('scripts/configure_worker_apt.sh'), installs)
            self.assertEqual(len(re.findall(
                r'(?m)^ +TMPDIR=\$\((bash \S*/scripts/)worker_apt_tmp\.sh\)\n'
                r' +export TMPDIR\n +\1configure_worker_apt\.sh$', workflow)), installs)
            self.assertEqual(len(re.findall(
                r'(?m)^ +(bash \S*/scripts/)configure_worker_apt\.sh\n +\1install_hpn_sdk\.sh$',
                workflow)), installs)
            self.assertNotIn('apt-get update', workflow)
        self.assertIn('--image "$VALIDATION_IMAGE"', daily)
        self.assertIn('--hpn-sdk-url "$HPN_SDK_URL"', daily)

    def test_only_validated_public_sdk_selection_reaches_consumer_jobs(self):
        workflows = ((self.text, ('build-standard', 'build-notsm', 'stage-cache',
                                 'single-node', 'two-node', 'results')),
                     ((ROOT / '.github/workflows/pccl-daily-full.yml').read_text(encoding='utf-8'),
                      ('execute', 'summary')))
        scripts = []
        for text, jobs in workflows:
            script = text.split('        name: Select the public HPN SDK URL\n', 1)[1]
            script = script.split('          script: |\n', 1)[1].split('      - ', 1)[0]
            scripts.append(textwrap.dedent(script).strip())
            self.assertIn('/[\\s?#@]/.test(selected)', script)
            self.assertIn("core.setOutput('hpn_sdk_url', selected)", script)
            self.assertIn("core.setFailed('HPN SDK URL must be a public", script)
            self.assertNotIn('GITHUB_EVENT_PATH', script)
            self.assertNotIn('secrets.', script)
            for job in jobs:
                block = text.split('  ' + job + ':\n', 1)[1]
                block = re.split(r'^  [a-zA-Z0-9_-]+:', block, maxsplit=1, flags=re.MULTILINE)[0]
                self.assertIn('      HPN_SDK_URL: ${{ needs.prepare.outputs.hpn_sdk_url }}', block)
        self.assertEqual(scripts[0], scripts[1])

    def test_shared_build_is_cleaned_only_by_master_and_results_are_separate(self):
        self.assertIn('SHARED_ROOT=/mnt/wl_nas/github/comm/${{ github.run_id }}-${{ github.run_attempt }}/shared-standard/', self.text)
        self.assertIn('RESULT_ROOT=/mnt/wl_nas/github/comm/${{ github.run_id }}-${{ github.run_attempt }}/results/', self.text)
        start = self.text.index('cleanup_shared_build()')
        end = self.text.index('trap cleanup_shared_build EXIT', start)
        cleanup = self.text[start:end]
        self.assertNotIn('rm -rf "$SHARED_ROOT"', cleanup)
        self.assertIn('rm -rf "$(dirname "$SHARED_ROOT")"', cleanup)
        self.assertNotIn('rm -rf "$RESULT_ROOT"', cleanup)

    def test_all_nas_paths_are_scoped_to_the_run_attempt(self):
        workflows = (self.text, (ROOT / '.github/workflows/pccl-daily-full.yml').read_text(encoding='utf-8'))
        for text in workflows:
            self.assertNotIn('pccl-artifact-cache-', text)
            for line in text.splitlines():
                if '/wl_nas/github/comm/' in line:
                    self.assertIn('${{ github.run_id }}-${{ github.run_attempt }}', line)
                if 'artifact_cache.py cleanup' in line:
                    cleanup = line + text.split(line, 1)[1].split('          fi', 1)[0]
                    self.assertIn("--run-attempt '${{ github.run_attempt }}'", cleanup)

    def test_nas_storage_uses_default_runner_mount_and_explicit_worker_mounts(self):
        run = '${{ github.run_id }}-${{ github.run_attempt }}'
        runner = '- /wl_nas/github/comm:/wl_nas/github/comm:rw'
        worker = f'/wl_nas/github/comm/{run}:/mnt/wl_nas/github/comm/{run}:rw'
        for name in ('source-sanity.yml', 'pccl-daily-full.yml'):
            text = (ROOT / '.github/workflows' / name).read_text(encoding='utf-8')
            self.assertEqual(text.count(worker), text.count('uses: t-head/ci-infra/cluster-run@main'))
            self.assertEqual(text.count('name: Initialize the run-owned NAS directory'), text.count('uses: t-head/ci-infra/cluster-run@main'))
            for job in re.split(r'(?m)^  [A-Za-z][A-Za-z0-9_-]*:\n', text):
                if ('/wl_nas/github/comm/' in job and '    container:\n' in job):
                    self.assertNotIn(runner, job)

    def test_eic_multi_node_uses_ipv6_bond0_for_pccl_bootstrap(self):
        cluster = self.job('two-node')
        condition = "if [[ '${{ matrix.platform }}' == 'oam810e_eic' ]]"
        self.assertIn(condition, cluster)
        self.assertIn('export NCCL_SOCKET_FAMILY=AF_INET6', cluster)
        self.assertIn('export NCCL_SOCKET_IFNAME=bond0', cluster)
        self.assertIn('export PCCL_SOCKET_FAMILY="$NCCL_SOCKET_FAMILY"', cluster)
        self.assertIn('export PCCL_SOCKET_IFNAME="$NCCL_SOCKET_IFNAME"', cluster)
        self.assertIn('configure_eic_ipv6.sh', cluster)
        self.assertIn('export OMPI_MCA_btl_tcp_if_include="$MPI_INTERFACE"', cluster)
        self.assertIn('export OMPI_MCA_oob_tcp_if_include="$MPI_INTERFACE"', cluster)
        single = self.text[self.text.index('  single-node:'):self.text.index('  two-node:')]
        self.assertNotIn('NCCL_SOCKET_FAMILY', single)

        daily = (ROOT / '.github/workflows/pccl-daily-full.yml').read_text(encoding='utf-8')
        condition = "if [[ '${{ matrix.platform }}' == 'oam810e_eic' && \"$NODES\" != 1 ]]"
        self.assertIn(condition, daily)
        self.assertIn('export NCCL_SOCKET_FAMILY=AF_INET6', daily)
        self.assertIn('export NCCL_SOCKET_IFNAME=bond0', daily)
        self.assertIn('export PCCL_SOCKET_FAMILY="$NCCL_SOCKET_FAMILY"', daily)
        self.assertIn('export PCCL_SOCKET_IFNAME="$NCCL_SOCKET_IFNAME"', daily)
        self.assertIn('configure_eic_ipv6.sh', daily)
        self.assertIn('export OMPI_MCA_btl_tcp_if_include="$MPI_INTERFACE"', daily)
        self.assertIn('export OMPI_MCA_oob_tcp_if_include="$MPI_INTERFACE"', daily)

    def test_eic_socket_default_patch_is_idempotent(self):
        script = ROOT / '.github/workflows/scripts/configure_eic_ipv6.sh'
        with tempfile.TemporaryDirectory() as temporary:
            wrapper = Path(temporary) / 'run_test.py'
            wrapper.write_text("os.environ['PCCL_SOCKET_IFNAME'] = '^flannel,docker,lo'\n", encoding='utf-8')
            for _ in range(2):
                subprocess.run(['bash', str(script), str(wrapper)], check=True, capture_output=True, text=True)
            text = wrapper.read_text(encoding='utf-8')
            self.assertEqual(text.count("os.environ.setdefault('PCCL_SOCKET_IFNAME', '^flannel,docker,lo')"), 1)
            self.assertNotIn("os.environ['PCCL_SOCKET_IFNAME'] = '^flannel,docker,lo'", text)

    def test_sanity_hardware_uses_the_validated_host_network_rdma_runtime(self):
        single = self.text[self.text.index('  single-node:'):self.text.index('  two-node:')]
        cluster = self.job('two-node')
        for section in (single, cluster):
            self.assertIn('scripts/configure_worker_apt.sh', section)
            self.assertIn('timeout -k 30s 600s apt-get install', section)
            self.assertIn('host_network: true', section)
            self.assertIn('dns_policy: ClusterFirstWithHostNet', section)
            self.assertIn('/dev/infiniband:/dev/infiniband,', section)
            self.assertIn('export NCCL_SOCKET_IFNAME="$MPI_INTERFACE"', section)
            self.assertIn('export OMPI_MCA_btl_tcp_if_include="$MPI_INTERFACE"', section)
            self.assertIn('export OMPI_MCA_oob_tcp_if_include="$MPI_INTERFACE"', section)
            self.assertIn('alixpu_peermem is loaded', section)
            self.assertIn('alixpu_peermem is not loaded; DMA-BUF support is still possible', section)
            self.assertIn('ibv_devinfo', section)
            self.assertIn('rdma link show', section)
            self.assertIn("raise SystemExit('No non-zero RoCE GID is visible inside the worker')", section)
            self.assertIn('--mpi-interface "$MPI_INTERFACE"', section)
        self.assertIn("timeout -k 5s 30s cluster-ssh", cluster)
        self.assertIn('timeout -k 10s 60s mpirun --allow-run-as-root', cluster)
        self.assertIn("rack_policy: ${{ matrix.platform == 'm890p' && 'same' || '' }}", cluster)
        self.assertNotIn('icn-rack=', self.text)

    def test_legacy_executor_and_experimental_triggers_are_absent(self):
        for removed in ('source-catalog.json', 'cluster-source-case.json', 'manifest.py',
                        'cluster_ci.py', 'single_node_ci.py', 'runner_capture.py',
                        'test_migration_contract.py', 'experiment/minimal-csv',
                        't-head/ppu-scheduler-action@'):
            self.assertNotIn(removed, self.text)
        for path in ('catalog.py', 'command.py', 'execute.py', 'manifest.py', 'metrics.py',
                     'runner_capture.py', 'single_node_ci.py', 'cluster_ci.py', 'build_evidence.py',
                     'source-catalog.json', 'cluster-source-case.json', 'sanity-coverage.json'):
            self.assertFalse((ROOT / '.github/xtest' / path).exists(), path)
        self.assertFalse((ROOT / '.github/workflows/source-cluster-debug.yml').exists())

    def test_real_csv_selection_and_source_revision(self):
        directory = ROOT / '.github/xtest/minimal-csv'
        metadata = json.loads((directory / 'export.json').read_text())
        self.assertEqual(metadata['format_version'], 1)
        self.assertEqual(metadata['xtest_version'], '0.12.0')
        self.assertEqual(metadata['runner_revision'], artifact_cache.FIXTURE_RUNNER_REVISION)
        self.assertTrue(re.fullmatch(r'[0-9a-f]{40}', metadata['source_revision']))
        expected = {('standard', 1): 116, ('standard', 2): 1, ('notsm', 1): 37}
        for (profile, nodes), count in expected.items():
            selected = run_cases.load_inputs(directory, profile, nodes)
            self.assertEqual(len(selected['cases']), count)
        selections = reconcile_results.load_selections(directory)
        self.assertEqual({name: len(inputs['cases']) for name, inputs in selections.items()},
                         {'standard': 116, 'notsm': 37, 'cluster': 1})

    def test_public_runtime_dependencies_remain_minimal(self):
        requirements = (ROOT / '.github/xtest/requirements.txt').read_text().splitlines()
        dependencies = [line.strip() for line in requirements if line.strip() and not line.lstrip().startswith('#')]
        self.assertEqual(len(dependencies), 1)
        self.assertRegex(dependencies[0], r'^filelock==[0-9]+(?:\.[0-9]+)+$')
        setup = (ROOT / '.github/workflows/scripts/setup_test_env.sh').read_text()
        self.assertIn(f'pip install {dependencies[0]} || true', setup)

    def test_offline_wheels_cover_current_and_retained_builds(self):
        requirements = (ROOT / '.github/xtest/requirements.txt').read_text()
        version = re.search(r'^filelock==([^\s]+)$', requirements, re.M).group(1)
        daily = (ROOT / '.github/workflows/pccl-daily-full.yml').read_text()
        for workflow, versions in ((self.text, {version}), (daily, {version, '4.2.10'})):
            downloads = re.findall(r'^ +--dest deps filelock==([^\s]+)(?: .+)?$', workflow, re.M)
            self.assertCountEqual(downloads, versions)
            for pin in versions:
                wheel = f'deps/filelock-{pin}-py3-none-any.whl'
                self.assertRegex(workflow, rf"'[0-9a-f]{{64}}' \\\s*'{re.escape(wheel)}' \| sha256sum --check -")

    def test_sanity_uses_the_supported_cluster_action(self):
        action = 'uses: t-head/ci-infra/cluster-run@main'
        self.assertIn('VALIDATION_NODE_SELECTOR: board-type=ZW-M890P,nic-type=cx8', self.text)
        for name in ('build-standard', 'build-notsm', 'single-node', 'two-node'):
            self.assertIn(action, self.job(name))
        self.assertEqual(self.text.count(action), 4)
        self.assertNotIn('t-head/ci-infra/cluster-run@feat/rack-node-allocation', self.text)



if __name__ == '__main__':
    unittest.main()
