# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import csv
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import unittest

import artifact_cache
import for_test_bundle
import generate_cases
import group_cases
import run_cases


ROOT = Path(__file__).resolve().parents[2]
DEFINITIONS = ROOT / '.github/xtest/test_lists'
ALL_FAMILIES = (
    "op_perf_shm", "postsil_daily_shm", "pccl_fun_rdma_shm", "register_test_shm",
    "sanity_m890p_register", "sym_test_shm", "f8_test_shm", "device_api_shm",
    "local_register_perf_shm", "symetric_perf_shm", "copyengine_perf_shm",
    "op_perf_shm_2_rack", "op_perf_rdma_shm", "commabort_test_shm", "postsil_unit_test_shm",
    "rma_perf_shm", "gin_p2p_func_890p", "gin_p2p_perf_890p",
)
FULL_INPUT = None
SMOKE_INPUT = None
SOURCE_COVERAGE = DEFINITIONS / 'source-coverage.json'
FULL_WORKFLOW = ROOT / '.github/workflows/pccl-daily-full.yml'
ARTIFACT_WORKFLOW = ROOT / '.github/workflows/build-artifactory-ppu.yml'
BUILD_SCRIPT = ROOT / '.github/workflows/scripts/build.sh'


def generate_input(output, profile, families):
    bundles = [generate_cases.generate_bundle(
        DEFINITIONS / f'{family}.json', DEFINITIONS / 'suites.json',
        '1' * 40, '2' * 40, profile) for family in families]
    bundle = generate_cases.combine_bundles(bundles) if len(bundles) > 1 else bundles[0]
    generate_cases.write_bundle(bundle, output, DEFINITIONS / 'envs')


def manual_execution_timeout_default(text):
    # Limit the search to this input's indented body. Sibling inputs must not
    # supply a default when the requested timeout input is missing or invalid.
    block = re.search(
        r"^      execution_timeout_minutes:[ \t]*\n"
        r"(?P<body>(?:^ {8}[^\n]*(?:\n|$)|^[ \t]*\n)*)", text, re.M)
    if block is None:
        raise ValueError("Missing execution_timeout_minutes workflow input")
    default = re.search(r"^        default:[ \t]*(\d+)[ \t]*$", block['body'], re.M)
    if default is None:
        raise ValueError("Missing numeric default under execution_timeout_minutes")
    return int(default[1])


class WorkflowTimeoutInputTests(unittest.TestCase):
    TIMEOUT = "      execution_timeout_minutes:\n        type: number\n        default: 1440\n"
    PLATFORM = "      platform:\n        default: all\n"
    SUITE = "      suite:\n        default: 1440\n"

    def test_input_order_and_unrelated_insertions_do_not_matter(self):
        for inputs in ((self.TIMEOUT, self.PLATFORM, self.SUITE),
                       (self.PLATFORM, self.SUITE, self.TIMEOUT),
                       (self.TIMEOUT, self.SUITE, self.PLATFORM)):
            with self.subTest(inputs=inputs):
                self.assertEqual(manual_execution_timeout_default(''.join(inputs)), 1440)

    def test_wrong_timeout_default_is_not_masked_by_another_input(self):
        text = self.TIMEOUT.replace('default: 1440', 'default: 720') + self.SUITE
        self.assertEqual(manual_execution_timeout_default(text), 720)

    def test_missing_default_cannot_be_taken_from_a_sibling(self):
        text = self.TIMEOUT.replace('        default: 1440\n', '') + self.SUITE
        with self.assertRaisesRegex(ValueError, 'Missing numeric default under execution_timeout_minutes'):
            manual_execution_timeout_default(text)

    def test_missing_timeout_input_has_a_clear_failure(self):
        with self.assertRaisesRegex(ValueError, 'Missing execution_timeout_minutes workflow input'):
            manual_execution_timeout_default(self.SUITE + self.PLATFORM)


class DailySmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        global FULL_INPUT, SMOKE_INPUT
        FULL_INPUT = root / 'full'
        SMOKE_INPUT = root / 'smoke'
        generate_input(FULL_INPUT, 'full', ALL_FAMILIES)
        generate_input(SMOKE_INPUT, 'smoke', ('op_perf_shm', 'postsil_daily_shm', 'postsil_unit_test_shm'))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_full_daily_commands_cover_expected_suites_and_resources(self):
        selected = run_cases.load_inputs(FULL_INPUT, 'standard', nodes=1)
        self.assertEqual(len(selected['cases']), 5215)
        self.assertEqual(len({(row['plan'], row['suite']) for row in selected['cases']}), 13)
        cluster = run_cases.load_inputs(FULL_INPUT, 'standard', nodes=2)
        self.assertEqual(len(cluster['cases']), 1977)
        self.assertEqual(len({(row['plan'], row['suite']) for row in cluster['cases']}), 12)
        self.assertTrue(all(row['suite_spec']['nodes'] == 2 for row in cluster['cases']))
        register = next(row for row in cluster['cases']
                        if row['suite'] == 'register_test_shm_multi_nodes2_suite')
        self.assertIn('--ranks 16', register['cmd'])
        self.assertIn('--nprocs 8', register['cmd'])
        self.assertIn('--nnodes 2', register['cmd'])
        self.assertIn('--hostfile {hostfile}', register['cmd'])
        copyengine = next(row for row in cluster['cases']
                          if row['suite'] == 'copyengine_perf_shm_multi_nodes2_suite')
        self.assertIn('-np 16', copyengine['cmd'])
        self.assertIn('-npernode 8', copyengine['cmd'])
        self.assertIn('--hostfile {hostfile}', copyengine['cmd'])
        direct_multi = [row for row in cluster['cases'] if row['cmd'].startswith('mpirun ')]
        self.assertEqual(len(direct_multi), 145)
        for row in direct_multi:
            if row['suite'] == 'commabort_test_shm_multi_nodes2_suite':
                self.assertIn('-np 4', row['cmd'])
                self.assertIn('-npernode 2', row['cmd'])
            elif 'gin_p2p' in row['suite']:
                self.assertIn('-np 2', row['cmd'])
                self.assertIn('-npernode 1', row['cmd'])
                self.assertNotIn('{binary_dir}/', row['cmd'])
                self.assertRegex(row['cmd'], r'\bgin(?:Get|Put|Signal)\w+_perf\b')
            else:
                self.assertIn('-np 16', row['cmd'])
                self.assertIn('-npernode 8', row['cmd'])
            self.assertIn('--hostfile {hostfile}', row['cmd'])
        rdma = next(row for row in cluster['cases']
                    if row['suite'] == 'op_perf_rdma_shm_multi_nodes2_suite')
        self.assertIn('NCCL_MNNVL_ENABLE=0', rdma['cmd'])
        self.assertNotIn('orte_keep_fqdn_hostnames', rdma['cmd'])
        self.assertNotIn('NCCL_SOCKET_IFNAME', rdma['cmd'])
        for suite in ('device_api_perf_shm_single_node_single_process_suite',
                      'f8_test_shm_single_node_suite', 'sym_test_shm_single_node_suite'):
            self.assertIn(suite, {row['suite'] for row in selected['cases']})
        commabort = next(row for row in cluster['cases']
                         if row['suite'] == 'commabort_test_shm_multi_nodes2_suite')
        self.assertIn('-np 4 -npernode 2', commabort['cmd'])
        self.assertIn('pcclCommAbortTest -b 1g -a 0', commabort['cmd'])
        for suite in ('local_register_perf_shm_multi_nodes2_suite',
                      'symetric_perf_shm_multi_nodes2_suite'):
            case = next(row for row in cluster['cases'] if row['suite'] == suite)
            self.assertIn('NCCL_IB_DISABLE=1', case['cmd'])
            self.assertIn('NCCL_MNNVL_ENABLE=1', case['cmd'])
            self.assertIn('-mca btl ^openib', case['cmd'])
        sanity = next(row for row in selected['cases'] if row['suite'] == 'sanity_m890p_register_suite')
        self.assertIn('--register 1', sanity['cmd'])
        self.assertEqual(sum(row['check'] == 'performance' for row in selected['cases']), 102)
        self.assertEqual(sum(row['check'] == 'exit_code' for row in selected['cases']), 5113)
        self.assertTrue(all(row['suite_spec']['nodes'] == 1 for row in selected['cases']))
        self.assertEqual({row['suite_spec']['timeout'] for row in selected['cases']}, {300, 1200, 3600, 7200})

    def test_daily_commands_use_only_documented_runtime_bindings(self):
        with (FULL_INPUT / 'standard.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            self.assertNotIn('bond1', row['cmd'])
            self.assertNotIn('$PPU_HOME', row['cmd'])
            self.assertNotIn('/home/image', row['cmd'])
            self.assertNotIn('unit_test.py', row['cmd'])
        self.assertEqual(sum('{python_env}' in row['cmd'] for row in rows), 8028)
        self.assertEqual(sum(row['cmd'].startswith('python3 run_test.py') for row in rows), 510)
        single_node_rows = run_cases.load_inputs(FULL_INPUT, 'standard', nodes=1)['cases']
        self.assertEqual(sum(row['cmd'].startswith('mpirun ') for row in single_node_rows), 190)
        self.assertEqual(sum(row['cmd'].startswith('mpirun ') for row in rows), 446)

    def test_daily_metadata_and_empty_notsm_are_explicit(self):
        metadata = json.loads((SMOKE_INPUT / 'export.json').read_text())
        self.assertEqual(metadata['xtest_version'], 'not-used')
        self.assertTrue(re.fullmatch(r'[0-9a-f]{40}', metadata['source_revision']))
        with (SMOKE_INPUT / 'notsm.csv').open(newline='') as stream:
            self.assertEqual(list(csv.DictReader(stream)), [])
        with self.assertRaisesRegex(ValueError, 'no Cases'):
            run_cases.load_inputs(SMOKE_INPUT, 'notsm', nodes=1)

    def test_full_export_is_runner_scoped_and_available_as_an_explicit_dataset(self):
        coverage = json.loads(SOURCE_COVERAGE.read_text())
        self.assertEqual(coverage['selected_cases'], 9618)
        self.assertEqual(coverage['skipped_cases'], 1873)
        self.assertEqual(len(coverage['selected_suites']), 38)
        self.assertEqual(len(coverage['skipped_suites']), 10)
        skipped = {record['suite']: record['reasons'] for record in coverage['skipped_suites']}
        self.assertIn('outside PCCL scope', skipped['sailucx_test_shm_single_node_suite'][0])
        self.assertIn('outside PCCL scope', skipped['sailbandwidth_perf_shm_multi_nodes2_suite'][0])
        self.assertIn('PCCL composite_test binary', skipped['composite_test_shm_single_node_suite'][0])
        expected = {1: 5215, 2: 1977, 4: 1699, 8: 718, 16: 9}
        for nodes, count in expected.items():
            selected = run_cases.load_inputs(FULL_INPUT, 'standard', nodes=nodes)
            self.assertEqual(len(selected['cases']), count)
        with (FULL_INPUT / 'standard.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 9618)
        self.assertEqual(sum('pcclCommAbortTest' in row['cmd'] for row in rows), 16)
        self.assertFalse((ROOT / '.github/xtest/daily-full-csv').exists())
        self.assertFalse((ROOT / '.github/xtest/daily-minimal-csv').exists())
        for row in rows:
            self.assertNotIn('no_tsm', row['plan'])
            self.assertNotIn('no_tsm', row['suite'])
            for token in ('unit_test.py', 'composite_test', 'sailbandwidth',
                          'ucx_perftest', 'p2pBandwidthLatencyTest'):
                self.assertNotIn(token, row['cmd'])

    def test_manual_resource_policy_keeps_larger_nodes_available(self):
        plan = group_cases.build_plan(FULL_INPUT, 500, allowed_nodes=(1, 2, 4, 8))
        self.assertEqual(sum(len(group['cases']) for group in plan['groups']), 9609)
        self.assertEqual(len(plan['groups']), 27)
        self.assertEqual({nodes: sum(len(group['cases']) for group in plan['groups']
                                     if group['nodes'] == nodes)
                          for nodes in (1, 2, 4, 8)},
                         {1: 5215, 2: 1977, 4: 1699, 8: 718})
        self.assertEqual([(record['nodes'], record['case_count']) for record in plan['exclusions']],
                         [(16, 9)])
        manual = group_cases.build_plan(FULL_INPUT, 500, allowed_nodes=(1, 2, 4, 8, 16))
        self.assertEqual(sum(len(group['cases']) for group in manual['groups']), 9618)
        self.assertEqual(len(manual['groups']), 28)
        self.assertEqual(manual['exclusions'], [])
        self.assertEqual(next(group for group in manual['groups'] if group['nodes'] == 16)['rack_policy'],
                         'spread')
        cross_rack = {group['nodes']: (group['rack_policy'], group['rack_count'])
                      for group in plan['groups'] if group['cross_rack']}
        self.assertEqual(cross_rack, {2: ('spread', 2), 4: ('spread', 2), 8: ('spread', 2)})
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'groups'
            group_cases.write_plan(plan, output, FULL_INPUT)
            coverage = json.loads((output / 'execution-coverage.json').read_text())
        selected = {(case['plan'], case['suite'], case['name'])
                    for group in plan['groups'] for case in group['cases']}
        excluded = {tuple(key) for key in sum((record['case_keys'] for record in plan['exclusions']), [])}
        self.assertEqual(coverage['total_cases'], 9618)
        self.assertEqual(coverage['excluded_cases'], 9)
        self.assertEqual(len(selected | excluded), 9618)
        self.assertTrue(selected.isdisjoint(excluded))
        eight_nodes = group_cases.build_plan(FULL_INPUT, 500, nodes=8, allowed_nodes=(1, 2, 4, 8))
        self.assertEqual(sum(len(group['cases']) for group in eight_nodes['groups']), 718)
        self.assertEqual(len(eight_nodes['groups']), 3)
        with self.assertRaisesRegex(ValueError, 'disabled by daily resource policy'):
            group_cases.build_plan(FULL_INPUT, 500, nodes=16, allowed_nodes=(1, 2, 4, 8))
        with self.assertRaisesRegex(ValueError, r'allowed_nodes.*61'):
            group_cases.build_plan(FULL_INPUT, 500, allowed_nodes=(1, 2, 4, 8, 61))
        oversized = group_cases.build_plan(FULL_INPUT, 25, allowed_nodes=(1, 2, 4, 8))
        self.assertGreater(len(oversized['groups']), 256)

    def test_scheduled_daily_resource_policy_includes_eight_nodes_and_excludes_sixteen(self):
        plan = group_cases.build_plan(FULL_INPUT, 500, allowed_nodes=(1, 2, 4, 8))
        self.assertEqual({group['nodes'] for group in plan['groups']}, {1, 2, 4, 8})
        self.assertEqual(len(plan['groups']), 27)
        self.assertEqual(sum(len(group['cases']) for group in plan['groups']), 9609)
        eight_node_groups = [group for group in plan['groups'] if group['nodes'] == 8]
        self.assertEqual(len(eight_node_groups), 3)
        self.assertEqual(sum(len(group['cases']) for group in eight_node_groups), 718)
        self.assertEqual({(group['rack_policy'], group['rack_count']) for group in eight_node_groups},
                         {('same', 1), ('spread', 2)})
        self.assertEqual([(record['nodes'], record['case_count']) for record in plan['exclusions']], [(16, 9)])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'groups'
            group_cases.write_plan(plan, output, FULL_INPUT)
            coverage = json.loads((output / 'execution-coverage.json').read_text())
        self.assertEqual(coverage['allowed_nodes'], [1, 2, 4, 8])
        self.assertEqual(coverage['total_cases'], coverage['selected_cases'] + coverage['excluded_cases'])
        self.assertEqual(coverage['excluded_cases'], 9)
        with self.assertRaisesRegex(ValueError, 'disabled by daily resource policy'):
            group_cases.build_plan(FULL_INPUT, 500, nodes=16, allowed_nodes=(1, 2, 4, 8))

    def test_friday_weekly_schedule_includes_every_daily_case(self):
        plan = group_cases.build_plan(FULL_INPUT, 500, allowed_nodes=(1, 2, 4, 8, 16))
        self.assertEqual({group['nodes'] for group in plan['groups']}, {1, 2, 4, 8, 16})
        self.assertEqual(sum(len(group['cases']) for group in plan['groups']), 9618)
        self.assertEqual(plan['exclusions'], [])

    def test_native_unit_binaries_are_built_into_the_existing_artifact(self):
        text = BUILD_SCRIPT.read_text()
        make_command = text.split('make -C ${source_home}/pccl/tests/unit_test/src', 1)[1].split(
            'cp ${NATIVE_UNIT_BUILD}', 1)[0]
        copy_command = 'cp ${NATIVE_UNIT_BUILD}' + text.split(
            'cp ${NATIVE_UNIT_BUILD}', 1)[1].split('\n\necho', 1)[0]
        for binary in ('collPcclUnitTest', 'hggcGraphUnitTest', 'pcclCommAbortTest',
                       'pcclCommShrinkTest', 'pcclCommGrowTest', 'pcclCommRevokeTest', 'pcclSymkGroupTest'):
            with self.subTest(binary=binary):
                self.assertIn(f'${{NATIVE_UNIT_BUILD}}/{binary}', make_command)
                self.assertIn(f'${{NATIVE_UNIT_BUILD}}/{binary}', copy_command)
        self.assertIn('MPI=1', make_command)
        self.assertNotIn('PPU_ARCHS=', make_command)
        self.assertIn('${source_home}/pccl-tests/build/', copy_command)
        self.assertIn('${GRAPH_SEARCH_BUILD}/graphSearchTest', copy_command)
        self.assertGreater(text.index('Build PCCL native unit tests'), text.index('Build pccl-tests'))
        workflow = FULL_WORKFLOW.read_text()
        for family in ('postsil_unit_test_810e', 'all_gather_unit_test_810e',
                       'postsil_unit_test_810e_smoke', 'comm_lifecycle_shm'):
            self.assertIn(f'--definition .github/xtest/test_lists/{family}.json', workflow)

    def test_full_workflow_dispatch_inputs_are_nested(self):
        dispatch = FULL_WORKFLOW.read_text().split("  workflow_dispatch:\n", 1)[1]
        lines = dispatch.split("\npermissions:", 1)[0].splitlines()
        self.assertEqual(lines[0], "    inputs:")
        self.assertEqual([line.strip() for line in lines[1:]
                          if line.startswith("      ") and not line.startswith("        ")],
                         ["build_artifact_id:", "dataset:", "max_cases_per_group:", "nodes:", "allowed_nodes:",
                          "execution_timeout_minutes:", "platform:", "suite:",
                          "cards_per_node:", "hpn_sdk_url:"])
        self.assertTrue(all(not line.strip() or line.startswith("      ")
                            for line in lines[1:]))

    def test_full_workflow_is_grouped_daily_execution_not_a_pr_gate(self):
        text = FULL_WORKFLOW.read_text()
        self.assertIn('workflow_dispatch:', text)
        self.assertNotIn('  push:', text)
        self.assertNotIn('  schedule:', text)
        self.assertIn('options: [smoke, full]', text)
        self.assertIn('--definition .github/xtest/test_lists/op_perf_shm_2_rack.json', text)
        self.assertIn('description: Optional node-count debug filter', text)
        self.assertIn('options: [all, m890p, oam810e_eic]', text)
        self.assertIn("PLATFORM: ${{ inputs.platform || 'all' }}", text)
        self.assertIn("list(bundles.values()) if platform == 'all' else [bundles[platform]]", text)
        self.assertIn('description: Optional debug allocation override; Case rank/layout definitions are unchanged', text)
        self.assertNotIn('generated-smoke', text)
        self.assertNotIn('generated-full', text)
        self.assertNotIn('daily-full-csv', text)
        self.assertNotIn('daily-minimal-csv', text)
        self.assertIn('default: smoke', text)
        self.assertIn('default: 500', text)
        self.assertIn('execution-coverage.json', text)
        self.assertIn('Unexpected or out-of-policy result groups', text)
        self.assertIn('cancel-in-progress: false', text)
        self.assertIn('group_cases.py', text)
        self.assertIn('name: m890p-daily-case-groups', text)
        self.assertIn('groups_sha256: ${{ steps.selection.outputs.groups_sha256 }}', text)
        self.assertIn('test_case_group_cache.py', text)
        self.assertIn('matrix: ${{ fromJSON(needs.prepare.outputs.groups) }}', text)
        self.assertIn("'cross_rack', 'rack_policy', 'rack_count', 'case_count'", text)
        self.assertIn("assert {group_cases._rack_policy(case) for case in selected['cases']}", text)
        self.assertNotIn('max-parallel:', text)
        self.assertIn('fail-fast: false', text)
        self.assertIn('nnodes: ${{ matrix.nodes }}', text)
        self.assertEqual(text.count('nproc_per_node: ${{ matrix.effective_cards_per_node }}'), 3)
        self.assertNotIn('inputs.cards_per_node || matrix.cards_per_node', text)
        self.assertIn("CARDS_PER_NODE: ${{ format('{0}', inputs.cards_per_node) }}", text)
        self.assertIn('allowed_nodes=allowed_nodes, cards_per_node=cards_per_node', text)
        self.assertIn("'effective_cards_per_node': group['effective_cards_per_node']", text)
        self.assertIn("(output / 'groups.json').write_text", text)
        self.assertEqual(text.count('--input "$CASE_INPUT/$GROUP_ID"'), 3)
        self.assertEqual(text.count('case_group_cache.py stage'), 3)
        self.assertIn('case_group_cache.py publish', text)
        self.assertIn('cache/case-groups/${{ env.EXPECTED_GROUPS_SHA }}', text)
        self.assertIn('Restore the NAS build cache', text)
        self.assertEqual(text.count('--build-record "$CACHE_DIR/output_standard.build.json"'), 3)
        self.assertIn('--profile "$PROFILE"', text)
        self.assertIn('results/full/$GROUP_ID', text)
        self.assertIn('shared-standard/$GROUP_ID', text)
        self.assertNotIn('shared-standard/${{ env.EXPECTED_SHA }}/$GROUP_ID', text)
        self.assertIn('rm -rf "$SHARED_ROOT"', text)
        self.assertNotIn('SHARED_PARENT=', text)
        self.assertNotIn('SHARED_BASE=', text)
        self.assertNotIn('rmdir "$SHARED_PARENT"', text)
        self.assertIn('artifact_cache.py cleanup', text)
        self.assertIn('name: Publish the original for-test tarball to NAS', text)
        self.assertNotIn('  build-standard:', text)
        self.assertNotIn('m890p-daily-full-build-standard', text)
        self.assertEqual(text.count('artifact_cache.py probe'), 2)
        self.assertNotIn('chmod -R a+rwX "$CACHE_DIR"', text)
        self.assertNotIn('chmod -R a+rwX "$BUILD_CACHE"', text)
        self.assertIn('--preserve-cache', text)
        self.assertIn('id: results-upload', text)
        self.assertIn('/results/**/raw.log', text)
        self.assertIn('/results/**/dmesg*.log', text)
        self.assertIn('if-no-files-found: warn', text)
        self.assertIn('id: performance-upload', text)
        self.assertIn('steps.results-upload.outcome', text)
        self.assertIn('steps.performance-upload.outcome', text)
        self.assertIn('[ "$PRESERVE" = 1 ]', text)
        self.assertNotIn('[[ "$PRESERVE" == 1 ]]', text)
        self.assertIn("'groups.json').read_text())", text)
        self.assertIn('daily_reconcile.py', text)
        self.assertIn('Daily grouped result summary and NAS cleanup', text)
        self.assertLess(text.index('SHARED_ROOT=/mnt/wl_nas'),
                        text.index('CASE_INPUT="$SHARED_ROOT/case-input"'))
        self.assertIn('GitHub Actions matrix limit of 256', text)
        self.assertIn(
            'timeout-minutes: ${{ fromJSON(needs.prepare.outputs.execution_job_timeout_minutes) }}',
            text)
        self.assertIn(
            'execution_timeout_minutes: ${{ steps.selection.outputs.execution_timeout_minutes }}',
            text)
        self.assertIn(
            'execution_job_timeout_minutes: ${{ steps.selection.outputs.execution_job_timeout_minutes }}',
            text)
        self.assertIn('execution_timeout_minutes={execution_timeout_minutes}', text)
        self.assertIn('execution_job_timeout_minutes={execution_timeout_minutes + 30}', text)
        self.assertEqual(text.count('timeout_minutes: ${{ env.EXECUTION_TIMEOUT_MINUTES }}'), 3)
        self.assertNotIn('timeout_minutes: 720', text)
        self.assertIn('Execution timeout must be a positive integer', text)
        self.assertIn('retention-days: 90', text)
        self.assertIn('if results_root.is_dir() else set()', text)
        single = text.split('name: Run the automatic group on one node', 1)[1].split(
            'name: Run the automatic multi-node group on master', 1)[0]
        self.assertIn('host_network: true', single)
        self.assertNotIn('setup_command:', single)
        self.assertIn("raise SystemExit('No non-zero RoCE GID is visible inside the worker')", single)
        self.assertIn('alixpu_peermem is not loaded; DMA-BUF support is still possible', single)
        selected = run_cases.load_inputs(FULL_INPUT, 'standard', nodes=1,
                                        suite='device_api_perf_shm_single_node_single_process_suite')
        self.assertEqual(len(selected['cases']), 26)
        self.assertNotIn('pull_request:', text)
        self.assertNotIn('pull-requests: write', text)
        self.assertNotIn('statuses: write', text)
        self.assertNotIn('PCCL Tests Gate', text)
        self.assertNotIn('build-notsm', text)
        self.assertNotIn('default: device_api_perf_shm_single_node_single_process_suite', text)
        self.assertNotIn('--profile standard --nodes "$NODES" --suite "$SUITE"', text)

    def test_daily_single_node_uses_cluster_run_single_pod_mode(self):
        text = FULL_WORKFLOW.read_text()
        action = 'uses: t-head/ci-infra/cluster-run@main'
        self.assertNotIn('t-head/ppu-scheduler-action@', text)
        self.assertEqual(text.count(action), 3)
        step = text.split('      - name: Run the automatic group on one node\n', 1)[1]
        step = re.split(r'^      - ', step, maxsplit=1, flags=re.M)[0]
        self.assertEqual(step.count(action), 1)
        self.assertIn('          nnodes: 0\n', step)
        self.assertNotIn('segment_policy:', step)

    def test_cross_rack_groups_use_the_validation_action_without_duplicate_execution(self):
        text = FULL_WORKFLOW.read_text()
        ordinary = text.split('name: Run the automatic multi-node group on master', 1)[1].split(
            'name: Run the automatic cross-rack group on master', 1)[0]
        cross = text.split('name: Run the automatic cross-rack group on master', 1)[1].split(
            '\n  summary:', 1)[0]
        action = 'uses: t-head/ci-infra/cluster-run@main'
        self.assertEqual(ordinary.count(action), 1)
        self.assertEqual(cross.count(action), 1)
        self.assertIn("if: env.NODES != '1' && env.CROSS_RACK != 'true'", ordinary)
        self.assertIn("if: env.NODES != '1' && env.CROSS_RACK == 'true'", cross)
        self.assertIn('rack_policy: ${{ matrix.rack_policy }}', ordinary)
        self.assertIn("segment_policy: ${{ matrix.platform == 'oam810e_eic' && 'same' || '' }}", ordinary)
        self.assertIn('rack_policy: ${{ matrix.rack_policy }}', cross)
        self.assertIn('rack_count: ${{ matrix.rack_count }}', cross)
        self.assertNotIn('segment_policy:', cross)
        self.assertIn('node_selector: ${{ matrix.node_selector }}', cross)
        for section in (ordinary, cross):
            self.assertNotIn("cluster-ssh \"$host\" 'hostname'", section)
            self.assertNotIn('mpirun --allow-run-as-root', section)
            self.assertIn('test "$(wc -l < "$CLUSTER_HOSTS_FILE")" -eq "$NODES"', section)
        self.assertNotIn('icn-rack=', text)
        self.assertNotIn('t-head/ci-infra/cluster-run@feat/rack-node-allocation', text)

    def test_artifact_upload_dispatches_full_without_blocking_transfer(self):
        text = FULL_WORKFLOW.read_text()
        build = ARTIFACT_WORKFLOW.read_text()
        build_block = build.split('\n  build:\n', 1)[1].split('\n  upload:\n', 1)[0]
        dispatch = build_block.split('name: Start full test for this bundle', 1)[1]
        build_table = build.split('BUILD_TABLE = [', 1)[1].split('\n          ]', 1)[0]
        table_rows = [line.strip() for line in build_table.splitlines()
                      if line.strip() and not line.strip().startswith('#')]
        self.assertIn("- cron: '0 11 * * *'", build)
        self.assertTrue(table_rows[0].startswith('("ubuntu2404", "13"'))
        self.assertIn('"pccl_for_test_hggcrt13_ubuntu24"', table_rows[1])
        self.assertLess(build_block.index('id: for-test-artifact'),
                        build_block.index('name: Start full test for this bundle'))
        self.assertIn("github.event_name != 'push' && matrix.bundle_name != '' && "
                        "steps.for-test-artifact.outcome == 'success'", dispatch)
        self.assertIn('continue-on-error: true', dispatch)
        self.assertIn('steps.for-test-artifact.outputs.artifact-id', dispatch)
        self.assertIn("workflow_id: 'pccl-daily-full.yml'", dispatch)
        self.assertIn('createWorkflowDispatch', dispatch)
        self.assertIn("dataset: 'full'", dispatch)
        self.assertIn("scheduledDay === 0 || scheduledDay === 6", dispatch)
        self.assertIn("weeklyFriday = scheduledDay === 5", dispatch)
        self.assertIn("const dailyAllowedNodes = scheduledDay === null ? '1,2,4' : '1,2,4,8'", dispatch)
        self.assertIn("allowed_nodes: scopedOnly ? '1,2' : weeklyFriday ? '1,2,4,8,16' : dailyAllowedNodes",
                      dispatch)
        self.assertIn('options: [all, 810e_eic_device_api, rma_gin_p2p_perf, 810e_gin_p2p_perf]', build)
        self.assertIn('if test_scope != "all" and not for_test:', build)
        self.assertIn("platform: deviceApiOnly || eicGinP2POnly ? 'oam810e_eic' : 'all'", dispatch)
        self.assertIn("eicGinP2POnly ? {suite: eicGinP2PSuites.join(',')} : {}", dispatch)
        self.assertIn("execution_timeout_minutes: weeklyFriday ? '2880' : '1440'", dispatch)
        for suite in ('rma_perf_shm_single_node_suite', 'gin_p2p_perf_890P_multi_nodes2_suite',
                      'gin_p2p_perf_810e_multi_nodes2_suite'):
            self.assertIn(suite, dispatch)
        self.assertIn('eicGinP2PSuites', dispatch)
        self.assertIn("process.env.TEST_SCOPE === '810e_gin_p2p_perf'", dispatch)
        self.assertIn('needs: [prepare, build]', build.split('\n  upload:\n', 1)[1])
        self.assertEqual(text.count('ALLOWED_NODES:'), 1)
        self.assertIn("ALLOWED_NODES: ${{ inputs.allowed_nodes || '1,2,4,8' }}", text)
        self.assertIn('allowed_nodes:', text)
        self.assertIn('Manual runs default to 1,2,4,8; enter 1,2,4,8,16 to include 16-node cases.', text)
        self.assertIn('DATASET: ${{ inputs.dataset }}', text)
        self.assertIn('default: smoke', text)
        self.assertIn('default: 500', text)
        self.assertIn('execution_timeout_minutes:', text)
        self.assertIn('Per-group queue and execution timeout in minutes for manual runs', text)
        self.assertEqual(manual_execution_timeout_default(text), 1440)
        self.assertIn('REQUESTED_EXECUTION_TIMEOUT_MINUTES: ${{ inputs.execution_timeout_minutes }}', text)
        self.assertIn(
            'EXECUTION_TIMEOUT_MINUTES: ${{ needs.prepare.outputs.execution_timeout_minutes }}', text)

    def test_daily_auxiliary_downloads_use_the_pinned_retry_action(self):
        text = FULL_WORKFLOW.read_text()
        self.assertEqual(text.count('uses: t-head/pccl/.github/actions/download-artifact-retry@'
                                    '42c06876282e700ae0434b4577fedd757b6f2db1'), 5)

    def test_bundle_downloads_by_id_do_not_require_a_local_action(self):
        text = FULL_WORKFLOW.read_text()
        self.assertNotRegex(text, r'(?m)^\s*(?:- )?uses: \./')
        self.assertIn('  actions: read', text)
        for job, run_id, path in (
                ('bundle', '${{ steps.origin.outputs.run_id }}', 'for-test-download'),
                ('execute', '${{ needs.bundle.outputs.build_run_id }}', 'build-download')):
            with self.subTest(job=job):
                section = re.search(rf'^  {job}:\n.*?(?=^  [\w-]+:|\Z)', text, re.M | re.S).group()
                download, = re.findall(r'^      - name: Download the for-test bundle by ID\n'
                                       r'.*?(?=^      - |\Z)', section, re.M | re.S)
                for setting in ('uses: actions/download-artifact@v4',
                                'artifact-ids: ${{ inputs.build_artifact_id }}',
                                'github-token: ${{ github.token }}', 'merge-multiple: true',
                                f'run-id: {run_id}', f'path: {path}'):
                    self.assertIn(setting, download)
                if job == 'bundle':
                    self.assertLess(section.index('id: origin'), section.index(download))
                else:
                    self.assertIn("if: steps.build-cache.outputs.state == 'miss'", download)
                    restore = section.split('- name: Restore the NAS build cache\n', 1)[1]
                    restore = restore.split('\n      - ', 1)[0]
                    self.assertIn('--expected-sha256 "$EXPECTED_SHA"', restore)


class ForTestBundleTests(unittest.TestCase):
    def test_generated_full_cases_match_the_bundle_binary_contract(self):
        workflow = FULL_WORKFLOW.read_text()
        script = (ROOT / '.github/workflows/scripts/pccl_for_test_hggcrt13_ubuntu24_build.sh').read_text()
        required = set()
        for platform, variable in (('m890p', 'GENERATED_DEFINITIONS'),
                                   ('oam810e_eic', 'GENERATED_810E_DEFINITIONS')):
            start = workflow.index(f'{variable}=(')
            end = workflow.index('--suites ', start)
            definitions = re.findall(r'--definition (\S+)', workflow[start:end])
            self.assertTrue(definitions)
            for definition in definitions:
                bundle = generate_cases.generate_bundle(ROOT / definition, DEFINITIONS / 'suites.json',
                                                        '1' * 40, '2' * 40, 'full', platform=platform)
                for row in bundle['rows']:
                    required.update(re.findall(r'\b(?:[A-Za-z0-9_]+_perf|\w+Test)\b', row['cmd']))
        self.assertTrue({'pcclCommShrinkTest', 'pcclCommGrowTest', 'pcclCommRevokeTest', 'pcclSymkGroupTest'} <= required)
        self.assertTrue({
            'ginGetBW_perf', 'ginGetLatency_ping_perf', 'ginPutBW_perf',
            'ginPutLatency_ping_perf', 'ginPutLatency_pingPong_perf', 'ginSignalBW_perf',
            'ginSignalLatency_ping_perf', 'ginSignalLatency_pingPong_perf',
        } <= required)
        self.assertLessEqual(required, set(for_test_bundle.BINARIES))
        for binary in required:
            self.assertRegex(script, rf'\b{re.escape(binary)}\b')
        self.assertIn('configure_eic_ipv6.sh', script)
        self.assertIn('PCCL_HOME="${source_home}/pccl/build" MPI=1', script)
        self.assertNotIn('PPU_ARCHS=', script)
        self.assertEqual(workflow.count('--binary-dir "$build_output/pccl_build/multi_process"'), 3)
        self.assertNotIn("--pccl-revision '${{ github.sha }}'", workflow)

    @staticmethod
    def make_bundle(directory, *, missing=()):
        manifest = for_test_bundle.identity('1' * 40, '2' * 40, 'main')
        files = {name: 'placeholder\n' for name in
                 for_test_bundle.REQUIRED_FILES + for_test_bundle.REQUIRED_EXECUTABLES}
        files[for_test_bundle.MANIFEST] = json.dumps(manifest)
        files['pccl_build/lib/libpccl.so.2'] = 'library\n'
        for name, text in files.items():
            if name not in missing:
                path = directory / 'tree' / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                if name in for_test_bundle.REQUIRED_EXECUTABLES:
                    path.chmod(0o755)
        (directory / 'tree/pccl_build/lib/libpccl.so').symlink_to('libpccl.so.2')
        download = directory / 'download'
        download.mkdir()
        archive = download / f'{for_test_bundle.NAME}.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            tar.add(directory / 'tree', arcname='.')
        return archive

    def test_original_bundle_stages_and_restores_with_runner_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = self.make_bundle(root)
            original = archive.read_bytes()
            staged = for_test_bundle.prepare_cache(archive.parent)
            self.assertEqual(staged['pccl_revision'], '1' * 40)
            self.assertEqual(staged['pccl_tests_revision'], '2' * 40)
            cached = root / 'cache/standard' / staged['artifact_sha256']
            artifact_cache.publish(archive.parent, cached, 'standard', staged['pccl_revision'],
                                   staged['pccl_tests_revision'], staged['artifact_sha256'])
            self.assertEqual((cached / 'output_standard.tar.gz').read_bytes(), original)
            runtime = root / 'runtime'
            subprocess.run(['bash', str(ROOT / '.github/workflows/scripts/stage_for_test_bundle.sh'),
                            str(cached), str(runtime)], check=True)
            self.assertTrue((runtime / 'lib/libpccl.so').is_file())
            self.assertEqual(run_cases._runner_root(runtime), runtime / 'pccl-tests')
            self.assertTrue((runtime / for_test_bundle.BINARY_DIR / 'pcclCommGrowTest').is_file())
            self.assertTrue((runtime / 'pccl/.github/workflows/scripts/configure_eic_ipv6.sh').is_file())

    def test_missing_native_test_is_rejected_before_hardware_allocation(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = self.make_bundle(Path(temp), missing=(f'{for_test_bundle.BINARY_DIR}/pcclCommGrowTest',))
            with self.assertRaisesRegex(ValueError, 'missing: .*pcclCommGrowTest'):
                for_test_bundle.read_bundle(archive)

    def test_missing_eic_ipv6_helper_is_rejected_before_hardware_allocation(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = self.make_bundle(
                Path(temp), missing=('pccl/.github/workflows/scripts/configure_eic_ipv6.sh',))
            with self.assertRaisesRegex(ValueError, 'missing: .*configure_eic_ipv6.sh'):
                for_test_bundle.read_bundle(archive)

    def test_restore_rejects_replaced_bundle_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = self.make_bundle(root / 'original')
            expected = for_test_bundle.prepare_cache(original.parent)
            replacement = self.make_bundle(root / 'replacement')
            tree = root / 'replacement/tree'
            (tree / 'pccl_build/lib/libpccl.so.2').write_text('different library\n')
            with tarfile.open(replacement, 'w:gz') as bundle:
                bundle.add(tree, arcname='.')
            for_test_bundle.prepare_cache(replacement.parent)
            with self.assertRaisesRegex(ValueError, 'Build record differs'):
                artifact_cache.publish(replacement.parent, root / 'cache/standard' / expected['artifact_sha256'],
                                       'standard', expected['pccl_revision'], expected['pccl_tests_revision'],
                                       expected['artifact_sha256'])


if __name__ == '__main__':
    unittest.main()
