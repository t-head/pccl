#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-off reproduction of the non-passing cases from an immutable coverage attempt."""
import argparse
from collections import Counter
import csv
from html import escape
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pccl_host_coverage as host
import pccl_m890p_coverage as full

RUN = '46339756404'
SOURCE = '751f7deffbbb60adc4f8c0b64b8b28d8d7c8bded'
RUNTIME = '5bc6d9d9d8b375408fe3f20137cc7d9ea3dfbf2d96289846d4d7bed4f187beec'
SELECTION = '889f2a6430a2ed19b0c5d32127ba3abce64cec947cc409f8e528a90e235d9672'
BASE_PROFILES = 'cb247d25549a41e2deef98911987eac2b6b9b9f8e6d4bb64dcd8bfe8eaeb6bcb'
RESULT_FILES = '0d5f3455592d766ecfd55461b13c47d582354bc59f2d4a2f08a42996d2e1fe1a'
BEFORE = {'PASSED': 6851, 'NOT_RUN': 653, 'FAILED': 51, 'TIMEOUT': 30, 'CANCELLED': 2}
BASE_METRICS = {'lines': (18988, 37159), 'functions': (1755, 2820), 'branches': (15044, 77348)}
KEYS = full.KEY_FIELDS
CASE_BUDGET = 1800  # First attempt: 300 seconds for some instrumented suites; four finished after 809–846s.
CHUNK = 48


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return full.artifact_cache.file_sha256(path)


def read(path):
    return json.loads(path.read_text())


def load_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def identity():
    require(os.environ['PCCL_REVISION'] == SOURCE and os.environ['RUNTIME_SHA'] == RUNTIME, 'Build mismatch')
    return full.build_identity()


def make_plan(selection, shards, out):
    full.case_group_cache.validate(selection, SELECTION)
    ledger, chunks, files = [], [], []
    for group in full.manifest(selection):
        gid = group['id']
        shard = shards / f'pccl-m890p-gcov-{RUN}-1-shard-{gid}'
        require(read(shard / 'receipt.json') == {'group_id': gid, 'selection_sha256': SELECTION, 'build': identity()},
                f'Wrong original receipt: {gid}')
        files.append(f"{gid}:{digest(shard / 'results.csv')}\n")
        rows = load_csv(shard / 'results.csv')
        by_key = {full.case_key(r): r for r in rows}
        keys = list(map(tuple, group['case_keys']))
        require(set(keys) == set(by_key) and len(rows) == len(keys), f'Original results do not reconcile: {gid}')
        targets = []
        for key in keys:
            row = by_key[key]
            ledger.append({'original_group': gid, **{k: row[k] for k in KEYS}, 'before': row['status']})
            if row['status'] != 'PASSED':
                targets.append(key)
        if targets:
            require(group['nodes'] == 1 and group['cards_per_node'] == 8, 'Unexpected retry resource shape')
        for start in range(0, len(targets), CHUNK):
            subset = targets[start:start + CHUNK]
            chunks.append({'id': f'r{len(chunks)+1:03}', 'parent': gid, 'keys': subset, 'count': len(subset)})
    require(hashlib.sha256(''.join(sorted(files)).encode()).hexdigest() == RESULT_FILES, 'Original CSV hash mismatch')
    require(Counter(r['before'] for r in ledger) == BEFORE, 'Unexpected first-attempt statuses')
    require(len({full.case_key(r) for r in ledger}) == 7587, 'Original cases not unique')
    require(sum(c['count'] for c in chunks) == 736, 'Not exactly 736 retry cases')
    out.mkdir(exist_ok=False)
    write_csv(out / 'baseline.csv', ledger)
    host.write_json(out / 'chunks.json', chunks)
    return [{'id': c['id'], 'count': c['count'], 'parent': c['parent']} for c in chunks]


def checked_plan(shared):
    full.case_group_cache.validate(shared / 'plan', os.environ['PLAN_SHA'])
    return read(shared / 'plan/chunks.json')


def inputs_for_retry(selection, chunk):
    inputs = full.run_cases.load_inputs(selection / chunk['parent'], 'standard')
    require(inputs['metadata']['source_revision'] == SOURCE and
            inputs['metadata']['runner_revision'] == full.artifact_cache.PCCL_TESTS_REVISION, 'CSV source mismatch')
    by_key = {full.case_key(c): c for c in inputs['cases']}
    inputs['cases'] = [by_key[tuple(key)].copy() for key in chunk['keys']]
    for case in inputs['cases']:
        suite = case['suite_spec']
        require(suite['nodes'] == 1 and suite['cards_per_node'] == 8, 'Unexpected retry allocation')
        case['suite_spec'] = dict(suite, timeout=max(suite['timeout'], CASE_BUDGET))
        if 'run_test.py' in case['cmd']:
            require(case['cmd'].count('run_test.py ') == 1 and '--process-group' not in case['cmd'], 'Unexpected driver')
            case['cmd'] = case['cmd'].replace('run_test.py ', 'run_test.py --process-group normal ', 1)
    return inputs


def receipt(chunk):
    return {'build': identity(), 'parent_run': RUN, 'parent_attempt': 1, 'retry_run': os.environ['RETRY_RUN'],
            'retry_attempt': os.environ['RETRY_ATTEMPT'], 'selection_sha256': SELECTION, 'plan_sha256': os.environ['PLAN_SHA'],
            'chunk': chunk['id'], 'parent_group': chunk['parent'], 'minimum_timeout_seconds': CASE_BUDGET}


def execute(shared, gid, iface):
    full.case_group_cache.validate(shared / 'selection', SELECTION)
    runtime = shared / 'runtime'
    full.check_runtime(runtime)
    chunk, = [c for c in checked_plan(shared) if c['id'] == gid]
    inputs = inputs_for_retry(shared / 'selection', chunk)
    dest = shared / 'groups' / gid
    export = dest / 'export'
    export.mkdir(parents=True, exist_ok=False)
    test_root, binary_dir = full.stage_test_root(dest, runtime)
    env = os.environ.copy()
    env.pop('PCCL_PATH', None)
    rows = full.run_cases.run_all(inputs, test_root, binary_dir, dest / 'cases', None, env, iface,
                                  build_identity=identity(), map_nvidia_devices=True)
    shutil.copyfile(dest / 'cases/results.csv', export / 'results.csv')
    host.write_json(export / 'receipt.json', receipt(chunk))
    return int(any(row['status'] != 'PASSED' for row in rows))


def reconcile(shared, chunks):
    rows = load_csv(shared / 'plan/baseline.csv')
    baseline = {full.case_key(r): r for r in rows}
    for r in rows:
        r.update(retry_group='', retry_status='', retry_seconds='', retry_error='', effective_status=r['before'])
    profiles, errors, received = [], {}, 0
    for c in chunks:
        gid = c['id']
        d = shared / 'groups' / gid / 'export'
        keys = set(map(tuple, c['keys']))
        for k in keys:
            require(baseline[k]['before'] != 'PASSED' and not baseline[k]['retry_group'], 'Unexpected or duplicate retry')
            baseline[k].update(retry_group=gid, retry_status='NO_RESULT')
        if not (d / 'receipt.json').is_file():
            errors[gid] = 'No completed retry receipt; previous result retained'
            continue
        require(read(d / 'receipt.json') == receipt(c), f'Wrong retry receipt: {gid}')
        retried = load_csv(d / 'results.csv')
        require(len(retried) == len(keys) and {full.case_key(r) for r in retried} == keys and
                all(r['status'] in full.STATUSES for r in retried), f'Retry Case mismatch: {gid}')
        for row in retried:
            baseline[full.case_key(row)].update(retry_status=row['status'], effective_status=row['status'],
                                                retry_seconds=row['duration_seconds'], retry_error=row['error'])
        received += len(retried)
        try:
            profiles.extend(full.group_profiles(d / 'profiles', shared / 'runtime/notes', 1))
        except (ValueError, OSError) as e:
            errors[gid] = f'Results retained, retry counters excluded: {e}'
    return rows, profiles, errors, received


def report(shared, source, output):
    output.mkdir(exist_ok=False)
    runtime = shared / 'runtime'
    full.check_runtime(runtime)
    for tool in ('gcov-13', 'gcov-tool-13'):
        require(host.version(tool) == (runtime / f'{tool}-version.txt').read_text().strip(), 'GCOV version mismatch')
    require((source / '.git').exists() and subprocess.check_output(['git', '-c', f'safe.directory={source}',
            '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip() == SOURCE, 'Report source mismatch')
    rows, new, errors, received = reconcile(shared, checked_plan(shared))
    write_csv(output / 'case-history.csv', rows)
    archived = shared / 'baseline-profiles.tar.gz'
    require(digest(archived) == BASE_PROFILES, 'Original merged profile digest mismatch')
    old = output.parent / 'original-profiles'
    with tarfile.open(archived) as tf:
        tf.extractall(old, filter='data')
    notes = runtime / 'notes'
    old_notes = {p.relative_to(old) for p in old.rglob('*.gcno')}
    require(old_notes == {p.relative_to(notes) for p in notes.rglob('*.gcno')} and len(old_notes) == 122
            and all(digest(old/p) == digest(notes/p) for p in old_notes), 'Build notes differ from original counters')
    old_paths = full.inventory(old, notes)
    require(len(old_paths) == 122, 'Incomplete original merged profile')
    full.merge_profiles([(old, old_paths)] + new, notes, source / 'build', output)
    shutil.copytree(runtime / 'include', source / 'build/include')
    # Finite guard for the combined counters. Do not silence GCOV parse errors.
    host.SUSPICIOUS_HITS_THRESHOLD = 1 << 47
    metrics = host.collect(source, source / 'build', output, 'gcov-13 --relative-only')
    for name, (before, total) in BASE_METRICS.items():
        require(metrics[name]['total'] == total and before <= metrics[name]['covered'] <= total,
                f'Coverage denominator changed or coverage decreased: {name}')
        metrics[name]['baseline_covered'] = before
        metrics[name]['newly_covered'] = metrics[name]['covered'] - before
    final = Counter(r['effective_status'] for r in rows)
    status = 'passed' if final['PASSED'] == len(rows) and received == 736 and not errors else 'partial'
    summary = dict(status=status, source_revision=SOURCE, original_run=RUN, original_attempt=1,
                   runtime_sha256=RUNTIME, original_profiles_sha256=BASE_PROFILES, retry_run=os.environ['RETRY_RUN'],
                   retry_attempt=os.environ['RETRY_ATTEMPT'], first_attempt=BEFORE, effective=final,
                   retry_results=dict(Counter(r['retry_status'] for r in rows if r['retry_group'])),
                   expected_retries=736, received_retries=received, retry_profile_slots=len(new),
                   shard_errors=errors, coverage=metrics, minimum_retry_timeout_seconds=CASE_BUDGET)
    host.write_json(output / 'summary.json', summary)
    body = ''.join('<tr>'+''.join('<td>'+escape(r[k])+'</td>' for k in ('original_group', *KEYS, 'before', 'retry_status',
                   'effective_status', 'retry_error'))+'</tr>' for r in rows if r['retry_group'])
    details = '<table><thead><tr>' + ''.join('<th>'+k+'</th>' for k in
        ('Group','Plan','Suite','Case','First','Retry','Effective','Retry error'))+'</tr></thead><tbody>'+body+'</tbody></table>'
    (output / 'retry-cases.html').write_text('<!doctype html><meta charset=utf-8><title>PCCL retry cases</title>'
        '<style>body{font:15px system-ui;margin:1.5rem}table{width:100%;font-size:13px}td,th{padding:.4rem;'
        'text-align:left;border-bottom:1px solid #ddd;overflow-wrap:anywhere}</style><a href="index.html">Combined coverage</a>'
        '<h1>All 736 retry targets</h1><p>Results from both attempts. Use your browser search to find a Case.</p>'+details)
    table = ''.join(f'<li>{k}: {v["covered"]:,}/{v["total"]:,} (+{v["newly_covered"]:,})</li>' for k,v in metrics.items()
                    if k in BASE_METRICS)
    (output / 'index.html').write_text('<!doctype html><meta charset=utf-8><title>PCCL combined host coverage</title>'
        '<style>body{font:16px system-ui;margin:2rem}td,th{padding:.4rem;border-bottom:1px solid #ddd;text-align:left;'
        'overflow-wrap:anywhere}table{width:100%;font-size:13px}</style><h1>PCCL host coverage · '+status+'</h1>'
        f'<p>First run: {RUN}/1; retries received: {received}/736; distinct Cases: {len(rows)}. '
        'Retry timeout floor: 1800 seconds. A recovered Case is not a first-attempt pass.</p><ul>'+table+
        '</ul><p><a href="html/index.html">Line detail</a> · <a href="coverage.xml">Cobertura</a> · '
        '<a href="retry-cases.html">All 736 retry targets</a> · <a href="case-history.csv">All 7,587 cases and both attempts</a></p>')
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as f:
            print(f'### Combined host coverage: {status}\n\nRetries with results: {received}/736. '
                  f'Distinct cases: {len(rows)}. Effective results: {dict(final)}.\n', file=f)
            for k in BASE_METRICS:
                v = metrics[k]
                print(f'- {k}: {v["covered"]}/{v["total"]} (+{v["newly_covered"]})', file=f)
    return int(status != 'passed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('plan','run','report'))
    p.add_argument('shared', type=Path)
    p.add_argument('--shards', type=Path)
    p.add_argument('--group')
    p.add_argument('--iface')
    p.add_argument('--source', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.mode == 'plan':
        matrix = make_plan(args.shared / 'selection', args.shards, args.shared / 'plan')
        with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
            print('matrix='+json.dumps({'include':matrix}, separators=(',',':')), file=f)
            print('plan_sha='+full.case_group_cache.tree_sha256(args.shared/'plan'), file=f)
        return 0
    if args.mode == 'run':
        return execute(args.shared, args.group, args.iface)
    return report(args.shared, args.source, args.output.resolve())


if __name__ == '__main__':
    sys.exit(main())
