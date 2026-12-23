#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate a comparison from same-allocation benchmark logs."""
import argparse
import csv
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xtest'))
from run_cases import parse_performance, SUMMARY

GROUPS = {'m890p-single': 27, 'm890p-dual': 18, '810e-single': 36}
SUITES = {
    'op_perf_shm_single_node_suite': '890P CX8 单机 ICN',
    'op_perf_shm_multi_nodes2_suite': '890P CX8 同 rack 双机 ICN',
    'op_perf_rdma_shm_multi_nodes2_suite': '890P CX8 同 rack 双机 RDMA',
    'op_perf_eic_810e_single_node_suite': '810E EIC 单机',
}
MNNVL = re.compile(r'\bMNNVL 1 cliqueId\b')
RDMA = re.compile(r'\bvia NET/IB/')
CROSS_NET = re.compile(r'Channel [^:]+:\s*(\d+)\[[^]]+\] -> (\d+)\[[^]]+\].* via NET/')


def verify_transport(suite, log):
    if suite in {'op_perf_shm_single_node_suite', 'op_perf_shm_multi_nodes2_suite'} and not MNNVL.search(log):
        raise ValueError('MNNVL=1 requested but active MNNVL was not confirmed')
    if suite == 'op_perf_shm_multi_nodes2_suite':
        if any(int(a)//8 != int(b)//8 for a,b in CROSS_NET.findall(log)):
            raise ValueError('Cross-node NET transport observed in an ICN case')
    if suite == 'op_perf_rdma_shm_multi_nodes2_suite' and (MNNVL.search(log) or not RDMA.search(log)):
        raise ValueError('Expected NET/IB RDMA with MNNVL disabled was not confirmed')

METRICS = ('time', 'algbw', 'busbw')
KEYS = ('size', 'count', 'type', 'redop', 'root', 'placement', 'time_kind')
VERSIONS = tuple((p, v) for p in (1, 2, 3) for v in ('A', 'B'))


def write_csv(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def collect(root, groups=GROUPS):
    points = defaultdict(dict)
    anomaly = []
    counts = {}
    raw_readings = []
    for group, expected in groups.items():
        for pair, variant in VERSIONS:
            directory = root / group / f'{pair}-{variant}'
            manifest = directory / 'results.csv'
            counts[group, pair, variant] = Counter()
            if not manifest.is_file():
                anomaly.append((group, pair, variant, '', '', 'missing results.csv'))
                continue
            with manifest.open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != expected:
                anomaly.append((group, pair, variant, '', '', f'expected {expected}, got {len(rows)}'))
            for row in rows:
                plan, suite, case, status = (row[k] for k in ('plan', 'suite', 'name', 'status'))
                if status != 'PASSED':
                    counts[group, pair, variant][status] += 1
                    anomaly.append((group, pair, variant, suite, case, status + ': ' + row.get('error', '')))
                    continue
                try:
                    log = (directory / plan / suite / case / 'raw.log').read_text(encoding='utf-8', errors='replace')
                    if not SUMMARY.search(log):
                        raise ValueError('missing successful correctness summary')
                    verify_transport(suite, log)
                    seen = set()
                    data = []
                    for r in parse_performance(log, allow_unsupported=True, skip_malformed=True):
                        if r['wrong'] == 'N/A':
                            continue
                        # These are actual byte counts, not the nominal -b/-f sweep.
                        # Small requested sizes can round down to the same zero payload.
                        if int(r['size']) == 0 and int(r['count']) == 0:
                            counts[group, pair, variant]['ZERO_SIZE_POINTS_EXCLUDED'] += 1
                            continue
                        key = (group, suite, case, *(r[k] for k in KEYS))
                        values = tuple(float(r[k]) for k in METRICS)
                        if key in seen or not all(math.isfinite(x) for x in values) or values[0] <= 0 or any(x < 0 for x in values):
                            raise ValueError('invalid or duplicate measurement point')
                        seen.add(key)
                        data.append((key, values))
                    if not data:
                        raise ValueError('no usable measurements')
                except (OSError, ValueError) as exc:
                    counts[group, pair, variant]['INVALID_LOG'] += 1
                    anomaly.append((group, pair, variant, suite, case, str(exc)))
                    continue
                counts[group, pair, variant]['PASS'] += 1
                for key, values in data:
                    points[key][pair, variant] = values
                    raw_readings.append((*key, pair, variant, *values))
    return points, raw_readings, anomaly, counts


def main(root, output, base_sha, patch_sha):
    groups = GROUPS
    output.mkdir(parents=True, exist_ok=True)
    points, readings, anomalies, counts = collect(root, groups)
    header = ('group', 'suite', 'case', *KEYS)
    write_csv(output / 'measurements.csv', (*header, 'pair', 'variant', *METRICS), readings)
    write_csv(output / 'anomalies.csv', ('group', 'pair', 'variant', 'suite', 'case', 'detail'), anomalies)
    compared = []
    incomplete = []
    rollup = defaultdict(list)
    for key, data in sorted(points.items()):
        missing = [f'{p}-{v}' for p, v in VERSIONS if (p, v) not in data]
        if missing:
            incomplete.append((*key, ','.join(missing)))
            continue
        row = list(key)
        for i in range(len(METRICS)):
            a = [data[p, 'A'][i] for p in (1, 2, 3)]
            b = [data[p, 'B'][i] for p in (1, 2, 3)]
            am, bm = statistics.median(a), statistics.median(b)
            delta = (bm / am - 1) * 100 if am > 0 else None
            row.extend((am, bm, delta, min(a), max(a), min(b), max(b)))
            if i == 0:
                rollup[key[1], key[-2]].append(delta)
        compared.append(row)
    fields = ('A_median', 'B_median', 'B_minus_A_pct', 'A_min', 'A_max', 'B_min', 'B_max')
    write_csv(output / 'paired-comparison.csv', (*header, *(f'{m}_{f}' for m in METRICS for f in fields)), compared)
    write_csv(output / 'incomplete-points.csv', (*header, 'missing_samples'), incomplete)
    out = ['# PCCL #163 Op Perf A/B 对比', '',
           f'A：`{base_sha[:8]}`；B：`{patch_sha[:8]}`（同一基线仅叠加 #163）。',
           '每个分组顺序为 A→B、B→A、A→B。逐点以三次中位数对比，变化率为 `(B/A - 1) × 100%`。耗时为负表示更快。', '',
           '| 分组 | 每版用例 | A1 / A2 / A3 有效用例 | B1 / B2 / B3 有效用例 |', '|---|---:|---:|---:|']
    for g, count in groups.items():
        values = [' / '.join(str(counts[g, p, v]['PASS']) for p in (1, 2, 3)) for v in ('A', 'B')]
        out.append(f'| {g} | {count} | {values[0]} | {values[1]} |')
    zero_points = sum(c['ZERO_SIZE_POINTS_EXCLUDED'] for c in counts.values())
    out += ['', f'已排除 {zero_points} 条原始 0 B 测量记录（不映射为非零实测数据）。',
            '', f'完整配对点 **{len(compared)}**；样本不足点 **{len(incomplete)}**；用例或分组异常 **{len(anomalies)}**。',
            '', '| 场景 | 内存布局 | 配对点数 | 耗时变化点位中位数 | 至少快 5% | 至少慢 5% |', '|---|---|---:|---:|---:|---:|']
    for (suite, placement), values in sorted(rollup.items()):
        out.append(f'| {SUITES.get(suite, suite)} | {placement} | {len(values)} | {statistics.median(values):+.2f}% | '
                   f'{sum(x <= -5 for x in values)} | {sum(x >= 5 for x in values)} |')
    out += ['', '以上按点统计，不能代替逐算子、逐消息大小的结果；5% 为展示阈值，不是统计显著性。',
            '', '- `paired-comparison.csv`：逐算子、消息大小和布局的耗时、algbw、busbw 中位数、范围及变化。',
            '- `measurements.csv`：全部可用原始测量点。',
            '- `incomplete-points.csv`、`anomalies.csv`：没有纳入完整 A/B 的数据。', '']
    (output / 'report.md').write_text('\n'.join(out), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--base-sha', required=True)
    parser.add_argument('--patch-sha', required=True)
    main(**vars(parser.parse_args()))
