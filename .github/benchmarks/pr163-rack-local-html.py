#!/usr/bin/env python3
"""Build a standalone, run-scoped HTML report from a fresh paired comparison."""
import argparse
import csv
import json
from pathlib import Path

METRICS = ('time', 'algbw', 'busbw')
TOPOLOGIES = (
    *(('op_perf_shm_single_node_suite', r, f'890P CX8 单机 ICN · {r} ranks') for r in (2, 4, 8)),
    ('op_perf_shm_multi_nodes2_suite', 16, '890P CX8 同 rack 双机 ICN · 16 ranks'),
    ('op_perf_rdma_shm_multi_nodes2_suite', 16, '890P CX8 同 rack 双机 RDMA · 16 ranks'),
    *(('op_perf_eic_810e_single_node_suite', r, f'810E EIC 单机 · {r} ranks') for r in (2, 4, 8, 16)),
)


def rows(directory, name):
    with (directory / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def build(directory, output, run_id, run_url, benchmark_result, base_sha, patch_sha):
    paired = rows(directory, 'paired-comparison.csv')
    incomplete = rows(directory, 'incomplete-points.csv')
    anomalies = rows(directory, 'anomalies.csv')
    topologies = TOPOLOGIES
    charts = [{'label': label, 'cases': {}} for _, _, label in topologies]

    def layouts_for(row):
        case = row['case']
        for (suite, ranks, _), chart in zip(topologies, charts):
            if row['suite'] == suite and f'_ranks_{ranks}_' in case:
                return chart['cases'].setdefault(case, {})
        return None

    for row in incomplete + anomalies:
        layouts_for(row)
    for row in paired:
        size = int(row['size'])
        layouts = layouts_for(row)
        if size <= 0 or layouts is None:
            continue
        # Keep incompatible measurement definitions in separate curves.
        label = ' · '.join(row[k] for k in ('placement', 'time_kind', 'type', 'redop', 'root'))
        series = layouts.setdefault(label, [])
        series.append([size, *[float(row[f'{m}_{v}_median']) for m in METRICS for v in 'AB']])
    for chart in charts:
        for series_by_layout in chart['cases'].values():
            for series in series_by_layout.values():
                series.sort(key=lambda p: p[0])
    smallest = min((point[0] for chart in charts for layouts in chart['cases'].values()
                    for series in layouts.values() for point in series), default=8)
    payload = dict(axisStart=min(8, 2 ** (smallest.bit_length() - 1)), runId=run_id, runUrl=run_url, benchmark=benchmark_result,
                   base=base_sha[:7], patch=patch_sha[:7], charts=charts,
                   incomplete=len(incomplete), paired=sum(len(s) for c in charts
                       for layouts in c['cases'].values() for s in layouts.values()),
                   anomalies=[[r[k] for k in ('group', 'pair', 'variant', 'case', 'detail')]
                              for r in anomalies])
    document = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    data = json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    output.write_text(document.replace('@@REPORT_DATA@@', data.replace('<', '\\u003c')), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    for arg in ('run-id', 'run-url', 'benchmark-result', 'base-sha', 'patch-sha'):
        parser.add_argument(f'--{arg}', required=True)
    build(**vars(parser.parse_args()))
