#!/usr/bin/env python3
"""Add the EIC single-node matrix and pin the benchmark transport choices."""
import csv
import sys
from pathlib import Path

OPS = ('all_gather', 'all_reduce', 'alltoall', 'broadcast', 'gather', 'reduce',
       'reduce_scatter', 'scatter', 'sendrecv')
EIC_PLAN = 'pccl_810e_op_perf_eic_single_node1_plan'
EIC_SUITE = 'op_perf_eic_810e_single_node_suite'


def revise(path, update):
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    update(rows)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def add_eic(rows):
    rows.append(dict(plan=EIC_PLAN, suite=EIC_SUITE, nodes=1, cards_per_node=16,
                     timeout=300, env='op_perf.env'))


def pin_cases(rows):
    icn = {'op_perf_shm_single_node_suite', 'op_perf_shm_multi_nodes2_suite'}
    rdma = 'op_perf_rdma_shm_multi_nodes2_suite'
    for row in rows:
        if row['suite'] in icn | {rdma}:
            mode = 0 if row['suite'] == rdma else 1
            cmd = row['cmd'].replace(' -x NCCL_MNNVL_ENABLE=0', '')
            assert cmd.startswith('mpirun ')
            row['cmd'] = cmd.replace('mpirun ',
                                     f'mpirun -x NCCL_MNNVL_ENABLE={mode} -x PCCL_MNNVL_ENABLE={mode} ', 1)
            # Keep INIT/NET evidence in the raw logs even for the single-node ICN suite.
            row['cmd'] = row['cmd'].replace(' -x NCCL_DEBUG_SUBSYS=ALLOC,PROFILE', '')
            row['check'] = 'validation_summary'
    for ranks in (2, 4, 8, 16):
        for op in OPS:
            core = '--core_dump 0 ' if ranks == 16 else ''
            cmd = (f'mpirun --allow-run-as-root -np {ranks} -npernode {ranks} '
                   '-mca btl_tcp_if_include {mpi_interface} -mca btl ^openib '
                   '-mca btl_openib_warn_no_device_params_found 0 -x NCCL_DEBUG=INFO '
                   f'{op}_perf -t 1 -g 1 -d half -b 8 -e 16G -f 2 -n 20 -w 5 {core}--elapsed_type 1')
            rows.append(dict(plan=EIC_PLAN, suite=EIC_SUITE,
                             name=f'test_op_{op}_perf_ranks_{ranks}_nnodes1',
                             check='validation_summary', cmd=cmd))


if __name__ == '__main__':
    output = Path(sys.argv[1])
    revise(output / 'suites.csv', add_eic)
    revise(output / 'standard.csv', pin_cases)
