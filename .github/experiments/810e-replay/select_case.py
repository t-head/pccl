"""Select exactly one unchanged Case from the verified original grouped export."""
import csv
import shutil
import sys
from pathlib import Path

xtest = Path(__file__).resolve().parents[2] / 'xtest'
sys.path.insert(0, str(xtest))
import case_group_cache
import run_cases

GROUPS = 'dbb4c0698209ba2d5dc96d5460d120d9cce19e6fe7c55c93acc4c9c1433a7638'
CASES = {
    'memory': ('g040', 1, 'pccl_810e_postsil_unit_test_single_node1_plan',
               'postsil_unit_test_810e_single_node_suite',
               'test_master_1_0_daily_collPcclUnitTest_algo_Ring_auto_detect_1_data_size_13GB_'
               'devices_4_5_6_7_proto_SignalBulk_run_type_ppu_umd_coll_type_AllGather_dtype_half_'
               'num_elems_6979321856_num_gpus_4_num_iterations_1'),
    'ipc': ('g050', 2, 'pccl_810e_commabort_test_multi_node2_plan', 'commabort_test_810e_multi_nodes2_suite',
            'test_CommAbortTest_all_reduce_b1g_a0_t2_g2'),
}


def select(root, output, mode):
    group, nodes, plan, suite, name = CASES[mode]
    case_group_cache.validate(root, GROUPS)
    source = root / group
    shutil.copytree(source, output)
    for filename, fields in [('standard.csv', run_cases.CASE_FIELDS), ('suites.csv', run_cases.SUITE_FIELDS)]:
        with (source / filename).open(newline='') as stream:
            selected = [r for r in csv.DictReader(stream) if r['plan'] == plan and r['suite'] == suite
                        and ('name' not in r or r['name'] == name)]
        if len(selected) != 1:
            raise ValueError(f'Expected exactly one {filename} row for {name}')
        with (output / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(selected)
    cases = run_cases.load_inputs(output, 'standard')['cases']
    if len(cases) != 1 or cases[0]['suite_spec']['nodes'] != nodes or cases[0]['name'] != name:
        raise ValueError('Unexpected replay selection')
    print(f'{group}: {plan}/{suite}/{name}')


if __name__ == '__main__':
    select(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
