#!/usr/bin/env python3
"""Record the effective mapping after the original rank wrapper, then exec the original binary."""
import ctypes as C
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


def memory():
    lib = C.CDLL('libhggc_wrapper.so')
    lib.hggcGetDeviceCount.argtypes = [C.POINTER(C.c_int)]
    lib.hggcSetDevice.argtypes = [C.c_int]
    lib.hggcMemGetInfo.argtypes = [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
    def check(rc):
        if rc:
            raise RuntimeError(f'HGGC query returned status {rc}')
    count = C.c_int()
    check(lib.hggcGetDeviceCount(C.byref(count)))
    mapping = os.environ['HGGC_VISIBLE_DEVICES'].split(',')
    if count.value != len(mapping) or count.value != 4:
        raise ValueError(f'Expected four mapped devices: HGGC reports {count.value}, map={mapping}')
    rows = []
    for ordinal, physical in enumerate(mapping):
        check(lib.hggcSetDevice(ordinal))
        free, total = C.c_size_t(), C.c_size_t()
        check(lib.hggcMemGetInfo(C.byref(free), C.byref(total)))
        if not 0 < free.value <= total.value:
            raise ValueError('Invalid device memory measurement')
        rows.append(dict(ordinal=ordinal, mapped_device=physical, free_bytes=free.value, total_bytes=total.value))
    print(json.dumps(rows))


def launch():
    entry = Path(sys.argv[0]).resolve()
    scratch = entry.parent.parent.resolve()
    # Each group has its own evidence directory, visible on both workers.
    evidence = scratch.parent / 'evidence'
    binary = entry.name
    rank = int(os.environ.get('OMPI_COMM_WORLD_RANK', '0'))
    record = {'host': socket.gethostname(), 'pid': os.getpid(), 'rank': rank,
              'local_rank': os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK'),
              'env': {k: os.environ.get(k) for k in ('NVIDIA_VISIBLE_DEVICES', 'PCCL_LOGICAL_VISIBLE_DEVICES',
                      'HGGC_VISIBLE_DEVICES', 'NCCL_CUMEM_ENABLE', 'PCCL_CUMEM_ENABLE', 'NCCL_P2P_DISABLE',
                      'PCCL_P2P_DISABLE', 'NCCL_IB_ADAPTIVE_ROUTING', 'NCCL_IB_OOO_RQ')}}
    if binary == 'collPcclUnitTest':
        # Exit the measuring process before the original binary allocates any buffers.
        try:
            record['memory'] = json.loads(subprocess.check_output([sys.executable, str(entry), '--snapshot'], timeout=20))
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            record['probe_error'] = str(error)
    elif binary == 'pcclCommAbortTest':
        os.environ.update(PCCL_DEBUG='INFO', PCCL_DEBUG_SUBSYS='INIT,P2P,NET,PROXY,ENV,GRAPH',
                          PCCL_DEBUG_FILE=str(evidence / f'pccl-rank-{rank}-%p.log'))
    else:
        raise ValueError('Unexpected benchmark')
    with (evidence / f'rank-{rank}.json').open('x') as f:
        json.dump(record, f)
    real = scratch / 'build' / 'pccl_build' / 'multi_process' / binary
    os.execv(real, [str(real), *sys.argv[1:]])


if __name__ == '__main__':
    memory() if sys.argv[1:] == ['--snapshot'] else launch()
