# SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the no-pidfd execution path on the allocated Linux worker."""

import os
import signal
from unittest import mock

import run_cases
from test_run_cases import CsvRunnerTests


class DirectChildSmoke(CsvRunnerTests):
    def test_real_cgroup_without_pidfds(self):
        self.assertTrue(self.real_scope, 'test requires kernel containment, not the CPU fixture')
        leaves = []
        create = run_cases._new_local_scope

        def record_scope(runtime):
            leaf = create(runtime)
            leaves.append(leaf)
            return leaf

        with mock.patch.object(run_cases, '_new_local_scope', side_effect=record_scope), \
                mock.patch.object(os, 'pidfd_open', None), mock.patch.object(signal, 'pidfd_send_signal', None):
            rows = self.execute(self.inputs([{'cmd': 'exec sleep 10'}, {'cmd': 'true'}], timeout=1))
        self.assertEqual([r['status'] for r in rows], ['TIMEOUT', 'PASSED'])
        self.assertEqual(rows[0]['error'], 'Case exceeded 1 seconds')
        self.assertEqual(len(set(leaves)), 2)
        self.assertFalse(any(leaf.exists() for leaf in leaves), 'Case cgroups were not removed')
