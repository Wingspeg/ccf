
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import copy
import unittest

from ccf.analysis.audit_replay_results import audit_case
from ccf.scheduling.ccf_replay_v3 import ReplayV3, evaluate_v3
from test_ccf_replay_v3 import machine, task


class ResultAuditTests(unittest.TestCase):
    def fixture(self, comm_bytes):
        tasks = [task(0, duration=1), task(1, duration=1)]
        machines = [machine()]
        replay = ReplayV3(tasks, machines, [], 'first_fit', comm_bytes=comm_bytes)
        rows = replay.run()
        metrics = evaluate_v3(rows, machines, .1, comm_bytes=comm_bytes)
        metrics.update(method='first_fit', deadline_factor=1, max_wait_factor=2)
        text_rows = [{k: str(v) if v is not None else '' for k, v in row.items()} for row in rows]
        return text_rows, tasks, machines, metrics

    def test_independent_audit_accepts_zero_and_nonzero_communication(self):
        for size in (0, 1e9):
            with self.subTest(bytes=size):
                self.assertEqual(audit_case(*self.fixture(size)), [])

    def test_recomputed_metrics_reject_plausible_but_wrong_sla(self):
        rows, tasks, machines, metrics = self.fixture(1e9)
        metrics['sla_failure_rate'] = 0
        self.assertIn('metric mismatch: sla_failure_rate', audit_case(rows, tasks, machines, metrics))

    def test_resource_sweep_detects_overlapping_intervals(self):
        rows, tasks, machines, metrics = self.fixture(1e9)
        rows[1]['start_time'] = '0'
        rows[1]['finish_time'] = '1'
        self.assertTrue(any('interval capacity violated' in e for e in audit_case(rows, tasks, machines, metrics)))

    def test_identity_and_privacy_changes_are_detected(self):
        rows, tasks, machines, metrics = self.fixture(1e9)
        changed = copy.deepcopy(rows)
        changed[0]['worker_name'] = 'other'
        self.assertIn('input/output identity set', audit_case(changed, tasks, machines, metrics))
        rows[0]['trusted'] = 'False'
        self.assertTrue(any('trust label mismatch' in e for e in audit_case(rows, tasks, machines, metrics)))
