
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import unittest

import numpy as np

from ccf.models.behavior_models import MODELS, make_model
from ccf.models.behavior_evaluation import evaluate_suite
from ccf.scheduling.ccf_replay_v3 import ReplayV3
from ccf.models.evaluate_behavior_models import validate_windows
from test_ccf_replay_v3 import machine, task


class BehaviorModelComparisonTests(unittest.TestCase):
    def setUp(self):
        self.training = [dict(task(i, duration=d), workload=w, completed_at=-1)
                         for i, (w, d) in enumerate([('a', 10), ('a', 20), ('b', 100), ('b', 200)])]

    def test_workload_baseline_and_unseen_fallback(self):
        model = make_model('median', self.training)
        self.assertEqual(model.predict(dict(workload='a')), 15)
        self.assertEqual(model.predict(dict(workload='b')), 150)
        self.assertEqual(model.predict(dict(workload='unknown')), 60)
        self.assertEqual(make_model('global_median', self.training).predict(dict(workload='a')), 60)

    def test_all_models_ignore_evaluation_labels_and_host_metadata(self):
        sample = dict(self.training[0], cpu=2)
        other = dict(sample, duration=999999, completed_at=99999, machine_id='future', gpu_type='future')
        for name in MODELS:
            with self.subTest(model=name):
                model = make_model(name, self.training)
                self.assertEqual(model.predict(sample), model.predict(other))
                self.assertTrue(np.isfinite(model.predict(dict(sample, workload='unseen'))))

    def test_frozen_median_does_not_update_but_online_updates_after_completion(self):
        current = [dict(task(0, duration=100), workload='a')]
        frozen = ReplayV3(current, [machine()], self.training, 'ccf_full', behavior_update='frozen')
        online = ReplayV3(current, [machine()], self.training, 'ccf_full', behavior_update='online')
        frozen.run()
        online.run()
        self.assertEqual(frozen.estimate['a'], 15)
        self.assertEqual(online.estimate['a'], 32)
        with self.assertRaises(ValueError):
            ReplayV3(current, [machine()], self.training, 'ccf_full', behavior_model='gnn', behavior_update='online')

    def test_suite_reports_workload_pairing_and_graph_ablation(self):
        rows = [dict(task(i, duration=d), workload=w)
                for i, (w, d) in enumerate([('a', 15), ('b', 150)])]
        report = evaluate_suite(self.training, [('w0', rows), ('w1', rows)])
        self.assertEqual(report['models']['median']['windows'][0]['mae'], 0)
        self.assertEqual(report['paired_deltas_vs_workload_median']['gnn']['mae']['n'], 2)
        self.assertEqual(report['models']['graph_zero']['diagnostics']['propagation_hops'], 0)
        self.assertEqual(report['models']['gnn']['diagnostics']['propagation_hops'], 2)
        self.assertEqual(set(report['models']['gnn']['windows'][0]['by_workload']), {'a', 'b'})

    def test_offline_scoring_rejects_time_overlap_and_duplicate_tasks(self):
        valid = [dict(task(10), trace_release=0)]
        validate_windows(self.training, [('w0', valid)])
        for windows in [[('w0', [dict(valid[0], trace_release=-1)])],
                        [('w0', valid), ('w1', valid)],
                        [('w0', [dict(valid[0], worker_name=self.training[0]['worker_name'])])]]:
            with self.assertRaises(ValueError):
                validate_windows(self.training, windows)

    def test_current_v3_external_baselines_share_capacity_and_privacy(self):
        machines = [machine('untrusted', trusted=False), machine('trusted', trusted=True)]
        tasks = [task(i, release=i/10, duration=2, high=True) for i in range(6)]
        for method in ('ccf_full', 'first_fit', 'greedy_load', 'random'):
            for model in ('median', 'gnn', 'ridge'):
                with self.subTest(method=method, model=model):
                    replay = ReplayV3(tasks, machines, self.training, method, seed=7,
                                      cabin_policy='comm_guard', comm_bytes=1e9,
                                      behavior_model=model, behavior_update='frozen')
                    rows = replay.run()
                    scheduled = [r for r in rows if r['status'] == 'scheduled']
                    self.assertEqual(len(rows), len(tasks))
                    self.assertTrue(all(r['assigned_machine'] == 'trusted' for r in scheduled))
                    for left, right in zip(scheduled, scheduled[1:]):
                        self.assertLessEqual(left['finish_time'], right['start_time'])
                    self.assertTrue(all(abs(v) < 1e-8 for used in replay.used.values() for v in used))
