"""Guard against pending-duration leakage and unsafe resource reservation."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import unittest
from ccf.scheduling.ccf_replay_v3 import ReplayV3
from test_ccf_replay_v3 import machine, task
from ccf.analysis.audit_replay_results import audit_case


class CausalReservationTests(unittest.TestCase):
    def replay(self, tasks, machines, method='ccf_full', **kw):
        return ReplayV3(tasks, machines, [dict(workload='w', duration='10')], method,
                        cabin_policy='comm_guard', queue_policy='historical', **kw)

    def test_pending_duration_does_not_order_historical_queue(self):
        for durations in [(100, 1), (1, 100)]:
            rows = self.replay([task(0, duration=durations[0]), task(1, duration=durations[1])], [machine()]).run()
            self.assertEqual(rows[0]['start_time'], 0)
            self.assertEqual(rows[1]['queue_duration'], 10)

    def test_timeout_uses_frozen_training_budget(self):
        rows = self.replay([task(0, duration=100), task(1, release=1, duration=1)], [machine()]).run()
        self.assertEqual(rows[1]['decision_time'], 21)
        self.assertEqual(rows[1]['reason'], 'queue_timeout')

    def test_reservation_preserves_trusted_node_for_restricted_task(self):
        machines = [machine('m0', trusted=True), machine('m1', trusted=False)]
        tasks = [task(0), task(1, high=True)]
        rows = self.replay(tasks, machines, reserve_scarce=True).run()
        self.assertEqual([r['assigned_machine'] for r in rows], ['m1', 'm0'])
        self.assertEqual([r['start_time'] for r in rows], [0, 0])
        ablated = self.replay(tasks, machines, method='no_reservation', reserve_scarce=True).run()
        self.assertEqual(ablated[1]['start_time'], 10)

    def test_reservation_falls_back_and_does_not_modify_external_baselines(self):
        machines = [machine('m0', trusted=True)]
        rows = self.replay([task(0)], machines, reserve_scarce=True).run()
        self.assertEqual(rows[0]['status'], 'scheduled')
        machines += [machine('m1', trusted=False)]
        for method in ['first_fit', 'greedy_load', 'random']:
            a = self.replay([task(0)], machines, method, reserve_scarce=True).run()
            b = self.replay([task(0)], machines, method, reserve_scarce=False).run()
            self.assertEqual(a[0]['assigned_machine'], b[0]['assigned_machine'])

    def test_candidate_cache_matches_uncached_decisions(self):
        tasks = [task(i, release=i % 4, duration=3+i % 7, high=i % 3 == 0) for i in range(30)]
        machines = [machine('m0', trusted=True), machine('m1', trusted=False)]
        for reserve in (False, True):
            cached = self.replay(tasks, machines, reserve_scarce=reserve)
            plain = self.replay(tasks, machines, reserve_scarce=reserve)
            original = plain.feasible_candidates
            def uncached(t):
                plain.feasible_cache.clear()
                return original(t)
            plain.feasible_candidates = uncached
            self.assertEqual(cached.run(), plain.run())

    def test_resource_time_scales_remaining_work_by_capacity(self):
        host = machine(cpu=10, memory=10, gpu=10)
        values = {}
        for signal in ('legacy', 'resource_time'):
            replay = self.replay([task(0)], [host], behavior_signal=signal)
            request = task(0)
            replay.start(request, host, replay.parts(request, host, 0), 0)
            values[signal] = replay.parts(task(1), host, 0)['behavior']
        self.assertAlmostEqual(values['legacy'], .3)
        self.assertAlmostEqual(values['resource_time'], .05 + .5 / 11)

    def test_behavior_ablation_is_invariant_to_signal(self):
        tasks = [task(i, release=i, duration=10+i) for i in range(10)]
        hosts = [machine('m0'), machine('m1')]
        rows = [self.replay(tasks, hosts, 'no_behavior', behavior_signal=s).run()
                for s in ('legacy', 'resource_time')]
        fields = ('status', 'assigned_machine', 'start_time', 'finish_time', 'decision_time')
        self.assertEqual([[tuple(r.get(k) for k in fields) for r in a] for a in rows][0],
                         [[tuple(r.get(k) for k in fields) for r in a] for a in rows][1])

    def test_cpu_task_avoids_gpu_when_possible(self):
        a, b = machine('m0'), machine('m1')
        b['gpu'] = 0
        request = task(0); request['gpu'] = 0
        row = self.replay([request], [a, b], reserve_scarce=True).run()[0]
        self.assertEqual(row['assigned_machine'], 'm1')


if __name__ == '__main__':
    unittest.main()
