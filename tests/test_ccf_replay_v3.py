"""Regression and property tests for the v3 communication model.

Run with:  python3 -m unittest discover -s paper_v2/code -p test_ccf_replay_v3.py -v

The decisive test is the zero-communication control: with --comm-bytes 0 the v3
engine must reproduce the archived v2 behaviour exactly, so that every v3
number can be read as "v2 plus an explicitly labeled communication model".
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import unittest

from ccf.scheduling import ccf_replay_v2 as v2
from ccf.scheduling.ccf_replay_v3 import ReplayV3, evaluate_v3


def machine(mid="m0", cpu=1.0, cabin="c0", trusted=True, memory=1.0, gpu=1.0):
    return dict(machine_id=mid, cpu=cpu, memory=memory, gpu=gpu,
                gpu_type="T4", cabin=cabin, trusted=trusted)


def task(index, release=0.0, duration=10.0, high=False, job="j", cpu=1.0):
    return dict(index=index, worker_name=f"t{index}", job_name=job, task_name="task",
                workload="w", release=release, duration=duration, cpu=cpu,
                memory=1.0, gpu=1.0, gpu_type="T4", high_security=high)


DECISION_FIELDS = ("status", "assigned_machine", "assigned_cabin", "start_time",
                   "finish_time", "canonical_objective_total", "reason")


class ZeroCommunicationControlTests(unittest.TestCase):
    def test_control_reproduces_v2_decisions_exactly(self):
        machines = [machine("m0", cpu=2.0, cabin="a"), machine("m1", cpu=1.0, cabin="b"),
                    machine("m2", cpu=1.0, cabin="b")]
        tasks = [task(0, release=0.0, duration=5.0), task(1, release=1.0, duration=3.0, job="j2"),
                 task(2, release=2.0, duration=4.0, job="j2"), task(3, release=9.0, duration=2.0, high=True)]
        for method in ("ccf_full", "no_graph", "no_behavior", "no_cabin", "first_fit"):
            for policy in v2.CABIN_POLICIES:
                base = v2.Replay(tasks, machines, [], method, cabin_policy=policy).run()
                control = ReplayV3(tasks, machines, [], method, cabin_policy=policy,
                                   comm_bytes=0.0, comm_weight=0.0).run()
                self.assertEqual(len(base), len(control))
                for a, b in zip(base, control):
                    for field in DECISION_FIELDS:
                        self.assertEqual(a.get(field), b.get(field),
                                         f"{method}/{policy} differs on {field}")


class CommunicationModelTests(unittest.TestCase):
    def test_forecast_guard_bounds_behavior_before_communication(self):
        machines = [machine("a", cabin="home"), machine("b", cabin="other")]
        request = task(0)
        replay = ReplayV3([request], machines, [], "ccf_full", queue_policy="historical",
                          placement_policy="forecast_guard", cabin_policy="comm_guard",
                          comm_bytes=1e9, guard_margin=0.1)
        replay.job_cabins[request["job_name"]]["home"] = 1
        parts = dict(graph=0, behavior=0, cabin=0, privacy=0, fragmentation=0, comm=0)
        scored = [(m, dict(parts)) for m in machines]
        scored[0][1]["behavior"] = 0.04
        self.assertEqual(replay.choose_forecast_guard(request, scored)[0]["machine_id"], "a")
        scored[0][1]["behavior"] = 0.2
        self.assertEqual(replay.choose_forecast_guard(request, scored)[0]["machine_id"], "b")
        with self.assertRaises(ValueError):
            ReplayV3([request], machines, [], "ccf_full", placement_policy="forecast_guard")

    def test_adaptive_guard_tightens_under_secure_backlog_without_future_duration(self):
        machines = [machine("a", cabin="home"), machine("b", cabin="other")]
        request = task(0)
        replay = ReplayV3([request], machines, [], "ccf_full", queue_policy="historical",
                          placement_policy="adaptive_guard", cabin_policy="comm_guard",
                          comm_bytes=1e9, guard_margin=0.1)
        replay.job_cabins[request["job_name"]]["home"] = 1
        replay.used["a"] = [0.04, 0, 0]
        parts = dict(graph=0, behavior=0, cabin=0, privacy=0, fragmentation=0, comm=0)
        scored = [(m, dict(parts)) for m in machines]
        self.assertEqual(replay.choose_balanced_guard(request, scored)[0]["machine_id"], "a")
        replay.pending_view = {i: task(i, high=True) for i in range(1, 11)}
        self.assertEqual(replay.choose_balanced_guard(request, scored)[0]["machine_id"], "b")
        for waiting in replay.pending_view.values():
            waiting["duration"] = 1000000
        self.assertEqual(replay.choose_balanced_guard(request, scored)[0]["machine_id"], "b")

    def test_balanced_guard_bounds_load_before_communication(self):
        machines = [machine("a", cabin="home"), machine("b", cabin="other")]
        request = task(0)
        replay = ReplayV3([request], machines, [], "ccf_full", queue_policy="historical",
                          placement_policy="balanced_guard", cabin_policy="comm_guard",
                          comm_bytes=1e9, guard_margin=0.1)
        replay.job_cabins[request["job_name"]]["home"] = 1
        parts = dict(graph=0, behavior=0, cabin=0, privacy=0, fragmentation=0, comm=0)
        scored = [(m, dict(parts)) for m in machines]
        replay.used["a"] = [0.04, 0, 0]
        self.assertEqual(replay.choose_balanced_guard(request, scored)[0]["machine_id"], "a")
        replay.used["a"] = [0.2, 0, 0]
        self.assertEqual(replay.choose_balanced_guard(request, scored)[0]["machine_id"], "b")

    def test_queue_pressure_uses_only_current_secure_backlog(self):
        machines = [machine("a", trusted=True), machine("b", trusted=False)]
        request = task(0, cpu=0.5)
        request.update(memory=0.5, gpu=0.5)
        waiting = task(1, high=True, duration=5)
        replay = ReplayV3([request, waiting], machines, [], "ccf_full", queue_policy="historical",
                          placement_policy="queue_pressure", cabin_policy="comm_guard", guard_margin=0)
        parts = dict(graph=0, behavior=0, cabin=0, privacy=0, fragmentation=0, comm=0)
        scored = [(m, dict(parts)) for m in machines]
        replay.pending_view = {request["index"]: request}
        self.assertEqual(replay.choose_queue_pressure(request, scored)[0]["machine_id"], "a")
        replay.pending_view[waiting["index"]] = waiting
        self.assertEqual(replay.choose_queue_pressure(request, scored)[0]["machine_id"], "b")
        waiting["duration"] = 1000000
        self.assertEqual(replay.choose_queue_pressure(request, scored)[0]["machine_id"], "b")
        with self.assertRaises(ValueError):
            ReplayV3([request], machines, [], "ccf_full", placement_policy="queue_pressure")

    def test_comm_cost_zero_without_prior_instances(self):
        replay = ReplayV3([task(0)], [machine()], [], "ccf_full", comm_bytes=1e9)
        self.assertEqual(replay.comm_cost(task(0), replay.machines[0]), 0.0)

    def test_comm_cost_penalises_cross_cabin_only(self):
        replay = ReplayV3([task(0)], [machine("m0", cabin="a"), machine("m1", cabin="b")],
                          [], "ccf_full", comm_bytes=1e9, intra_bps=1e9, inter_bps=1e8)
        replay.job_cabins["j"]["a"] = 3
        same = replay.comm_cost(task(0), replay.machines[0])
        cross = replay.comm_cost(task(0), replay.machines[1])
        self.assertEqual(same, 0.0)
        self.assertGreater(cross, 0.0)
        # cross_penalty = 1 - inter/intra = 0.9, and all prior instances are cross
        self.assertAlmostEqual(cross, 0.9, places=9)

    def test_comm_cost_is_zero_when_bytes_zero(self):
        replay = ReplayV3([task(0)], [machine("m0", cabin="a"), machine("m1", cabin="b")],
                          [], "ccf_full", comm_bytes=0.0)
        replay.job_cabins["j"]["a"] = 3
        self.assertEqual(replay.comm_cost(task(0), replay.machines[1]), 0.0)

    def test_no_cabin_ablation_disables_the_comm_preference(self):
        replay = ReplayV3([task(0)], [machine("m0", cabin="a"), machine("m1", cabin="b")],
                          [], "no_cabin", comm_bytes=1e9, comm_weight=0.5)
        replay.job_cabins["j"]["a"] = 3
        self.assertEqual(replay.comm_cost(task(0), replay.machines[1]), 0.0)

    def test_invalid_bandwidths_are_rejected(self):
        with self.assertRaises(ValueError):
            ReplayV3([task(0)], [machine()], [], "ccf_full", intra_bps=1e8, inter_bps=1e9)
        with self.assertRaises(ValueError):
            ReplayV3([task(0)], [machine()], [], "ccf_full", comm_bytes=-1.0)
        with self.assertRaises(ValueError):
            ReplayV3([task(0)], [machine()], [], "ccf_full", comm_weight=-0.1)

    def test_pairwise_accounting_agrees_with_decision_side_counter(self):
        machines = [machine("m0", cpu=4.0, cabin="a"), machine("m1", cpu=1.0, cabin="b")]
        tasks = [task(0, duration=5.0), task(1, duration=3.0), task(2, duration=4.0, job="j2")]
        replay = ReplayV3(tasks, machines, [], "ccf_full", comm_bytes=1e9,
                          intra_bps=1e9, inter_bps=1e8, comm_weight=0.2)
        rows = replay.run()
        metrics = evaluate_v3(rows, machines, 1.0, comm_bytes=1e9, intra_bps=1e9, inter_bps=1e8)
        self.assertAlmostEqual(replay.comm_seconds, metrics["comm_seconds_total"], places=6)
        self.assertEqual(metrics["cross_cabin_pairs"] + metrics["same_cabin_pairs"],
                         metrics["same_job_pairs"])

    def test_zero_control_disables_comm_fields(self):
        machines = [machine("m0", cabin="a"), machine("m1", cabin="b")]
        tasks = [task(0, duration=5.0), task(1, duration=3.0)]
        rows = ReplayV3(tasks, machines, [], "ccf_full", comm_bytes=0.0).run()
        metrics = evaluate_v3(rows, machines, 1.0, comm_bytes=0.0)
        self.assertFalse(metrics["comm_model"]["enabled"])
        self.assertIsNone(metrics["comm_seconds_total"])

    def test_comm_weight_zero_keeps_v2_objective(self):
        machines = [machine("m0", cpu=4.0, cabin="a"), machine("m1", cpu=1.0, cabin="b")]
        tasks = [task(0, duration=5.0), task(1, duration=3.0)]
        base = v2.Replay(tasks, machines, [], "ccf_full").run()
        same = ReplayV3(tasks, machines, [], "ccf_full", comm_bytes=1e9, comm_weight=0.0).run()
        for a, b in zip(base, same):
            self.assertEqual(a["assigned_machine"], b["assigned_machine"])
            self.assertEqual(a["canonical_objective_total"], b["canonical_objective_total"])


if __name__ == "__main__":
    unittest.main()
