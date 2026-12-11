
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import unittest
import random

from ccf.analysis.audit_fused_scheduler import audit
from ccf.scheduling.fused_scheduler import FusedReplay, Model


def machine(mid, trusted, cabin="a", cpu=1, memory=1):
    return dict(machine_id=mid, cabin=cabin, trusted=trusted, cpu=cpu, memory=memory, gpu=0)


def task(name, release=0, duration=2, high=False, job=None):
    return dict(worker_name=name, job_name=job or name, workload="w", release=release,
                duration=duration, high_security=high, cpu=1, memory=1, gpu=0)


def model(**kwargs):
    values = dict(max_wait=10, tee_time_factor=2, tee_memory_extra=0,
                  intra_pair_time=0, inter_pair_time=0, shared_time_scale=10)
    return Model(**(values | kwargs))


class FusedReplayTests(unittest.TestCase):
    def test_progress_callback_does_not_change_results(self):
        for policy in ("secure_load", "ours"):
            kwargs = dict(tasks=[task("a"), task("b", release=1, high=True)],
                          machines=[machine("m", True)],
                          training=[dict(workload="w", duration=2)], model=model(), policy=policy)
            samples = []
            actual = FusedReplay(**kwargs).run(progress=lambda *values: samples.append(values))
            self.assertEqual(actual, FusedReplay(**kwargs).run())
            self.assertTrue(samples)
            self.assertEqual(samples[-1][1], 2)

    def replay(self, tasks, machines, **kwargs):
        return FusedReplay(tasks, machines, [dict(workload="w", duration=2)],
                           kwargs.pop("model", model()), **kwargs).run()

    def test_tee_time_and_memory_affect_execution_and_capacity(self):
        rows = self.replay([task("s", high=True)], [machine("m", True, memory=2)],
                           model=model(tee_memory_extra=0.5))
        self.assertEqual(rows[0]["finish_time"], 4)
        self.assertEqual(rows[0]["effective_memory"], 1.5)
        rows = self.replay([task("s", high=True)], [machine("m", True)],
                           model=model(tee_memory_extra=0.5, max_wait=0))
        self.assertEqual(rows[0]["status"], "rejected")

    def test_communication_delays_release(self):
        tasks = [task("a", job="j"), task("b", release=2, job="j"), task("c", release=4)]
        rows = self.replay(tasks, [machine("m", True)], model=model(intra_pair_time=3))
        rows = {r["worker_name"]: r for r in rows}
        self.assertEqual(rows["b"]["finish_time"], 7)
        self.assertEqual(rows["c"]["start_time"], 7)

    def test_shared_policies_and_security(self):
        machines = [machine("m", True)]
        self.assertEqual(self.replay([task("a")], machines, policy="isolated", model=model(max_wait=0))[0]["status"], "rejected")
        self.assertEqual(self.replay([task("a")], machines, policy="direct")[0]["status"], "scheduled")
        self.assertEqual(self.replay([task("a", high=True)], [machine("m", False)], model=model(max_wait=0))[0]["status"], "rejected")

    def test_pending_sensitive_task_protects_trusted_resource(self):
        machines = [machine("m", True)]
        tasks = [task("a"), task("b", high=True)]
        dynamic = {r["worker_name"]: r for r in self.replay(tasks, machines)}
        direct = {r["worker_name"]: r for r in self.replay(tasks, machines, policy="direct")}
        self.assertEqual(dynamic["b"]["start_time"], 0)
        self.assertEqual(direct["a"]["start_time"], 0)
        self.assertGreater(direct["b"]["start_time"], 0)

    def test_graph_two_hop_prevents_destroying_unique_secure_edge(self):
        machines = [machine("a", True), machine("b", False)]
        tasks = [task("a"), task("b", high=True)]
        control = {r["worker_name"]: r for r in self.replay(
            tasks, machines, policy="direct", model=model(cabin_weight=0))}
        with_graph = {r["worker_name"]: r for r in self.replay(
            tasks, machines, policy="direct", model=model(graph_weight=1.0, cabin_weight=0))}
        self.assertEqual(control["a"]["assigned_machine"], "a")
        self.assertEqual(with_graph["a"]["assigned_machine"], "b")
        self.assertEqual(with_graph["b"]["start_time"], 0)
        self.assertGreater(control["b"]["start_time"], 0)

    def test_future_duration_does_not_change_initial_placement(self):
        machines = [machine("a", True), machine("b", False)]
        choices = []
        for duration in (1, 10000):
            rows = self.replay([task("a", duration=duration)], machines)
            choices.append(rows[0]["assigned_machine"])
        self.assertEqual(choices[0], choices[1])

    def test_behavior_prediction_changes_risk_but_not_true_completion(self):
        short_training = [dict(workload="w", duration=1)]
        long_training = [dict(workload="w", duration=100)]
        tasks = [task("a", duration=7)]
        short = FusedReplay(tasks, [machine("m", True)], short_training, model()).run()[0]
        long = FusedReplay(tasks, [machine("m", True)], long_training, model()).run()[0]
        self.assertNotEqual(short["behavior_predicted_duration"], long["behavior_predicted_duration"])
        self.assertEqual(short["finish_time"], long["finish_time"])

    def test_behavior_upper_estimate_is_historical_and_has_global_fallback(self):
        training = [dict(workload="w", duration=n) for n in (1, 2, 3, 100)]
        engine = FusedReplay([task("a", duration=999)], [machine("m", True)], training, model())
        self.assertEqual(engine._estimate(task("a")), 2.5)
        self.assertEqual(engine._upper_estimate(task("a")), 100)
        self.assertEqual(engine._upper_estimate(dict(task("b"), workload="unseen")), 100)

    def test_shared_risk_reflects_sensitive_waiting_age(self):
        machines = [machine("m", True, cpu=4, memory=4)]
        ordinary, sensitive = task("a"), task("s", high=True)
        engine = FusedReplay([ordinary, sensitive], machines,
                             [dict(workload="w", duration=2)], model(), policy="ours")
        young = engine._choose(ordinary, [sensitive], 0, reserve=(0, 0, 0),
                               has_secure_waiting=True)[2]["share_risk"]
        old = engine._choose(ordinary, [sensitive], 10, reserve=(0, 0, 0),
                             has_secure_waiting=True)[2]["share_risk"]
        self.assertGreater(old, young)

    def test_waiting_security_reservation_uses_each_tasks_own_demand(self):
        machines = [machine("a", True, cpu=3, memory=3)]
        tasks = [dict(task("a", high=True), cpu=4),
                 dict(task("b"), cpu=1), dict(task("c", high=True), cpu=1)]
        rows = self.replay(tasks, machines, policy="ours")
        self.assertEqual(len(rows), 3)
        self.assertEqual({r["worker_name"] for r in rows}, {"a", "b", "c"})

    def test_streaming_baselines_match_reference_on_varied_cases(self):
        rng = random.Random(20261106)
        machines = [machine("a", True, cabin="x", cpu=2, memory=2),
                    machine("b", False, cabin="y", cpu=2, memory=2)]
        for trial in range(30):
            tasks = [task(f"t{i:02}", release=rng.randrange(5), duration=rng.randrange(1, 7),
                          high=bool(rng.randrange(2)), job=f"j{rng.randrange(3)}")
                     for i in range(8)]
            for policy in FusedReplay.STREAMING_BASELINES:
                with self.subTest(trial=trial, policy=policy):
                    kwargs = dict(tasks=tasks, machines=machines,
                                  training=[dict(workload="w", duration=2)],
                                  model=model(max_wait=3, intra_pair_time=0.1, inter_pair_time=1),
                                  policy=policy, policy_seed=23)
                    fast = FusedReplay(**kwargs).run()
                    reference = FusedReplay(**kwargs)._run_event_replay()
                    self.assertEqual(fast, reference)

    def test_ours_fast_competition_edges_match_full_candidate_reference(self):
        rng = random.Random(42)
        machines = [machine("a", True, cabin="x", cpu=2, memory=2),
                    machine("b", False, cabin="y", cpu=2, memory=2)]
        for trial in range(20):
            tasks = [task(f"t{i:02}", release=rng.randrange(4), duration=rng.randrange(1, 6),
                          high=bool(rng.randrange(2)), job=f"j{rng.randrange(3)}")
                     for i in range(8)]
            kwargs = dict(tasks=tasks, machines=machines,
                          training=[dict(workload="w", duration=2)],
                          model=model(graph_weight=1, max_wait=3), policy="ours")
            actual = FusedReplay(**kwargs).run()
            reference = FusedReplay(**kwargs)
            reference.graph.feasible_edges = reference.graph.candidate_edges
            self.assertEqual(actual, reference.run(), f"trial={trial}")

    def test_component_switches_are_recorded_in_candidate_decision(self):
        rows = self.replay([task("a")], [machine("m", True)],
                           model=model(graph_weight=1, behavior_weight=0, cabin_weight=0))
        self.assertIn("cabin_pressure", rows[0])
        self.assertIn("graph_opportunity_loss", rows[0])

    def test_paper_baseline_names_are_supported(self):
        machines = [machine("a", True), machine("b", False)]
        names = ("secure_load", "secure_locality", "secure_static_reserve",
                 "secure_isolated", "secure_first_fit", "secure_random_fit", "ours")
        for name in names:
            with self.subTest(name=name):
                rows = self.replay([task("a")], machines, policy=name)
                self.assertEqual(rows[0]["status"], "scheduled")

    def test_secure_first_fit_uses_fixed_machine_order(self):
        machines = [machine("a", True, cpu=2), machine("b", True, cpu=1)]
        rows = self.replay([task("a")], machines, policy="secure_first_fit")
        self.assertEqual(rows[0]["assigned_machine"], "a")

    def test_secure_random_fit_is_reproducible_with_policy_seed(self):
        machines = [machine("a", True), machine("b", True)]
        first = self.replay([task("a"), task("b", release=3)], machines,
                            policy="secure_random_fit", policy_seed=17)
        second = self.replay([task("a"), task("b", release=3)], machines,
                             policy="secure_random_fit", policy_seed=17)
        self.assertEqual([r["assigned_machine"] for r in first],
                         [r["assigned_machine"] for r in second])

    def test_streaming_baselines_match_reference_event_replay(self):
        machines = [machine("a", True, cabin="x", cpu=2),
                    machine("b", True, cabin="y", cpu=2),
                    machine("c", False, cabin="z", cpu=2)]
        tasks = [task("t0", duration=3), task("t1", release=0, high=True),
                 task("t2", release=1), task("t3", release=2, duration=1),
                 task("t4", release=9, high=True)]
        for policy in FusedReplay.STREAMING_BASELINES:
            with self.subTest(policy=policy):
                fast = FusedReplay(tasks, machines, [dict(workload="w", duration=2)],
                                   model(), policy=policy, policy_seed=23).run()
                reference_engine = FusedReplay(tasks, machines,
                                               [dict(workload="w", duration=2)],
                                               model(), policy=policy, policy_seed=23)
                reference = reference_engine._run_event_replay()
                self.assertEqual(fast, reference)

    def test_secure_isolated_does_not_share_trusted_capacity(self):
        machines = [machine("a", True)]
        rows = self.replay([task("a")], machines, policy="secure_isolated", model=model(max_wait=0))
        self.assertEqual(rows[0]["status"], "rejected")

    def test_secure_locality_prefers_existing_job_cabin_before_load(self):
        machines = [machine("a", True, cabin="home", cpu=2, memory=2),
                    machine("b", True, cabin="other", cpu=2, memory=2)]
        tasks = [task("first", job="j"), task("second", release=1, job="j")]
        rows = self.replay(tasks, machines, policy="secure_locality")
        self.assertEqual(rows[0]["assigned_machine"], rows[1]["assigned_machine"])

    def test_graph_lifecycle_is_synced_with_replay(self):
        tasks = [task("a", duration=2), task("b", release=1, duration=2)]
        engine = FusedReplay(tasks, [machine("m", True)], [dict(workload="w", duration=2)], model())
        self.assertEqual(engine.graph.snapshot()["tasks"], [])
        engine.run()
        snapshot = engine.graph.snapshot()
        self.assertEqual([t["status"] for t in snapshot["tasks"]], ["completed", "completed"])
        self.assertEqual(engine.graph.active_job_cabins, {})
        self.assertTrue(all("duration" not in t for t in snapshot["tasks"]))

    def test_future_tasks_do_not_enter_graph_before_arrival(self):
        tasks = [task("a", duration=2), task("b", release=10, duration=2)]
        engine = FusedReplay(tasks, [machine("m", True)], [dict(workload="w", duration=2)], model())
        original = engine.graph.observe_arrival
        arrivals = []

        def observe(item):
            original(item)
            arrivals.append([node["worker_name"] for node in engine.graph.snapshot()["tasks"]])

        engine.graph.observe_arrival = observe
        engine.run()
        self.assertEqual(arrivals, [["a"], ["a", "b"]])

    def test_initial_background_delays_start(self):
        background = [dict(machine_id="m", cpu=1, memory=1, gpu=0, finish=3)]
        tasks, machines, config = [task("a")], [machine("m", True)], model()
        rows = self.replay(tasks, machines, background=background, model=config)
        self.assertEqual(rows[0]["start_time"], 3)
        self.assertEqual(audit(tasks, machines, rows, config, background)["all"]["rejected"], 0)

    def test_expiry_is_fixed_and_completion_at_expiry_can_start(self):
        background = [dict(machine_id="m", cpu=1, memory=1, gpu=0, finish=3)]
        rows = self.replay([task("a")], [machine("m", True)], background=background,
                           model=model(max_wait=3))
        self.assertEqual(rows[0]["status"], "scheduled")
        self.assertEqual(rows[0]["start_time"], 3)

    def test_independent_audit_detects_changed_results(self):
        tasks = [task("a", job="j"), task("b", release=2, job="j")]
        machines = [machine("m", True)]
        config = model(intra_pair_time=3)
        rows = self.replay(tasks, machines, model=config)
        self.assertEqual(audit(tasks, machines, rows, config)["all"]["rejected"], 0)
        rows[1]["communication_time"] = 0
        with self.assertRaises(ValueError):
            audit(tasks, machines, rows, config)

    def test_pressure_summary_counts_time_weighted_utilization(self):
        tasks = [task("a", duration=2), task("b", release=4, duration=2)]
        machines = [machine("m", True)]
        config = model()
        rows = self.replay(tasks, machines, model=config)
        pressure = audit(tasks, machines, rows, config)["pressure_observation"]
        self.assertEqual(pressure["horizon"], 6)
        self.assertAlmostEqual(pressure["mean_utilization"]["cpu"], 2 / 3)
        self.assertAlmostEqual(pressure["fraction_time_at_least_90_percent"]["cpu"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
