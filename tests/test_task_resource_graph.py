
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import unittest
import random

from ccf.scheduling.task_resource_graph import TaskResourceGraph


def machine(mid, cabin, trusted, cpu=4):
    return dict(machine_id=mid, cabin=cabin, trusted=trusted,
                cpu=cpu, memory=4, gpu=1)


def task(high=False, job="j"):
    return dict(high_security=high, job_name=job, cpu=2, memory=2, gpu=1)


def arrival(tid, job="j", high=False, release=0):
    return dict(task(high, job), worker_name=tid, release=release, duration=999)


class TaskResourceGraphTests(unittest.TestCase):
    def test_gpu_type_uses_only_explicit_request(self):
        graph = TaskResourceGraph([
            dict(machine("a", "x", True), gpu_type="T4"),
            dict(machine("b", "y", True), gpu_type="V100"),
        ])
        self.assertEqual([e["machine_id"] for e in graph.candidate_edges(
            dict(task(), requested_gpu_type="T4"), {})], ["a"])
        self.assertEqual(len(graph.candidate_edges(dict(task(), gpu_type="V100"), {})), 2)
        self.assertEqual(graph.candidate_edges(dict(task(), requested_gpu_type="P100"), {}), [])

    def setUp(self):
        self.graph = TaskResourceGraph([machine("a", "x", True),
                                        machine("b", "y", False)])

    def test_security_and_current_capacity_filter_edges(self):
        self.assertEqual([e["machine_id"] for e in self.graph.candidate_edges(task(True), {})], ["a"])
        self.assertEqual([e["machine_id"] for e in self.graph.candidate_edges(task(), {"a": [3, 0, 0]})], ["b"])
        self.assertEqual(len(self.graph.candidate_edges(task(), {})), 2)

    def test_vectorized_feasibility_matches_candidate_edges(self):
        graph = TaskResourceGraph([dict(machine("a", "x", True), gpu_type="T4"),
                                   dict(machine("b", "y", False), gpu_type="V100")])
        rng = random.Random(31)
        for _ in range(100):
            item = dict(task(high=bool(rng.randrange(2))),
                        cpu=rng.randrange(5), memory=rng.randrange(5), gpu=rng.randrange(2),
                        requested_gpu_type=rng.choice(["", "T4", "V100", "P100"]))
            used = {mid: [rng.randrange(5), rng.randrange(5), rng.randrange(2)]
                    for mid in ("a", "b")}
            expected = [edge["machine_id"] for edge in graph.candidate_edges(item, used)]
            actual = [edge["machine_id"] for edge in graph.feasible_edges(item, used)]
            self.assertEqual(actual, expected)

    def test_candidate_features_reflect_feasibility_not_cabin_totals(self):
        graph = TaskResourceGraph([machine("a", "x", True), machine("b", "x", True),
                                   machine("c", "y", False)])
        edges = graph.candidate_edges(task(high=True), {"a": [1, 0, 0], "b": [3, 0, 0]})
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["machine_id"], "a")
        self.assertEqual(edges[0]["cabin_feasible_machine_count"], 1)
        self.assertEqual(edges[0]["projected_bottleneck_load"], 1.0)

    def test_cabin_state_exposes_trusted_and_total_pressure(self):
        graph = TaskResourceGraph([machine("a", "x", True), machine("b", "x", False),
                                   machine("c", "y", True)])
        state = graph.cabin_state({"a": [2, 0, 0], "b": [1, 0, 0], "c": [0, 0, 0]})
        self.assertAlmostEqual(state["x"]["cabin_projected_load"], 3 / 8)
        self.assertAlmostEqual(state["x"]["cabin_trusted_projected_load"], 2 / 4)
        self.assertAlmostEqual(state["x"]["cabin_trusted_free_fraction"], 0.5)

    def test_two_hop_impact_prices_loss_of_scarce_edges(self):
        graph = TaskResourceGraph([machine("a", "x", True), machine("b", "y", False)])
        current = task()
        sensitive = task(high=True)
        before = graph.snapshot()
        loss = graph.opportunity_loss(current, [sensitive], {})
        self.assertEqual(loss["loss"], {"a": 1.0, "b": 0.0})
        self.assertEqual(loss["waiting_with_edges"], 1)
        self.assertEqual(loss["affected_tasks"], {"a": 1, "b": 0})
        self.assertEqual(graph.snapshot(), before)

    def test_two_hop_ignores_infeasible_neighbors_and_future_duration(self):
        graph = TaskResourceGraph([machine("a", "x", True), machine("b", "y", False)])
        impossible = dict(task(), cpu=100)
        secure = dict(task(high=True), duration=1)
        first = graph.opportunity_loss(task(), [secure, impossible], {})
        secure["duration"] = 1000000
        self.assertEqual(graph.opportunity_loss(task(), [secure, impossible], {}), first)
        self.assertEqual(graph.opportunity_loss(task(), [impossible], {})["loss"], {"a": 0.0, "b": 0.0})

    def test_two_hop_counts_edges_not_just_competing_tasks(self):
        graph = TaskResourceGraph([machine("a", "x", True), machine("b", "y", True)])
        self.assertEqual(graph.opportunity_loss(task(), [task()], {})["loss"], {"a": 0.5, "b": 0.5})
        small = dict(task(), cpu=1, memory=1, gpu=0)
        large = dict(task(), cpu=1, memory=1, gpu=0)
        self.assertEqual(graph.opportunity_loss(small, [large], {})["loss"], {"a": 0.0, "b": 0.0})

    def test_opportunity_loss_reuses_current_edges_without_changing_result(self):
        graph = TaskResourceGraph([machine("a", "x", True), machine("b", "y", False)])
        current = task()
        waiting = [dict(task(high=True), worker_name="waiting")]
        edges = graph.candidate_edges(current, {})
        expected = graph.opportunity_loss(current, waiting, {})
        actual = graph.opportunity_loss(current, waiting, {}, candidate_edges=edges)
        self.assertEqual(actual, expected)

        waiting_edges = {"waiting": graph.candidate_edges(waiting[0], {})}
        cached = graph.opportunity_loss(current, waiting, {}, candidate_edges=edges,
                                        waiting_candidate_edges=waiting_edges)
        self.assertEqual(cached, expected)

    def test_opportunity_loss_returns_immediately_when_no_candidate_exists(self):
        graph = TaskResourceGraph([machine("a", "x", True), machine("b", "y", False)])
        current = dict(task(), cpu=100)
        waiting = [task(high=True) for _ in range(100)]
        result = graph.opportunity_loss(current, waiting, {})
        self.assertEqual(result, {"loss": {}, "waiting_with_edges": 0,
                                  "competing_edges": 0, "affected_tasks": {}})

    def test_only_observed_same_job_placements_are_counted(self):
        self.graph.observe_arrival(arrival("t0"))
        self.graph.observe_arrival(arrival("t1", "other"))
        self.graph.observe_placement("t0", "j", "a")
        self.graph.observe_placement("t1", "other", "b")
        edges = self.graph.candidate_edges(task(), {})
        self.assertEqual([(e["prior_same_job_in_cabin"], e["prior_same_job_other_cabins"])
                          for e in edges], [(1, 0), (0, 1)])
        with self.assertRaises(ValueError):
            self.graph.observe_placement("t0", "j", "a")

    def test_unknown_job_has_no_imagined_relations(self):
        self.graph.observe_arrival(arrival("t0", ""))
        self.graph.observe_placement("t0", "", "a")
        for edge in self.graph.candidate_edges(task(job=""), {}):
            self.assertEqual(edge["prior_same_job_in_cabin"], 0)
            self.assertEqual(edge["prior_same_job_other_cabins"], 0)

    def test_lifecycle_tracks_active_and_historical_edges(self):
        self.graph.observe_arrival(arrival("t0"))
        self.graph.observe_arrival(arrival("t1"))
        self.graph.observe_placement("t0", "j", "a")
        edges = self.graph.candidate_edges(task(), {})
        self.assertEqual(edges[0]["active_same_job_in_cabin"], 1)
        self.graph.observe_completion("t0")
        self.graph.observe_rejection("t1")
        edges = self.graph.candidate_edges(task(), {})
        self.assertEqual(edges[0]["active_same_job_in_cabin"], 0)
        self.assertEqual(edges[0]["prior_same_job_in_cabin"], 1)
        snapshot = self.graph.snapshot()
        self.assertEqual([t["status"] for t in snapshot["tasks"]], ["completed", "rejected"])
        self.assertEqual(snapshot["task_machine"], [("t0", "a", "completed")])
        self.assertNotIn("duration", snapshot["tasks"][0])
        snapshot["tasks"][0]["demand"]["cpu"] = 999
        self.assertEqual(self.graph.snapshot()["tasks"][0]["demand"]["cpu"], 2)

    def test_invalid_transitions_and_untrusted_placement(self):
        with self.assertRaises(ValueError):
            self.graph.observe_placement("not-arrived", "j", "a")
        self.graph.observe_arrival(arrival("t0", high=True))
        with self.assertRaises(ValueError):
            self.graph.observe_placement("t0", "j", "b")
        with self.assertRaises(ValueError):
            self.graph.observe_placement("t0", "other", "a")
        with self.assertRaises(ValueError):
            self.graph.observe_completion("t0")
        self.graph.observe_placement("t0", "j", "a")
        with self.assertRaises(ValueError):
            self.graph.observe_rejection("t0")
        self.graph.observe_completion("t0")
        with self.assertRaises(ValueError):
            self.graph.observe_completion("t0")

    def test_invalid_state_is_rejected(self):
        for used in ({"a": [5, 0, 0]}, {"a": [-1, 0, 0]}, {"z": [0, 0, 0]},
                     {"a": [0, 0]}, {"a": [float("nan"), 0, 0]}):
            with self.subTest(used=used), self.assertRaises(ValueError):
                self.graph.candidate_edges(task(), used)
        with self.assertRaises(ValueError):
            TaskResourceGraph([machine("a", "x", "false")])
        with self.assertRaises(ValueError):
            self.graph.candidate_edges(dict(task(), high_security="false"), {})


if __name__ == "__main__":
    unittest.main()
