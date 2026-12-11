"""Protocol regression tests; run with unittest, no server or third party packages."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import module_path_for

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ccf.scheduling.ccf_replay_v2 import CABIN_POLICIES, METHODS, Replay, evaluate, prepare, write_csv
from ccf.experiments.run_paper_v2_fast import stats
from ccf.data.build_paper_v2_inputs import build


def machine(mid="m0", cpu=1.0, cabin="c0", trusted=True):
    return dict(machine_id=mid, cpu=cpu, memory=1.0, gpu=1.0,
                gpu_type="T4", cabin=cabin, trusted=trusted)


def task(index, release=0.0, duration=10.0, high=False, job="j"):
    return dict(index=index, worker_name=f"t{index}", job_name=job, task_name="task",
                workload="w", release=release, duration=duration, cpu=1.0,
                memory=1.0, gpu=1.0, gpu_type="T4", high_security=high)


class ReplayTests(unittest.TestCase):
    def test_scarcity_queue_prioritizes_restricted_tasks_for_all_methods(self):
        machines = [machine("a", trusted=True), machine("b", trusted=False)]
        for method in ("ccf_full", "first_fit", "greedy_load", "random"):
            for duration in (1, 100):
                tasks = [task(0, duration=10), task(1, duration=duration, high=True)]
                rows = Replay(tasks, machines, [dict(workload="w", duration=10)], method,
                              queue_policy="historical", candidate_queue="scarcity_shared").run()
                self.assertEqual([r["start_time"] for r in rows], [0, 0])
                self.assertTrue(rows[1]["trusted"])
        with self.assertRaises(ValueError):
            Replay([task(0)], machines, [], "ccf_full", candidate_queue="scarcity_shared")

    def test_resource_aging_gives_older_large_task_priority(self):
        training = [dict(workload="w", duration=10)]
        tasks = [task(0, duration=20), task(1, release=0), task(2, release=19)]
        tasks[2].update(cpu=0.1, memory=0.1, gpu=0.1)
        for method in ("ccf_full", "first_fit", "greedy_load", "random"):
            rows = Replay(tasks, [machine()], training, method, queue_policy="historical",
                          candidate_queue="resource_aging_shared", max_wait_factor=4).run()
            self.assertEqual(sorted(rows, key=lambda r: r["start_time"])[1]["index"], 1)

    def test_resource_response_queue_prioritizes_wait_per_resource_time(self):
        tasks = [task(0, duration=10), task(1, release=1), task(2, release=2)]
        tasks[2].update(cpu=0.1, memory=0.1, gpu=0.1)
        for method in ("ccf_full", "first_fit", "greedy_load", "random"):
            rows = Replay(tasks, [machine()], [dict(workload="w", duration=10)], method,
                          queue_policy="historical", candidate_queue="resource_response_shared",
                          max_wait_factor=100).run()
            self.assertEqual(sorted(rows, key=lambda r: r["start_time"])[1]["index"], 2)

    def test_response_queue_shared_and_uses_historical_duration(self):
        training = [dict(workload="long", duration=20), dict(workload="short", duration=2)]
        for method in ("ccf_full", "first_fit", "greedy_load", "random"):
            for observed in (1, 100):
                tasks = [task(0, duration=10), task(1, release=1, duration=observed),
                         task(2, release=2, duration=4)]
                tasks[1]["workload"] = "long"
                tasks[2]["workload"] = "short"
                rows = Replay(tasks, [machine()], training, method, queue_policy="historical",
                              candidate_queue="response_shared", max_wait_factor=100).run()
                self.assertEqual(sorted(rows, key=lambda r: r["start_time"])[1]["index"], 2)
        with self.assertRaises(ValueError):
            Replay([task(0)], [machine()], training, "ccf_full", candidate_queue="response_shared")

    def test_dynamic_reservation_uses_current_backlog_and_invalidates_cache(self):
        machines = [machine("trusted", trusted=True), machine("ordinary", trusted=False)]
        for method in ("ccf_full", "greedy_load"):
            replay = Replay([task(0)], machines, [], method, queue_policy="historical",
                            reserve_waiting_high=True)
            request = task(0)
            self.assertEqual(len(replay.feasible_candidates(request)), 2)
            replay.set_high_backlog(True)
            expected = {"ordinary"} if method == "ccf_full" else {"ordinary", "trusted"}
            self.assertEqual({m["machine_id"] for m in replay.feasible_candidates(request)}, expected)
            replay.set_high_backlog(False)
            self.assertEqual(len(replay.feasible_candidates(request)), 2)
            replay.set_high_backlog(True)
            replay.used["ordinary"] = [1.0, 1.0, 1.0]
            replay.feasible_cache.clear()
            self.assertEqual([m["machine_id"] for m in replay.feasible_candidates(request)], ["trusted"])

    def test_fresh_queue_prioritizes_new_arrivals_without_affecting_baselines(self):
        tasks = [task(0, duration=10), task(1, release=1), task(2, release=10)]
        for method, expected in (("ccf_full", 2), ("first_fit", 1)):
            rows = Replay(tasks, [machine()], [], method, queue_policy="historical",
                          candidate_queue="fresh").run()
            order = sorted(rows, key=lambda r: r["start_time"])
            self.assertEqual(order[1]["index"], expected)

    def test_shared_fresh_queue_applies_to_baselines(self):
        tasks = [task(0, duration=10), task(1, release=1), task(2, release=10)]
        for method in ("ccf_full", "first_fit", "greedy_load", "random"):
            rows = Replay(tasks, [machine()], [], method, queue_policy="historical",
                          candidate_queue="fresh_shared").run()
            self.assertEqual(sorted(rows, key=lambda r: r["start_time"])[1]["index"], 2)

    def test_shortest_queue_uses_only_historical_estimates_and_not_baselines(self):
        training = [dict(workload="long", duration=10), dict(workload="short", duration=2)]
        for observed in (1, 100):
            tasks = [task(0, duration=20), task(1, release=1, duration=observed),
                     task(2, release=2, duration=4)]
            tasks[1]["workload"] = "long"
            tasks[2]["workload"] = "short"
            candidate = Replay(tasks, [machine()], training, "ccf_full", queue_policy="historical",
                               candidate_queue="shortest", max_wait_factor=100).run()
            self.assertEqual([r["index"] for r in sorted(candidate, key=lambda r: r["start_time"])[:2]], [0, 2])
            baseline = Replay(tasks, [machine()], training, "first_fit", queue_policy="historical",
                              candidate_queue="shortest", max_wait_factor=100).run()
            original = Replay(tasks, [machine()], training, "first_fit", queue_policy="historical",
                              max_wait_factor=100).run()
            self.assertEqual(baseline, original)
        with self.assertRaises(ValueError):
            Replay([task(0)], [machine()], training, "ccf_full", candidate_queue="shortest")

    def test_queue_wait_and_resource_release(self):
        replay = Replay([task(0), task(1, release=1)], [machine()], [], "ccf_full")
        rows = replay.run()
        self.assertEqual([r["start_time"] for r in rows], [0, 10])
        self.assertEqual([r["finish_time"] for r in rows], [10, 20])
        self.assertTrue(all(abs(v) < 1e-6 for v in replay.used["m0"]))
        metrics = evaluate(rows, [machine()], 1)
        self.assertEqual(metrics["mean_wait_time"], 4.5)
        self.assertEqual(metrics["deadline_violation_rate"], 0.5)
        self.assertEqual(metrics["gpu_utilization"], 1)

    def test_queue_timeout_counts_as_sla_failure(self):
        rows = Replay([task(0, duration=100), task(1, release=1, duration=2)],
                      [machine()], [], "ccf_full", max_wait_factor=2).run()
        self.assertEqual(rows[1]["reason"], "queue_timeout")
        self.assertEqual(rows[1]["decision_time"], 5)
        self.assertEqual(evaluate(rows, [machine()], 1)["sla_failure_rate"], 0.5)

    def test_completion_before_arrival_and_inclusive_timeout(self):
        rows = Replay([task(0), task(1, release=10)], [machine()], [], "first_fit",
                      max_wait_factor=0).run()
        self.assertEqual(rows[1]["start_time"], 10)

    def test_common_edf_queue_uses_published_synthetic_deadline(self):
        for method in ("ccf_full", "first_fit", "no_behavior"):
            rows = Replay([task(0, duration=20), task(1, duration=10)],
                          [machine()], [], method).run()
            self.assertEqual(rows[1]["start_time"], 0)
            self.assertEqual(rows[0]["start_time"], 10)

    def test_privacy_ablation_removes_filter_and_keeps_evaluation(self):
        machines = [machine(trusted=False)]
        full = Replay([task(0, high=True)], machines, [], "ccf_full").run()
        ablated = Replay([task(0, high=True)], machines, [], "no_privacy").run()
        self.assertEqual(full[0]["status"], "rejected")
        self.assertEqual(evaluate(ablated, machines, 1)["privacy_violation_rate"], 1)
        self.assertEqual(ablated[0]["privacy_cost"], 1)
        self.assertEqual(ablated[0]["canonical_objective_total"], 0.15)

    def test_all_external_baselines_enforce_privacy(self):
        for method in ("first_fit", "greedy_load", "random"):
            rows = Replay([task(0, high=True)], [machine(trusted=False)], [], method).run()
            self.assertEqual(rows[0]["status"], "rejected")

    def test_no_cabin_bypasses_hierarchy(self):
        machines = [machine("m0", cabin="mixed"), machine("m1", cabin="mixed"),
                    machine("m2", cabin="good")]
        full = Replay([task(0)], machines, [], "ccf_full", cabin_policy="legacy_mean")
        flat = Replay([task(0)], machines, [], "no_cabin")
        # Cabin mixed has the best individual node and a poor second node;
        # the hierarchical mean chooses good, the flat minimum chooses m0.
        def parts(t, m, now):
            return dict(graph={"m0": 0, "m1": 1, "m2": 0.2}[m["machine_id"]],
                        behavior=0, cabin=0, privacy=0, fragmentation=0)
        full.parts = flat.parts = parts
        self.assertEqual(full.run()[0]["assigned_machine"], "m2")
        self.assertEqual(flat.run()[0]["assigned_machine"], "m0")

    def test_guard_uses_best_node_instead_of_cabin_mean(self):
        machines = [machine("m0", cabin="mixed"), machine("m1", cabin="mixed"),
                    machine("m2", cabin="good")]
        replay = Replay([task(0)], machines, [], "ccf_full", cabin_policy="load_guard")
        replay.parts = lambda t, m, now: dict(
            graph={"m0": 0, "m1": 1, "m2": 0.2}[m["machine_id"]],
            behavior=0, cabin=0, privacy=0, fragmentation=0)
        self.assertEqual(replay.run()[0]["assigned_machine"], "m0")

    def test_guard_falls_back_from_overloaded_preferred_cabin(self):
        machines = [machine("m0", cabin="home"), machine("m1", cabin="other")]
        request = task(0)
        request.update(cpu=0.1, memory=0.1, gpu=0.1)
        for method, expected in (("ccf_full", "m1"), ("no_cabin", "m0")):
            replay = Replay([request], machines, [], method, cabin_policy="load_guard")
            replay.used["m0"] = [0.8, 0.8, 0.8]
            replay.job_cabins["j"]["home"] = 1
            replay.parts = lambda t, m, now: dict(graph=0 if m["machine_id"] == "m0" else 1,
                                                 behavior=0, cabin=0, privacy=0, fragmentation=0)
            chosen, _ = replay.choose(request, 0)
            self.assertEqual(chosen["machine_id"], expected)
            if method == "ccf_full":
                self.assertEqual(replay.last_decision["cabin_decision_reason"], "preferred_cabin_load_guard")
                self.assertAlmostEqual(replay.last_decision["guard_selected_post_load"], 0.1)
                self.assertAlmostEqual(replay.last_decision["guard_threshold"], 0.15)
            else:
                self.assertEqual(replay.last_decision, {})

    def test_guard_has_no_unnecessary_rejection_and_no_privacy_bypass(self):
        request = task(0, high=True)
        request.update(cpu=0.1, memory=0.1, gpu=0.1)
        machines = [machine("trusted", trusted=True), machine("untrusted", trusted=False)]
        replay = Replay([request], machines, [], "ccf_full", cabin_policy="load_guard", guard_margin=0)
        replay.used["trusted"] = [0.8]*3
        chosen, _ = replay.choose(request, 0)
        self.assertEqual(chosen["machine_id"], "trusted")
        self.assertAlmostEqual(replay.last_decision["guard_threshold"], 0.9)

    def test_guard_checks_gpu_and_memory_not_only_cpu(self):
        request = task(0)
        request.update(cpu=0.1, memory=0.1, gpu=0.1)
        machines = [machine("m0"), machine("m1")]
        for busy in ([0, 0.8, 0], [0, 0, 0.8]):
            replay = Replay([request], machines, [], "ccf_full", cabin_policy="load_guard", guard_margin=0)
            replay.used["m0"] = busy
            chosen, _ = replay.choose(request, 0)
            self.assertEqual(chosen["machine_id"], "m1")

    def test_guard_margin_validation(self):
        for value in (-0.01, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Replay([task(0)], [machine()], [], "ccf_full", guard_margin=value)

    def test_behavior_ablation_removes_risk_guard_as_well_as_score(self):
        machines = [machine("m0", cabin="home"), machine("m1", cabin="other")]
        request = task(0)
        for method, expected in (("ccf_full", "m1"), ("no_behavior", "m0")):
            replay = Replay([request], machines, [], method, cabin_policy="behavior_guard")
            replay.parts = lambda t, m, now: dict(graph=0 if m["machine_id"] == "m0" else 1,
                                                 behavior=0.8 if m["machine_id"] == "m0" else 0,
                                                 cabin=0, privacy=0, fragmentation=0)
            chosen, _ = replay.choose(request, 0)
            self.assertEqual(chosen["machine_id"], expected)
            self.assertEqual(replay.last_decision["guard_applied"], method == "ccf_full")
            self.assertEqual(replay.last_decision["guard_candidates_removed"], 1 if method == "ccf_full" else 0)

    def test_behavior_guard_does_not_read_current_service_time(self):
        machines = [machine("m0"), machine("m1")]
        decisions = []
        for duration in (1, 100000):
            replay = Replay([task(0, duration=duration)], machines,
                            [dict(workload="w", duration=20)], "ccf_full", cabin_policy="behavior_guard")
            replay.active_predictions["m0"][99] = 200
            selected, _ = replay.choose(replay.tasks[0], 0)
            decisions.append((selected["machine_id"], replay.last_decision["guard_threshold"]))
        self.assertEqual(decisions[0], decisions[1])

    def test_zero_quality_budget_uses_locality_only_on_primary_tie(self):
        machines = [machine("m0", cabin="other"), machine("m1", cabin="home")]
        for local_graph_cost, expected in ((0, "m1"), (0.01, "m0")):
            replay = Replay([task(0)], machines, [], "ccf_full",
                            cabin_policy="quality_guard", guard_margin=0)
            replay.parts = lambda t, m, now: dict(
                graph=local_graph_cost if m["machine_id"] == "m1" else 0,
                behavior=0, cabin=0 if m["machine_id"] == "m1" else 1,
                privacy=0, fragmentation=0)
            selected, _ = replay.choose(replay.tasks[0], 0)
            self.assertEqual(selected["machine_id"], expected)
            self.assertLessEqual(replay.last_decision["guard_selected_value"],
                                 replay.last_decision["guard_min_value"]+1e-12)

    def test_quality_gate_excludes_ablated_behavior_from_primary_cost(self):
        machines = [machine("m0"), machine("m1")]
        for method, expected in (("ccf_full", "m1"), ("no_behavior", "m0")):
            replay = Replay([task(0)], machines, [], method,
                            cabin_policy="quality_guard", guard_margin=0)
            replay.parts = lambda t, m, now: dict(
                graph=0.1 if m["machine_id"] == "m0" else 0.5,
                behavior=1 if m["machine_id"] == "m0" else 0,
                cabin=0, privacy=0, fragmentation=0)
            chosen, _ = replay.choose(replay.tasks[0], 0)
            self.assertEqual(chosen["machine_id"], expected)

    def test_future_duration_does_not_change_current_decision(self):
        machines = [machine("m0"), machine("m1")]
        decisions = []
        for duration in (1, 100000):
            replay = Replay([task(0, duration=duration)], machines,
                            [dict(workload="w", duration=20)], "ccf_full")
            row = replay.run()[0]
            decisions.append((row["assigned_machine"], row["predicted_duration"], row["behavior_cost"]))
        self.assertEqual(decisions[0], decisions[1])
        self.assertEqual(decisions[0][1], 20)

    def test_updates_only_after_completion(self):
        replay = Replay([task(0, duration=10), task(1, release=1), task(2, release=11)],
                        [machine("m0"), machine("m1")],
                        [dict(workload="w", duration=20)], "ccf_full")
        rows = replay.run()
        self.assertEqual(rows[0]["predicted_duration"], 20)
        self.assertEqual(rows[1]["predicted_duration"], 20)
        self.assertLess(rows[2]["predicted_duration"], 20)

    def test_infeasible_deadline_is_explicit(self):
        rows = Replay([task(0), task(1, release=20)], [machine()], [], "ccf_full", factor=0.8).run()
        self.assertEqual(evaluate(rows, [machine()], 1)["sla_failure_rate"], 1)

    def test_locality_undefined_for_singleton_jobs(self):
        rows = Replay([task(0, job="j0"), task(1, release=20, job="j1")],
                      [machine()], [], "ccf_full").run()
        self.assertIsNone(evaluate(rows, [machine()], 1)["cabin_locality"])

    def test_scenario_labels_nested_and_method_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = [task(i) for i in range(20)]
            machines = [machine(f"m{i}") for i in range(20)]
            write_csv(root/"tasks.csv", tasks)
            write_csv(root/"machines.csv", machines)
            high_sets, trust_sets = [], []
            for scenario, high_n, trust_n in (("low", 2, 15), ("medium", 6, 10), ("high", 10, 5)):
                ts, ms = prepare(root/"tasks.csv", root/"machines.csv", scenario)
                high_sets.append({t["worker_name"] for t in ts if t["high_security"]})
                trust_sets.append({m["machine_id"] for m in ms if m["trusted"]})
                self.assertEqual(len(high_sets[-1]), high_n)
                self.assertEqual(len(trust_sets[-1]), trust_n)
            self.assertTrue(high_sets[0] < high_sets[1] < high_sets[2])
            self.assertTrue(trust_sets[2] < trust_sets[1] < trust_sets[0])

    def test_ci_is_across_windows_not_duplicated_seeds(self):
        self.assertIsNone(stats([1])["std"])
        self.assertAlmostEqual(stats([0, 1, 2, 3, 4])["ci95_half_width"], 2.776 * 2.5**0.5/5**0.5)

    def test_all_methods_obey_interval_capacity(self):
        machines = [machine("m0", trusted=True), machine("m1", trusted=False)]
        tasks = [task(i, release=i//4, duration=1+i%5, high=i%3 == 0) for i in range(24)]
        for method, policy in ((m, p) for m in METHODS for p in CABIN_POLICIES):
            rows = Replay(tasks, machines, [], method, cabin_policy=policy).run()
            self.assertEqual(len(rows), len(tasks))
            for m in machines:
                active = [r for r in rows if r.get("assigned_machine") == m["machine_id"]]
                times = {r[k] for r in active for k in ("start_time", "finish_time")}
                for now in times:
                    running = [r for r in active if r["start_time"] <= now < r["finish_time"]]
                    for key in ("cpu", "memory", "gpu"):
                        self.assertLessEqual(sum(r[key] for r in running), m[key]+1e-8)
            if method != "no_privacy":
                self.assertEqual(evaluate(rows, machines, 1)["privacy_violations"], 0)


class PipelineTests(unittest.TestCase):
    def test_read_only_export_matrix_resume_and_protocol_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = root/"trace.sqlite"
            conn = sqlite3.connect(db)
            conn.executescript("""
                CREATE TABLE ccf_instances(worker_name TEXT,job_name TEXT,task_name TEXT,
                  gpu_type TEXT,workload TEXT,arrival_time REAL,duration_s REAL,
                  cpu_request REAL,memory_request_gb REAL,gpu_request REAL,instance_end_time REAL);
                CREATE TABLE machines(machine_id TEXT,gpu_type TEXT,cpu_capacity REAL,
                  memory_capacity_gb REAL,gpu_capacity REAL);
                INSERT INTO machines VALUES('m0','T4',1,1,1),('m1','T4',1,1,1);
                INSERT INTO ccf_instances VALUES('train','j0','t','T4','w',0,1,1,1,1,1),
                  ('eval0','j1','t','T4','w',40,5,1,1,1,45),
                  ('eval1','j2','t','T4','w',100,6,1,1,1,106);
            """)
            conn.commit()
            conn.close()
            source_bytes = db.read_bytes()
            inputs, output = root/"inputs", root/"results"
            manifest = build(db, inputs, windows=2, per_window=1, training_limit=10)
            self.assertEqual(db.read_bytes(), source_bytes)
            self.assertEqual(manifest["training_rows"], 1)
            self.assertEqual(len(manifest["windows"]), 2)
            with self.assertRaises(FileExistsError):
                build(db, inputs, windows=2, per_window=1)
            runner = module_path_for("run_paper_v2_fast.py")
            command = [sys.executable, str(runner), "--inputs", str(inputs), "--output-dir", str(output),
                       "--workers", "2", "--privacy", "high", "--factors", "0.8", "1.0", "1.2",
                       "--methods", "ccf_full", "no_privacy", "first_fit"]
            first = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stdout+first.stderr)
            report = json.loads((output/"inspection.json").read_text())
            self.assertEqual(report["complete_cases"], 18)
            self.assertEqual(report["integrity_failures"], [])
            paths = list(output.glob("window_*/*/df*/*/metrics.json"))
            before = {p: p.stat().st_mtime_ns for p in paths}
            resumed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(resumed.returncode, 0, resumed.stdout+resumed.stderr)
            self.assertEqual({p: p.stat().st_mtime_ns for p in paths}, before)
            progress = json.loads((output/"progress.json").read_text())
            self.assertEqual(progress["cached"], 18)
            inspected = subprocess.run(command+["--inspect-only"], capture_output=True, text=True)
            self.assertEqual(inspected.returncode, 0, inspected.stderr)
            changed = subprocess.run(command+["--arrival-scale", "0.5"], capture_output=True, text=True)
            self.assertNotEqual(changed.returncode, 0)
            self.assertIn("Protocol/input/code changed", changed.stderr)
            self.assertFalse((output/"running.lock").exists())
            (output/"running.lock").write_text('{"pid":123}')
            locked = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(locked.returncode, 0)
            self.assertIn("Run lock exists", locked.stderr)
            reservation = root/"development_prefix.json"
            reservation.write_text(json.dumps(dict(training_cutoff=20,
                windows=[dict(trace_origin=40, release_span_s=0)])))
            held = build(db, root/"held", windows=1, per_window=1, training_limit=10,
                         development_manifest=reservation)
            self.assertEqual(held["training_cutoff"], 20)
            self.assertGreater(held["windows"][0]["trace_origin"], 40)
            self.assertEqual(held["role"], "reserved_final_holdout")
            self.assertFalse(held["use_for_tuning"])
            self.assertEqual((inputs/"training.csv").read_bytes(), (root/"held"/"training.csv").read_bytes())
            with self.assertRaisesRegex(ValueError, "No chronological holdout"):
                build(db, root/"exhausted", windows=1, per_window=1,
                      development_manifest=inputs/"manifest.json")


if __name__ == "__main__":
    unittest.main()
