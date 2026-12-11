
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from ccf.scheduling.ccf_replay_v2 import write_csv
from ccf.data.continuous_fused_input import prepare_continuous
from ccf.scheduling.fused_scheduler import FusedReplay, Model
from ccf.analysis.audit_fused_scheduler import audit
from ccf.experiments.run_continuous_pilot import run
from ccf.experiments.run_continuous_full import run as run_full
from ccf.data.build_paper_v2_inputs import build
from ccf.scheduling.ccf_replay_v2 import load_csv


class ContinuousInputTests(unittest.TestCase):
    def test_export_uses_group_request_not_observed_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = sqlite3.connect(root / "data.sqlite")
            db.executescript("""
                CREATE TABLE ccf_instances(worker_name TEXT,job_name TEXT,job_id TEXT,
                    task_name TEXT,gpu_type TEXT,workload TEXT,arrival_time REAL,duration_s REAL,
                    cpu_request REAL,memory_request_gb REAL,gpu_request REAL,instance_end_time REAL);
                CREATE TABLE machines(machine_id TEXT,gpu_type TEXT,cpu_capacity REAL,
                    memory_capacity_gb REAL,gpu_capacity REAL);
                CREATE TABLE groups(job_id TEXT PRIMARY KEY,gpu_type_spec TEXT);
                INSERT INTO machines VALUES('m','T4',8,8,1);
                INSERT INTO groups VALUES('a',''),('b','T4');
                INSERT INTO ccf_instances VALUES
                    ('train','j0','a','t','V100','w',0,1,1,1,1,1),
                    ('eval','j1','b','t','V100','w',100,1,1,1,1,101);
            """)
            db.commit()
            db.close()
            manifest = build(root / "data.sqlite", root / "input", windows=1,
                             full_evaluation=True, training_limit=0)
            self.assertEqual(manifest["gpu_request_type_source"], "groups.gpu_type_spec")
            row = load_csv(root / "input" / "window_00.csv")[0]
            self.assertEqual(row["gpu_type"], "V100")
            self.assertEqual(row["requested_gpu_type"], "T4")

    def test_four_baselines_pilot_on_continuous_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "input"
            root.mkdir()
            write_csv(root / "machines.csv", [dict(machine_id="m", cpu=8, memory=8,
                                                   gpu=1, gpu_type="T4", cabin="c")])
            write_csv(root / "training.csv", [dict(workload="w", duration=4,
                                                    release=0, completed_at=1)])
            windows = []
            for index, release in enumerate((9, 10)):
                write_csv(root / f"w{index}.csv", [dict(
                    worker_name=f"t{index}", job_name=f"j{index}", workload="w",
                    release=0, trace_release=release, duration=4,
                    requested_gpu_type="T4", cpu=1, memory=1, gpu=1)])
                windows.append(dict(name=f"w{index}", file=f"w{index}.csv", rows=1,
                                    bin_start=2 if index == 0 else 10, bin_end=(index + 1) * 10,
                                    trace_origin=release))
            (root / "manifest.json").write_text(json.dumps(dict(full_evaluation=True,
                gpu_request_type_source="groups.gpu_type_spec", training_cutoff=2, machines=1, windows=windows)))
            output = Path(tmp) / "output"
            run(root, output, 2)
            for name in ("secure_load", "secure_first_fit", "secure_random_fit", "secure_locality"):
                result = json.loads((output / name / "complete.json").read_text())
                self.assertEqual(result["tasks"], 2)
                self.assertEqual(result["audit"], "passed")
            full = Path(tmp) / "full"
            run_full(root, full, workers=2)
            self.assertTrue(json.loads((full / "summary.json").read_text())["complete"])
            before = (full / "secure_load" / "assignments.csv").stat().st_mtime_ns
            run_full(root, full, workers=2, resume=True)
            self.assertEqual(before, (full / "secure_load" / "assignments.csv").stat().st_mtime_ns)
            with (root / "machines.csv").open("a") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "resume protocol"):
                run_full(root, full, workers=2, resume=True)

    def test_running_task_crosses_window_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_csv(root / "machines.csv", [dict(machine_id="m", cpu=1, memory=2,
                                                   gpu=0, gpu_type="CPU", cabin="c")])
            for index, release in enumerate((9, 10)):
                write_csv(root / f"w{index}.csv", [dict(
                    worker_name=f"t{index}", job_name=f"j{index}", workload="w",
                    release=0, trace_release=release, duration=4,
                    cpu=1, memory=1, gpu=0)])
            (root / "manifest.json").write_text(json.dumps(dict(full_evaluation=True, windows=[
                dict(name="w0", file="w0.csv", rows=1, bin_start=0, bin_end=10, trace_origin=9),
                dict(name="w1", file="w1.csv", rows=1, bin_start=10, bin_end=20, trace_origin=10),
            ])))
            tasks, machines = prepare_continuous(root, scenario="low")
            model = Model(max_wait=10, tee_time_factor=1, tee_memory_extra=0,
                          intra_pair_time=0, inter_pair_time=0, shared_time_scale=1)
            rows = FusedReplay(tasks, machines, [dict(workload="w", duration=4)],
                               model, policy="secure_first_fit").run()
            audit(tasks, machines, rows, model)
            result = {r["worker_name"]: r for r in rows}
            self.assertEqual(result["t1"]["start_time"], 13)
            self.assertEqual(result["t1"]["evaluation_window"], "w1")

    def test_auditor_rejects_incompatible_gpu(self):
        machine = dict(machine_id="m", cpu=1, memory=2, gpu=1,
                       gpu_type="V100", cabin="c", trusted=True)
        task = dict(worker_name="t", job_name="j", workload="w", release=0,
                    duration=1, cpu=1, memory=1, gpu=1, high_security=False,
                    requested_gpu_type="T4")
        model = Model(max_wait=0, tee_time_factor=1, tee_memory_extra=0,
                      intra_pair_time=0, inter_pair_time=0, shared_time_scale=1)
        row = dict(task, status="scheduled", assigned_machine="m", assigned_cabin="c",
                   trusted=True, start_time=0, finish_time=1, communication_time=0,
                   effective_cpu=1, effective_memory=1, effective_gpu=1)
        with self.assertRaisesRegex(ValueError, "GPU type compatibility"):
            audit([task], [machine], [row], model)


if __name__ == "__main__":
    unittest.main()
