
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, module_path_for
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


CODE = PROJECT_ROOT


class BehaviorEvaluationTests(unittest.TestCase):
    def test_evaluation_is_reproducible_and_writes_diagnostic(self):
        with tempfile.TemporaryDirectory(prefix="ccf-behavior-eval-") as tmp:
            root = Path(tmp)
            (root / "training.csv").write_text(
                "worker_name,completed_at,trace_release,task_name,workload,gpu_type,cpu,memory,gpu,duration\n"
                "h0,-10,-200,worker,bert,T4,4,16,.25,100\n"
                "h1,-9,-200,worker,bert,T4,6,20,.5,140\n"
                "h2,-8,-300,tensorflow,bert,V100,8,32,1,240\n", encoding="utf-8")
            (root / "window_00.csv").write_text(
                "worker_name,completed_at,trace_release,task_name,workload,gpu_type,cpu,memory,gpu,duration\n"
                "w0,120,0,worker,bert,T4,5,18,.5,120\n"
                "w1,301,1,new,new,V100,7,24,.5,300\n", encoding="utf-8")
            output = root / "report.json"
            result = subprocess.run(
                [sys.executable, str(module_path_for("evaluate_behavior_models.py")),
                 "--inputs", str(root), "--output", str(output)],
                capture_output=True, text=True, check=True)
            data = json.loads(output.read_text())
            self.assertEqual(data["training_rows"], 3)
            self.assertEqual(data["windows"][0]["rows"], 2)
            self.assertTrue(data["windows"][0]["mae"] >= 0)
            self.assertIn("training.csv only", data["protocol"])
            self.assertEqual(set(data["models"]), {"global_median", "median", "numeric_ridge", "ridge", "graph_zero", "gnn"})
            self.assertIn("by_workload", data["models"]["median"]["windows"][0])
            self.assertIn("paired_deltas_vs_workload_median", data)
            self.assertIn('"model"', result.stdout)


if __name__ == "__main__":
    unittest.main()
