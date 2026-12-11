
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, module_path_for
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CODE = PROJECT_ROOT

from ccf.models.evaluate_behavior_time_split import temporal_split


def record(name, release, completed):
    return dict(worker_name=name, release=release, completed_at=completed,
                duration=completed-release, task_name="worker", workload="bert",
                cpu=4, memory=16, gpu=.25)


class BehaviorTimeSplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = [record("a", 0, 2), record("b", 1, 4), record("c", 3, 6),
                     record("d", 4, 8), record("e", 5, 9), record("f", 9, 12),
                     record("g", 10, 13)]

    def test_cross_boundary_and_equal_timestamps_are_excluded(self):
        rows = self.rows + [record("same_completion", 2, 8), record("same_arrival", 8, 14)]
        train, test, meta = temporal_split(rows[::-1], .4)
        self.assertEqual(meta["cutoff"], 8)
        self.assertEqual([r["worker_name"] for r in train], ["a", "b", "c"])
        self.assertEqual([r["worker_name"] for r in test], ["f", "g"])
        self.assertEqual(meta["excluded_rows"], 4)
        self.assertLess(meta["train_end"], meta["cutoff"])
        self.assertGreater(meta["test_start"], meta["cutoff"])

    def test_invalid_inputs_fail_closed(self):
        for rows, fraction in [([], .5), (self.rows[:1], .5), (self.rows, 1),
                               ([record("x", 0, 2), record("y", 0, 3)], .5),
                               ([dict(self.rows[0], release="nan"), *self.rows[1:]], .5),
                               ([dict(self.rows[0], completed_at=-1), *self.rows[1:]], .5),
                               ([{k: v for k, v in self.rows[0].items() if k != "release"},
                                 *self.rows[1:]], .5)]:
            with self.subTest(rows=rows, fraction=fraction), self.assertRaises(ValueError):
                temporal_split(rows, fraction)

    def test_cli_reports_arrival_boundary_and_exclusions(self):
        import csv
        with tempfile.TemporaryDirectory(prefix="ccf-time-split-") as tmp:
            root = Path(tmp)
            training = root / "training.csv"
            with training.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows[::-1])
            output = root / "split.json"
            subprocess.run([sys.executable, str(module_path_for("evaluate_behavior_time_split.py")),
                            "--training", str(training), "--output", str(output),
                            "--fractions", "0.5"], check=True, capture_output=True, text=True)
            report = json.loads(output.read_text())["reports"][0]
            self.assertEqual(report["train_end"], 6)
            self.assertEqual(report["test_start"], 9)
            self.assertEqual(report["excluded_rows"], 2)
            self.assertEqual(report["train_rows"], 3)
            self.assertEqual(report["test_rows"], 2)


if __name__ == "__main__":
    unittest.main()
