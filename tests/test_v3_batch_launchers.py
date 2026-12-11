"""Launch-control regressions; no real replay or server connection is used."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, script_path

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


CODE = PROJECT_ROOT
SCRIPTS = {
    "run_v3_suite.sh": ("b", "c", "d", "e", "f"),
    "run_v3_sensitivity.sh": ("g", "h", "i"),
}


class BatchLaunchersTest(unittest.TestCase):
    def run_script(self, script, *args, workers=None):
        # A failing stand-in guarantees that a regression cannot launch a
        # simulation. Log output is isolated from the user's normal logs.
        with tempfile.TemporaryDirectory(prefix="ccf-launch-test-") as tmp:
            env = dict(os.environ, CCF_PYTHON="/usr/bin/false", TMPDIR=tmp)
            env.pop("CCF_WORKERS", None)
            if workers is not None:
                env["CCF_WORKERS"] = workers
            result = subprocess.run(
                ["bash", str(script_path(script)), *args], env=env,
                capture_output=True, text=True, timeout=10, cwd=tmp)
            files = [str(p.relative_to(tmp)) for p in Path(tmp).rglob("*")]
        return result, files

    def test_no_arguments_and_help_do_not_launch(self):
        for script in SCRIPTS:
            for args in ((), ("--help",)):
                with self.subTest(script=script, args=args):
                    result, files = self.run_script(script, *args)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("Usage:", result.stdout)
                    self.assertEqual(files, [])

    def test_dry_run_has_two_workers_and_no_writes(self):
        for script, blocks in SCRIPTS.items():
            with self.subTest(script=script):
                result, files = self.run_script(script, "--dry-run", *blocks)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count("PLAN "), 9)
                self.assertEqual(result.stdout.count("--workers 2"), 9)
                self.assertEqual(result.stdout.count("nice -n 10"), 9)
                self.assertIn("no experiments run", result.stdout)
                self.assertEqual(files, [])

    def test_explicit_worker_override(self):
        for script, blocks in SCRIPTS.items():
            result, _ = self.run_script(script, "--dry-run", blocks[0], workers="1")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--workers 1", result.stdout)

    def test_invalid_worker_counts_fail_before_launch(self):
        for script, blocks in SCRIPTS.items():
            for count in ("", "0", "-1", "2.5", "eight", "08"):
                with self.subTest(script=script, workers=count):
                    result, files = self.run_script(script, blocks[0], workers=count)
                    self.assertEqual(result.returncode, 2)
                    self.assertNotIn("START ", result.stdout)
                    self.assertEqual(files, [])

    def test_invalid_later_block_rejected_before_first_launch(self):
        for script, blocks in SCRIPTS.items():
            result, files = self.run_script(script, blocks[0], "typo")
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("START ", result.stdout)
            self.assertEqual(files, [])

    def test_unplanned_blocks_removed(self):
        for block in ("d2", "j"):
            result, files = self.run_script("run_v3_suite.sh", block)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(files, [])

    def test_failure_stops_including_within_multi_configuration_blocks(self):
        for script, blocks in SCRIPTS.items():
            for first in blocks:
                with self.subTest(script=script, first=first):
                    result, files = self.run_script(script, first, blocks[-1])
                    self.assertEqual(result.returncode, 1, result.stdout)
                    self.assertEqual(result.stdout.count("START "), 1)
                    self.assertEqual(result.stdout.count("FAIL "), 1)
                    self.assertNotIn("suite finished", result.stdout)
                    self.assertEqual(len([f for f in files if f.endswith(".log")]), 1)

    def test_old_inspection_does_not_bypass_runner(self):
        with tempfile.TemporaryDirectory(prefix="ccf-stale-report-") as tmp:
            root = Path(tmp)
            out = root / "results" / "old"
            out.mkdir(parents=True)
            # Test fixture, deliberately insufficient evidence for reuse.
            report = out / "inspection.json"
            report.write_text('{"missing_cases": [], "integrity_failures": []}')
            env = dict(os.environ, CCF_PYTHON="/usr/bin/false")
            result = subprocess.run(
                ["bash", "-c", 'source "$1"; CODE="$2"; RESULTS="$3"; '
                 'LOGDIR="$4"; run_block old', "test",
                 str(script_path("v3_batch_common.sh")), str(CODE),
                 str(root / "results"), str(root / "logs")],
                env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertIn("START old", result.stdout)
            self.assertNotIn("SKIP", result.stdout)
            self.assertEqual(list(out.iterdir()), [report])


if __name__ == "__main__":
    unittest.main()
