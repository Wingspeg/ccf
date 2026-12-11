import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import unittest

from ccf.experiments.provenance import source_hashes


class ProvenanceTests(unittest.TestCase):
    def test_hashes_cover_nested_source_packages(self):
        hashes = source_hashes()
        self.assertIn("scheduling/fused_scheduler.py", hashes)
        self.assertIn("models/behavior_models.py", hashes)
        self.assertIn("experiments/ablation_experiment.py", hashes)
        self.assertTrue(all(len(value) == 64 for value in hashes.values()))


if __name__ == "__main__":
    unittest.main()
