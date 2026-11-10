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
