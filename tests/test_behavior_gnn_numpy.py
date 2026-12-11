
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import sys
import unittest
from unittest.mock import patch

import numpy as np
from pathlib import Path

from ccf.models.behavior_gnn_numpy import BehaviorGNN


def row(task_name, workload, gpu_type, cpu, memory, gpu, duration):
    return dict(task_name=task_name, workload=workload, gpu_type=gpu_type,
                cpu=str(cpu), memory=str(memory), gpu=str(gpu), duration=str(duration))


class BehaviorGNNTests(unittest.TestCase):
    def setUp(self):
        self.training = [
            row("worker", "bert", "T4", 4, 16, .25, 100),
            row("worker", "bert", "T4", 6, 20, .5, 140),
            row("tensorflow", "bert", "V100", 8, 32, 1, 240),
            row("tensorflow", "inception", "V100", 10, 40, 1, 320),
            row("worker", "inception", "T4", 5, 18, .5, 180),
        ]

    def test_two_hop_model_is_finite_for_seen_and_unseen_categories(self):
        model = BehaviorGNN().fit(self.training)
        for sample in (self.training[0], row("new_task", "new_workload", "new_gpu", 7, 24, .5, 1)):
            value = model.predict(sample)
            self.assertTrue(value > 0)
            self.assertTrue(value < 7 * 24 * 3600)
        self.assertEqual(model.diagnostics()["model"], "numpy_two_hop_typed_gnn")

    def test_training_and_inference_use_the_same_two_hop_representation(self):
        model = BehaviorGNN()
        original = model._event_features
        training_features = []

        def capture(row, propagated=None):
            features = original(row, propagated)
            training_features.append(features.copy())
            return features

        with patch.object(model, "_event_features", side_effect=capture):
            model.fit(self.training)
        expected = model.adj @ (model.adj @ model.node_features)
        np.testing.assert_allclose(model.propagated, expected)
        for sample, features in zip(self.training, training_features):
            np.testing.assert_array_equal(features, model._event_features(sample))
            z = float(features @ model.readout)
            expected_duration = np.clip(np.expm1(model.target_mean + model.target_scale * z),
                                        *model.clip)
            self.assertAlmostEqual(model.predict(sample), expected_duration)

    def test_job_identity_is_not_a_feature(self):
        left = dict(self.training[0], job_name="job_a", worker_name="worker_a")
        right = dict(self.training[0], job_name="job_b", worker_name="worker_b")
        model = BehaviorGNN().fit([left, *self.training[1:]])
        self.assertEqual(model.predict(left), model.predict(right))

    def test_host_gpu_and_post_execution_fields_are_not_features(self):
        changed = [dict(r, gpu_type=f"host-{i}", machine_id=f"m{i}",
                        completed_at=999999, cpu_usage=99, gpu_util=100)
                   for i, r in enumerate(self.training)]
        left = BehaviorGNN().fit(self.training)
        right = BehaviorGNN().fit(changed)
        self.assertNotIn("gpu_type", left.diagnostics()["features"])
        for row in self.training:
            self.assertEqual(left.predict(row), right.predict(row))
            self.assertEqual(left.predict(row), left.predict(dict(
                row, gpu_type="future-host", duration=999999, completed_at=999999,
                worker_name="future-worker", machine_id="future-machine")))

    def test_bad_training_is_rejected(self):
        with self.assertRaises(ValueError):
            BehaviorGNN().fit([])


if __name__ == "__main__":
    unittest.main()
