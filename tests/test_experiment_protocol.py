from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ccf.experiments.run_single_method_parallel import run_single_method


class ExperimentProtocolTests(unittest.TestCase):
    def test_protocol_records_actual_model_for_each_method(self):
        for method, weights in (("ours", (2.0, 0.5, 2.0)),
                                ("secure_load", (1.0, 1.0, 1.0))):
            with self.subTest(method=method), TemporaryDirectory() as directory:
                root = Path(directory) / "inputs"
                root.mkdir()
                (root / "manifest.json").write_text(json.dumps({
                    "windows": [{"file": "window.csv", "rows": 1}],
                    "machines": 1,
                }))
                output = Path(directory) / "results"
                with patch("ccf.experiments.run_single_method_parallel.sha", return_value="hash"), \
                     patch("ccf.experiments.run_single_method_parallel.source_hashes", return_value={}), \
                     patch("ccf.experiments.run_single_method_parallel.load_csv", side_effect=RuntimeError("stop")), \
                     redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    self.assertFalse(run_single_method(root, output, method))
                protocol = json.loads((output / method / "protocol.json").read_text())
                model = protocol["model"]
                self.assertEqual((model["graph_weight"], model["behavior_weight"],
                                  model["cabin_weight"]), weights)


if __name__ == "__main__":
    unittest.main()
