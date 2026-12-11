
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import module_path_for
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ccf.models.evaluate_behavior_models import load, validate_windows
from ccf.models.evaluate_behavior_time_split import temporal_split
from ccf.core.experiment_protocol import valid_completion
from ccf.experiments.research_validation import CODE, matrix_command, synthetic_inputs


class ResearchValidationTests(unittest.TestCase):
    def test_fixture_obeys_time_contract_and_driver_resumes_without_trusting_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = synthetic_inputs(root/'inputs', windows=1, tasks=12, machines=4)
            history = load(inputs/'training.csv')
            validate_windows(history, [('window_00', load(inputs/'window_00.csv'))])
            for fraction in (.6, .7, .8):
                _, _, metadata = temporal_split(history, fraction)
                self.assertLess(metadata['train_end'], metadata['test_start'])
            output = root/'results'
            command = matrix_command(inputs, output, 'gnn', 'modeled', 1, ['ccf_full', 'first_fit'], False)
            subprocess.run(command, check=True, capture_output=True, text=True)
            protocol = json.loads((output/'protocol.json').read_text())
            self.assertTrue(any(k.endswith('run_paper_v2_fast.py') for k in protocol['code_hashes']))
            self.assertTrue(any(k.endswith('behavior_models.py') for k in protocol['code_hashes']))
            self.assertEqual(protocol['behavior_update'], 'frozen')
            self.assertIn('numpy', protocol['environment']['packages'])
            subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads((output/'progress.json').read_text())['cached'], 2)
            assignment = next(output.rglob('assignments.csv'))
            stamp = json.loads((assignment.parent/'completed.json').read_text())
            assignment.write_text(assignment.read_text()+'tamper\n')
            self.assertFalse(valid_completion(assignment.parent, stamp['fingerprint']))
            inspected = subprocess.run([*command, '--inspect-only'], capture_output=True, text=True)
            self.assertNotEqual(inspected.returncode, 0)
            subprocess.run(command, check=True, capture_output=True, text=True)
            state = json.loads((output/'progress.json').read_text())
            self.assertEqual(state['completed'], 1)
            self.assertEqual(state['cached'], 1)
            self.assertTrue(valid_completion(assignment.parent, stamp['fingerprint']))
            metrics = json.loads((assignment.parent/'metrics.json').read_text())
            self.assertGreater(metrics['peak_rss_bytes'], 0)
            self.assertGreaterEqual(metrics['cpu_seconds'], 0)
            rejected = subprocess.run([*command, '--seed', '1'], capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('Protocol/input/code changed', rejected.stderr)

    def test_suite_rejects_consumed_holdout_and_existing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = synthetic_inputs(root/'inputs', windows=1, tasks=4)
            manifest = json.loads((inputs/'manifest.json').read_text())
            manifest['role'] = 'reserved_final_holdout'
            (inputs/'manifest.json').write_text(json.dumps(manifest))
            command = [sys.executable, str(module_path_for('research_validation.py')), '--inputs', str(inputs),
                       '--output-dir', str(root/'outputs'), '--allow-dirty']
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((root/'outputs').exists())
            self.assertIn('holdout', result.stderr)
