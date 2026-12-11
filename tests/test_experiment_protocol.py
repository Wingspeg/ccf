
import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from ccf.core.experiment_protocol import code_hashes, completion, source_context, valid_completion


class ProtocolTests(unittest.TestCase):
    def test_transitive_code_and_added_module_invalidate_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'run.py').write_text('from helper import stats\n')
            (root / 'helper.py').write_text('def stats(): return 1\n')
            before = code_hashes(root)
            (root / 'helper.py').write_text('def stats(): return 2\n')
            self.assertNotEqual(before, code_hashes(root))
            before = code_hashes(root)
            (root / 'new.py').write_text('value = 1\n')
            self.assertNotEqual(before, code_hashes(root))

    def test_cache_rejects_tampered_or_missing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'metrics.json').write_text('{"value": 1}')
            (root / 'assignments.csv').write_text('id\na\n')
            (root / 'completed.json').write_text(json.dumps(completion(root, 'protocol')))
            self.assertTrue(valid_completion(root, 'protocol'))
            self.assertFalse(valid_completion(root, 'other'))
            (root / 'assignments.csv').write_text('id\nb\n')
            self.assertFalse(valid_completion(root, 'protocol'))
            (root / 'metrics.json').unlink()
            self.assertFalse(valid_completion(root, 'protocol'))

    def test_source_context_tracks_commit_and_uncommitted_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def git(*args):
                subprocess.run(['git', '-C', tmp, *args], check=True, capture_output=True)
            git('init')
            git('config', 'user.name', 'Protocol test')
            git('config', 'user.email', 'test@example.invalid')
            (root / 'source.py').write_text('a = 1\n')
            git('add', '.')
            git('commit', '-m', 'fixture')
            clean = source_context(root)
            self.assertTrue(clean['clean'])
            (root / 'source.py').write_text('a = 2\n')
            dirty = source_context(root)
            self.assertFalse(dirty['clean'])
            self.assertNotEqual(clean['diff_sha256'], dirty['diff_sha256'])
            git('add', '.')
            git('commit', '-m', 'changed')
            self.assertNotEqual(clean['commit'], source_context(root)['commit'])
