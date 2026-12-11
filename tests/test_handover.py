"""Exercise real small SQLite/Git archives and corruption detection without real assets."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import hashlib
import json
import sqlite3
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ccf.handover import handover


class HandoverArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="ccf-handover-test-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "project"
        self.root.mkdir()
        self.output = self.base / "package"
        self.output.mkdir()
        self.addCleanup(patch.stopall)
        patch.object(handover, "ROOT", self.root).start()
        patch.object(handover, "CODE", self.root / "paper_v2/code").start()
        subprocess.run(["git", "init", "-b", "main", str(self.root)], check=True, capture_output=True)
        (self.root / ".gitignore").write_text("data/\npaper_v2/\n")
        (self.root / "README.md").write_text("small source fixture\n")
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=Fixture",
                        "-c", "user.email=fixture@example.invalid", "commit", "-m", "fixture"],
                       check=True, capture_output=True)
        db_path = self.root / handover.DB
        db_path.parent.mkdir(parents=True)
        # Leave a live WAL connection open: archive must include the committed WAL state.
        self.db = sqlite3.connect(db_path)
        self.addCleanup(self.db.close)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("CREATE TABLE machines(id TEXT); CREATE TABLE ccf_instances(id TEXT);")
        self.db.execute("INSERT INTO machines VALUES ('m0')")
        self.db.execute("INSERT INTO ccf_instances VALUES ('task-in-wal')")
        self.db.commit()
        result = self.root / "paper_v2/results/fixture"
        result.mkdir(parents=True)
        (result / "record.json").write_text('{"fixture": true}\n')
        (result / ".env").write_text("DO_NOT_ARCHIVE=fixture\n")
        (result / "private.key").write_text("fixture secret\n")

    def make_archive(self):
        handover.archive(self.output)
        return self.output / "ccf-private-handover.tar"

    def test_roundtrip_captures_committed_wal_and_excludes_credentials(self):
        path = self.make_archive()
        with tarfile.open(path) as tar:
            names = tar.getnames()
            self.assertIn("metadata/current-source.bundle", names)
            self.assertIn("paper_v2/results/fixture/record.json", names)
            self.assertFalse(any(n.endswith((".env", ".key", "-wal", "-shm")) for n in names))
            recovered = self.base / "recovered.sqlite"
            recovered.write_bytes(tar.extractfile(handover.DB.as_posix()).read())
        with sqlite3.connect(recovered) as db:
            self.assertEqual(db.execute("SELECT id FROM ccf_instances").fetchall(), [("task-in-wal",)])
        self.assertEqual(self.db.execute("SELECT id FROM ccf_instances").fetchall(), [("task-in-wal",)])
        self.assertTrue((self.output / "VERIFIED.json").is_file())

    def test_tampered_archive_fails_and_clears_old_success_marker(self):
        path = self.make_archive()
        with path.open("r+b") as handle:
            handle.seek(1024)
            handle.write(b"tampered")
        with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
            handover.verify(self.output)
        self.assertFalse((self.output / "VERIFIED.json").exists())

    def test_member_hash_checked_even_with_matching_archive_hash(self):
        self.make_archive()
        manifest_path = self.output / "package_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["members"][0]["sha256"] = hashlib.sha256(b"wrong-content").hexdigest()
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(RuntimeError, "Member checksum mismatch"):
            handover.verify(self.output)

    def test_dirty_source_rejected_and_existing_directory_preserved(self):
        readme = self.root / "README.md"
        readme.write_text("uncommitted work\n")
        with self.assertRaisesRegex(RuntimeError, "Commit tracked source changes"):
            handover.archive(self.output)
        with self.assertRaises(FileExistsError):
            handover.new_directory(self.output)
        self.assertEqual(readme.read_text(), "uncommitted work\n")


if __name__ == "__main__":
    unittest.main()
