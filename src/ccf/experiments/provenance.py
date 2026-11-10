"""Record the source files used by an experiment."""
import hashlib
from pathlib import Path


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }
