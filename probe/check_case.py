"""Validate one experiment case directory.

A case counts as usable only when its own records agree with each other: the run
finished, its audit passed, and the assignments file on disk is the file the run
claims to have written. The last check is the one that matters on a machine
without ECC memory, where a silent bit flip inside a *completed* run would
otherwise pass unnoticed -- a crash loses a column and is obvious, a corrupted
result produces a wrong number in the paper and is not.

Usage: python3 check_case.py <case-dir>
Exits 0 when the case is usable, 1 otherwise, printing the reason either way.
"""

import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check(case):
    """Return (usable, reason) for one case directory."""
    case = Path(case)

    complete = case / "complete.json"
    if not complete.exists():
        return False, "no complete.json"
    try:
        data = json.loads(complete.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        return False, f"complete.json unreadable: {exc}"

    if data.get("audit") != "passed":
        return False, f"audit={data.get('audit')!r}"

    result = case / "assignments.csv"
    if not result.exists():
        return False, "no assignments.csv"
    recorded = data.get("assignments_sha256")
    if not recorded:
        return False, "complete.json records no assignments_sha256"
    actual = sha(result)
    if actual != recorded:
        return False, f"assignments.csv hash {actual[:12]} != recorded {recorded[:12]}"

    if not (case / "protocol.json").exists():
        return False, "no protocol.json"

    return True, "ok"


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    case = sys.argv[1]
    usable, reason = check(case)
    print(f"{'OK ' if usable else 'BAD'} {case} {reason}")
    return 0 if usable else 1


if __name__ == "__main__":
    sys.exit(main())
