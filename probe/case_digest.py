#!/usr/bin/env python3
"""One-line digest of a finished case, used to compare a first run with a second.

Prints "<recorded_sha256> <actual_sha256> <rejected>" so a comparison covers
three things at once: what complete.json claims, what assignments.csv actually
hashes to, and the headline number. Prints nothing when the case cannot be read,
which the caller treats as "no digest".
"""

import hashlib
import json
import sys
from pathlib import Path


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) < 2:
        print("usage: case_digest.py <case dir>", file=sys.stderr)
        return 2
    case = Path(sys.argv[1])
    complete = case / "complete.json"
    assignments = case / "assignments.csv"
    if not complete.exists() or not assignments.exists():
        return 1
    try:
        data = json.loads(complete.read_text())
        actual = file_sha256(assignments)
    except (json.JSONDecodeError, OSError):
        return 1
    recorded = data.get("assignments_sha256") or "none"
    rejected = ((data.get("metrics") or {}).get("all") or {}).get("rejected")
    print(f"{recorded} {actual} {rejected}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
