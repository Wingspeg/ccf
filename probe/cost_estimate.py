#!/usr/bin/env python3
"""Cost estimate for a second (verification) pass over the revision chain.

Reads complete.json for every cell and prints the measured wall time of the
first run, so the verification queue can be sized from what the cells actually
cost instead of a guess. Cells that never finished report MISSING.
"""

import json
import sys
from pathlib import Path

WAVES = ["m66_05", "m66_15", "e1_medium", "e2_seed1", "e2_seed2", "e3_as05"]
METHODS = [
    "ours",
    "secure_load",
    "secure_first_fit",
    "secure_random_fit",
    "secure_locality",
    "rubick",
    "espresso",
]


def elapsed_seconds(data):
    for key in ("elapsed_seconds", "elapsed", "runtime_seconds"):
        v = data.get(key)
        if v is None:
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return None


def main():
    base = Path(sys.argv[1])
    waves = sys.argv[2:] or WAVES
    total = 0.0
    unknown = 0
    for wave in waves:
        for method in METHODS:
            case = base / wave / "window_00" / method
            f = case / "complete.json"
            if not f.exists():
                print(f"{wave:10s} {method:20s} MISSING")
                unknown += 1
                continue
            data = json.loads(f.read_text())
            el = elapsed_seconds(data)
            sha = str(data.get("assignments_sha256") or "")[:12]
            audit = data.get("audit")
            if el is None:
                print(f"{wave:10s} {method:20s} audit={audit} elapsed=? sha={sha}")
                unknown += 1
                continue
            total += el
            print(
                f"{wave:10s} {method:20s} audit={audit} "
                f"elapsed={el / 60:8.1f}min sha={sha}"
            )
    print(f"TOTAL {total / 3600:.2f} core-hours, unknown={unknown}")


if __name__ == "__main__":
    main()
