#!/usr/bin/env python3
"""Dump one line per finished case so the experiment record can be written from
measured values instead of recollection.

Reads complete.json, which both the FusedReplay runner and the SOTA runner
write, so the seven methods can be compared through a single field set.
"""

import json
import sys
from pathlib import Path

METHODS = [
    "ours",
    "secure_load",
    "secure_first_fit",
    "secure_random_fit",
    "secure_locality",
    "rubick",
    "espresso",
]


def cell(case):
    """Return a flat dict of the numbers worth recording for one case."""
    complete = case / "complete.json"
    if not complete.exists():
        return None
    try:
        data = json.loads(complete.read_text())
    except (json.JSONDecodeError, OSError):
        return None

    metrics = data.get("metrics") or {}
    allm = metrics.get("all") or {}
    sens = metrics.get("sensitive") or {}
    ordi = metrics.get("ordinary") or {}

    def num(d, key):
        v = d.get(key)
        return None if v is None else round(float(v), 3)

    return {
        "audit": data.get("audit"),
        "tasks": data.get("tasks"),
        "rejected": num(allm, "rejected"),
        "mean_wait": num(allm, "mean_accepted_wait"),
        "p95_wait": num(allm, "p95_accepted_wait"),
        "rejected_sensitive": num(sens, "rejected"),
        "rejected_ordinary": num(ordi, "rejected"),
        "outages": data.get("machine_outages"),
        "aborted": data.get("aborted_placements"),
        "sha12": (data.get("assignments_sha256") or "")[:12],
        "elapsed": data.get("elapsed_formatted"),
    }


def main():
    base = Path(sys.argv[1])
    waves = sys.argv[2:]

    for wave in waves:
        for method in METHODS:
            case = base / wave / "window_00" / method
            row = cell(case)
            if row is None:
                print(f"{wave}\t{method}\tMISSING")
                continue
            print(
                f"{wave}\t{method}\t{row['audit']}\t{row['tasks']}\t"
                f"{row['rejected']}\t{row['mean_wait']}\t{row['p95_wait']}\t"
                f"{row['rejected_sensitive']}\t{row['rejected_ordinary']}\t"
                f"{row['outages']}\t{row['aborted']}\t{row['sha12']}\t{row['elapsed']}"
            )


if __name__ == "__main__":
    main()
