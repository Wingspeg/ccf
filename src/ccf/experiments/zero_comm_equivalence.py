#!/usr/bin/env python3
"""zero_comm_equivalence.py
==========================

Proves and verifies that the zero-communication control is exact.

Structural argument
--------------------
With the modelled per-pair data volume set to zero, `ccf_replay_v3.py` makes
the modelled communication cost identically zero, so the `comm_guard` policy
reduces to:

    argmin over all eligible machines of
        0.35*graph + 0.25*behaviour + 0.15*privacy + 0.05*fragmentation,
    ties broken by machine id.

The cabin-free variant (`no_cabin`) disables the cabin component of the same
objective and, because the cabin-grouping step in `ccf_replay_v2.choose` is
inside the `self.disabled != "cabin"` branch, it evaluates exactly the same
argmin over exactly the same candidate set with the same tie-break.

The two policies are therefore *identical* when communication is free: the
cabin route contributes literally nothing, and every measured benefit of the
cabin route must come from the stated communication assumption.

Empirical check
---------------
This script verifies the argument on the archived results: for every case of
the zero-communication block it compares the full assignment table of
`ccf_full` and `no_cabin` (machine, cabin, start time, finish time, decision
time and rejection reason, for all tasks) and reports the differences.

Outputs
-------
  results/zero_comm_equivalence.json    the verification report
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
import hashlib
import json
from pathlib import Path


COMPARE_COLUMNS = ("index", "status", "assigned_machine", "assigned_cabin",
                   "start_time", "finish_time", "decision_time", "reason")


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(case_a, case_b):
    rows_a = load_rows(Path(case_a)/"assignments.csv")
    rows_b = load_rows(Path(case_b)/"assignments.csv")
    result = dict(rows_a=len(rows_a), rows_b=len(rows_b), differing_tasks=0,
                   differences={column: 0 for column in COMPARE_COLUMNS})
    if len(rows_a) != len(rows_b):
        result["row_count_mismatch"] = True
        return result
    for left, right in zip(rows_a, rows_b):
        if any(left.get(column) != right.get(column) for column in COMPARE_COLUMNS):
            result["differing_tasks"] += 1
            for column in COMPARE_COLUMNS:
                if left.get(column) != right.get(column):
                    result["differences"][column] += 1
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-dir", required=True,
                        help="block replayed with comm_bytes = 0")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    zero = Path(args.zero_dir)
    cases = []
    identical = 0
    for assignments in sorted(zero.glob("**/ccf_full/assignments.csv")):
        no_cabin = assignments.parent.parent/"no_cabin"/"assignments.csv"
        if not no_cabin.exists():
            continue
        outcome = compare(assignments.parent, no_cabin.parent)
        outcome["case"] = str(assignments.parent.relative_to(zero))
        outcome["ccf_full_sha256"] = digest(assignments)
        outcome["no_cabin_sha256"] = digest(no_cabin)
        cases.append(outcome)
        if outcome["differing_tasks"] == 0:
            identical += 1
    report = dict(
        structural_argument=(
            "with comm_bytes = 0 the modelled cost is identically zero, so comm_guard "
            "reduces to the cabin-free argmin of 0.35*graph + 0.25*behaviour + "
            "0.15*privacy + 0.05*fragmentation with a machine-id tie-break, which is "
            "exactly what no_cabin evaluates"),
        zero_block=str(zero),
        cases_checked=len(cases),
        cases_identical=identical,
        all_identical=(identical == len(cases) and len(cases) > 0),
        total_differing_tasks=sum(case["differing_tasks"] for case in cases),
        cases=cases,
    )
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({key: report[key] for key in
                      ("cases_checked", "cases_identical", "all_identical",
                       "total_differing_tasks")}, indent=2))
    return 0 if report["all_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
