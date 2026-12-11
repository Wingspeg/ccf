#!/usr/bin/env python3
"""cross_block_consistency.py
=============================

Check that a method produces the same assignment in several blocks.

Why this is a meaningful check
------------------------------
The cabin-free ablation (`no_cabin`) disables the cabin component of the
placement cost and, with it, the whole cabin-grouping step, so its result
does not depend on the cabin policy or on the communication assumptions of
the block it runs in.  The three reserved-holdout blocks differ exactly in
those two things:

    replay_v3_holdout_commguard_m001   cabin policy comm_guard, 1 GiB per pair
    replay_v3_holdout_legacy_mean      cabin policy legacy_mean, 1 GiB per pair
    replay_v3_holdout_zero_comm        cabin policy comm_guard, 0 bytes per pair

If the cabin-free assignment differs between them, then some part of the
placement still depends on the cabin configuration, and the zero-communication
equivalence that Section 6 relies on does not hold for the whole engine.

The comparison is per case, on the full assignment table: machine, cabin,
start time, finish time, decision time and rejection reason, for every task.

Usage
-----
    python3 cross_block_consistency.py \
        --method no_cabin \
        --block commguard=../results/replay_v3_holdout_commguard_m001 \
        --block legacy=../results/replay_v3_holdout_legacy_mean \
        --block zerocomm=../results/replay_v3_holdout_zero_comm \
        --output ../results/suite_analysis/cross_block_no_cabin.json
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


def case_key(path, root):
    """(window, privacy, factor) of a case directory, relative to its block."""
    data = json.loads((path/"metrics.json").read_text())
    parts = path.relative_to(root).parts
    window = data.get("window") or parts[0]
    return (window, data["privacy_scenario"], float(data["deadline_factor"]))


def collect(root, method):
    """{(window, privacy, factor): (case_dir, rows)} for one method."""
    root = Path(root)
    out = {}
    for assignments in sorted(root.glob(f"**/{method}/assignments.csv")):
        case_dir = assignments.parent
        out[case_key(case_dir, root)] = (case_dir, load_rows(assignments))
    return out


def compare(left_rows, right_rows):
    result = dict(rows_left=len(left_rows), rows_right=len(right_rows),
                  differing_tasks=0,
                  differences={column: 0 for column in COMPARE_COLUMNS})
    if len(left_rows) != len(right_rows):
        result["row_count_mismatch"] = True
        return result
    for left, right in zip(left_rows, right_rows):
        if any(left.get(column) != right.get(column) for column in COMPARE_COLUMNS):
            result["differing_tasks"] += 1
            for column in COMPARE_COLUMNS:
                if left.get(column) != right.get(column):
                    result["differences"][column] += 1
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="no_cabin")
    parser.add_argument("--block", action="append", required=True,
                        help="label=path (repeatable, at least two)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    blocks = []
    for item in args.block:
        label, _, path = item.partition("=")
        blocks.append((label, Path(path)))
    if len(blocks) < 2:
        raise SystemExit("need at least two blocks to compare")

    collected = {label: collect(path, args.method) for label, path in blocks}
    base_label, base_root = blocks[0]
    base = collected[base_label]

    comparisons = []
    identical_pairs = 0
    total_pairs = 0
    for label, root in blocks[1:]:
        other = collected[label]
        common = sorted(set(base) & set(other))
        for key in common:
            left_dir, left_rows = base[key]
            right_dir, right_rows = other[key]
            outcome = compare(left_rows, right_rows)
            outcome["case"] = str(key)
            outcome["left_block"] = base_label
            outcome["right_block"] = label
            outcome["left_sha256"] = digest(left_dir/"assignments.csv")
            outcome["right_sha256"] = digest(right_dir/"assignments.csv")
            comparisons.append(outcome)
            total_pairs += 1
            if outcome["differing_tasks"] == 0:
                identical_pairs += 1

    missing = {label: sorted(set(base) - set(collected[label])) for label, _ in blocks[1:]}
    report = dict(
        method=args.method,
        blocks={label: str(path) for label, path in blocks},
        cases_per_block={label: len(collected[label]) for label, _ in blocks},
        cases_missing_in_other_block={k: v for k, v in missing.items() if v},
        pairs_compared=total_pairs,
        pairs_identical=identical_pairs,
        all_identical=(identical_pairs == total_pairs and total_pairs > 0),
        total_differing_tasks=sum(case["differing_tasks"] for case in comparisons),
        comparisons=comparisons,
    )
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({key: report[key] for key in
                      ("method", "cases_per_block", "pairs_compared",
                       "pairs_identical", "all_identical",
                       "total_differing_tasks")}, indent=2))
    return 0 if report["all_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
