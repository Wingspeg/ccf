#!/usr/bin/env python3
"""prose_facts.py
===============

Print the numbers that the manuscript prose refers to, in sentence-ready
form, so that no number in the text is hand-typed.

The tables are generated from the archived metrics by `make_paper_tables.py`;
the prose quotes the same quantities.  This script computes them the same
way and prints them, so the two can be checked against each other.

Usage
-----
    python3 prose_facts.py \
        --block main=../results/replay_v3_main_commguard_m001 \
        --block legacy=../results/replay_v3_main_legacy_mean \
        --block zero=../results/replay_v3_main_zero_comm

Every printed line is of the form

    <key>: <value> [<value>] ...

and the value order is printed in the legend above each group.
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import json
import statistics
from pathlib import Path


METRICS = [
    ("sla_failure_rate", 100.0, 3, "SLA failure rate (%)"),
    ("mean_wait_time", 1.0, 2, "mean wait (s)"),
    ("cabin_locality", 1.0, 3, "cabin locality"),
    ("cross_cabin_pairs", 1.0, 0, "cross-cabin pairs"),
    ("comm_seconds_total", 1e-4, 1, "modelled comm (1e4 s)"),
    ("mean_job_makespan_with_comm", 1.0, 1, "job makespan incl. comm (s)"),
    ("high_security_violation_rate", 100.0, 2, "high-security viol. rate (%)"),
]


def load_block(root):
    root = Path(root)
    rows = {}
    for path in sorted(root.glob("**/metrics.json")):
        data = json.loads(path.read_text())
        parts = path.relative_to(root).parts
        window = data.get("window") or (parts[0] if parts else "")
        rows[(window, data["privacy_scenario"], float(data["deadline_factor"]),
               data["method"])] = data
    return rows


def index(rows, method, privacy, factor):
    return {key[:3]: data for key, data in rows.items()
            if key[3] == method and key[1] == privacy and abs(key[2]-factor) < 1e-9}


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def fmt(mean, std, multiplier, digits):
    text = f"{mean*multiplier:,.{digits}f}"
    if std:
        text += f" ({std*multiplier:,.{digits}f})"
    return text


def describe(label, values_by_metric):
    """values_by_metric: metric -> list of per-window values."""
    parts = []
    for metric, multiplier, digits, header in METRICS:
        mean, std = stats(values_by_metric.get(metric, []))
        if mean is None:
            parts.append("--")
        else:
            parts.append(fmt(mean, std, multiplier, digits))
    print(f"  {label}")
    for (metric, multiplier, digits, header), text in zip(METRICS, parts):
        print(f"      {header:<30} {text}")
    return parts


def delta(left, right, metric):
    """Paired within-window difference left - right."""
    values = []
    for key, data in left.items():
        other = right.get(key)
        if other is None:
            continue
        a, b = data.get(metric), other.get(metric)
        if a is not None and b is not None:
            values.append(a-b)
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", action="append", required=True)
    parser.add_argument("--privacy", default="high")
    parser.add_argument("--factor", type=float, default=1.0)
    args = parser.parse_args()

    blocks = {}
    for item in args.block:
        label, _, path = item.partition("=")
        rows = load_block(path)
        if rows:
            blocks[label] = rows
    if not blocks:
        raise SystemExit("no readable block")

    privacy, factor = args.privacy, args.factor
    print(f"=== absolute values, privacy={privacy}, deadline factor={factor} ===")

    absolute = {}
    for label, rows in blocks.items():
        for method in sorted({key[3] for key in rows}):
            sub = index(rows, method, privacy, factor)
            if not sub:
                continue
            values = {metric: [d.get(metric) for d in sub.values()] for metric, *_ in METRICS}
            absolute[(label, method)] = values
            describe(f"{label} / {method}", values)

    print(f"\n=== paired differences (within window) ===")
    comparisons = []
    # Every block that carries both policies gets its own same-block
    # comparison, so that a block at a different scale is not read through
    # the numbers of another block.
    for label in blocks:
        methods = {key[3] for key in blocks[label]}
        if "ccf_full" in methods and "no_cabin" in methods:
            comparisons.append((f"{label}: guarded - no_cabin (same block)",
                                (label, "ccf_full"), (label, "no_cabin")))
    comparisons += [
        ("guarded - legacy (cross block)", ("main", "ccf_full"), ("legacy", "ccf_full")),
        ("guarded - legacy (holdout cross block)", ("holdout", "ccf_full"),
         ("holdlegacy", "ccf_full")),
        ("legacy - no_cabin (cross block)", ("legacy", "ccf_full"), ("main", "no_cabin")),
        ("legacy - no_cabin (holdout cross block)", ("holdlegacy", "ccf_full"),
         ("holdout", "no_cabin")),
        ("guarded - no_cabin (zero-comm block)", ("zero", "ccf_full"), ("zero", "no_cabin")),
        ("guarded(1GiB) - no_cabin(1GiB) (cross block)", ("main", "ccf_full"),
         ("zero", "no_cabin")),
        ("legacy(1GiB) - no_cabin(1GiB) (cross block)", ("legacy", "ccf_full"),
         ("zero", "no_cabin")),
    ]
    for name, (la, ma), (lb, mb) in comparisons:
        if la not in blocks or lb not in blocks:
            continue
        left = index(blocks[la], ma, privacy, factor)
        right = index(blocks[lb], mb, privacy, factor)
        if not left or not right:
            continue
        values = {metric: delta(left, right, metric) for metric, *_ in METRICS}
        describe(name, values)

    print(f"\n=== relative changes ===")
    for name, (la, ma), (lb, mb) in comparisons:
        if la not in blocks or lb not in blocks:
            continue
        left = index(blocks[la], ma, privacy, factor)
        right = index(blocks[lb], mb, privacy, factor)
        if not left or not right:
            continue
        for metric, multiplier, digits, header in METRICS:
            d = delta(left, right, metric)
            b = [data.get(metric) for data in right.values()
                 if data.get(metric) is not None]
            if not d or not b:
                continue
            base = statistics.mean(b)
            if base:
                change = 100.0*statistics.mean(d)/base
                print(f"  {name}: {header} {change:+.2f}%")

    # The mean difference can be carried by one window.  The sign count says
    # how many of the five windows agree with it, which is the difference
    # between a result and an artefact of a single heavy window.
    print(f"\n=== per-window sign counts (left minus right) ===")
    for name, (la, ma), (lb, mb) in comparisons:
        if la not in blocks or lb not in blocks:
            continue
        left = index(blocks[la], ma, privacy, factor)
        right = index(blocks[lb], mb, privacy, factor)
        if not left or not right:
            continue
        parts = []
        for metric, multiplier, digits, header in METRICS:
            d = delta(left, right, metric)
            if not d:
                continue
            positive = sum(1 for v in d if v > 0)
            negative = sum(1 for v in d if v < 0)
            parts.append(f"{header.split('(')[0].strip()}: +{positive}/-{negative}")
        if parts:
            print(f"  {name}")
            for part in parts:
                print(f"      {part}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
