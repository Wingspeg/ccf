#!/usr/bin/env python3
"""analyze_v3_suite.py
=====================

Cross-block analysis of the v3 replay matrices.

`run_paper_v3.py` summarises one output directory at a time.  The claims the
paper has to make, however, compare *blocks*: the frozen default policy
against the previous default policy, the zero-communication control, the
original (100% machine) scale, and the reserved holdout.  This script reads
several directories at once and emits

  suite_blocks_summary.csv    per (block, privacy, factor, method) means/stds
  suite_paired_vs_nocabin.csv paired, window-by-window deltas against No-Cabin
  suite_policy_paired.csv     paired deltas between blocks (same window)

Pairing is by time window: the same chronological window of the same input set
is replayed under every method and every block, so a difference between two
blocks is a difference in the algorithm/assumption, not in the data.

The statistical unit is the disjoint chronological window.  The 95% CI is
descriptive only: windows are consecutive slices of one trace and may be
temporally dependent, so no significance claim is made.
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


METRICS = ("sla_failure_rate", "deadline_violation_rate", "schedule_success_rate",
           "mean_wait_time", "mean_flow_time", "cabin_locality",
           "cross_cabin_pairs", "same_cabin_pairs", "same_job_pairs",
           "comm_seconds_total", "comm_seconds_barrier_total",
           "mean_job_makespan_with_comm", "privacy_violation_rate",
           "cpu_utilization", "memory_utilization", "gpu_utilization",
           "rejected_tasks", "scheduled_tasks")


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return dict(mean=None, std=None, ci95_low=None, ci95_high=None, n=0)
    mean = statistics.mean(values)
    if len(values) == 1:
        return dict(mean=mean, std=0.0, ci95_low=mean, ci95_high=mean, n=1)
    std = statistics.stdev(values)
    half = 1.96*std/math.sqrt(len(values))
    return dict(mean=mean, std=std, ci95_low=mean-half, ci95_high=mean+half, n=len(values))


def load_block(root):
    """Read every metrics.json under a result directory."""
    root = Path(root)
    rows = {}
    if not root.exists():
        return rows
    for path in sorted(root.glob("**/metrics.json")):
        data = json.loads(path.read_text())
        # v3 layout: <window>/<privacy>/df<factor>/<comm_label>/<method>/metrics.json
        parts = path.relative_to(root).parts
        window = data.get("window", parts[0] if parts else "")
        comm_label = data.get("comm_label")
        if comm_label is None:
            comm_label = parts[3] if len(parts) >= 5 else ""
        key = (window, data["privacy_scenario"], data["deadline_factor"],
               comm_label, data["method"])
        rows[key] = data
    return rows


def block_settings(root):
    protocol = Path(root)/"protocol.json"
    if not protocol.exists():
        return {}
    data = json.loads(protocol.read_text())
    return dict(cabin_policy=data.get("cabin_policy"), guard_margin=data.get("guard_margin"),
                machine_fraction=data.get("machine_fraction"), comm_bytes=data.get("comm_bytes"),
                comm_weights=data.get("comm_weights"), intra_bps=data.get("intra_bps"),
                inter_bps=data.get("inter_bps"), max_wait_factor=data.get("max_wait_factor"),
                arrival_scale=data.get("arrival_scale"), version=data.get("version"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", action="append", required=True,
                        help="label=path (repeatable)")
    parser.add_argument("--reference", default="no_cabin",
                        help="method used as the paired reference (default no_cabin)")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    blocks = []
    for item in args.block:
        label, _, path = item.partition("=")
        blocks.append((label, Path(path).resolve()))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    loaded = {label: load_block(path) for label, path in blocks}

    # ---- 1. per-block summary -------------------------------------------
    summary = []
    grouped = {}
    for label, rows in loaded.items():
        for (window, privacy, factor, comm_label, method), data in rows.items():
            grouped.setdefault((label, privacy, factor, comm_label, method), []).append((window, data))
    for (label, privacy, factor, comm_label, method), items in sorted(grouped.items()):
        row = dict(block=label, privacy=privacy, deadline_factor=factor,
                   comm_label=comm_label, method=method, windows=len(items))
        for metric in METRICS:
            for stat, value in stats([d.get(metric) for _, d in items]).items():
                row[f"{metric}_{stat}"] = value
        summary.append(row)
    write_csv(output/"suite_blocks_summary.csv", summary)

    # ---- 2. paired deltas against the reference method -------------------
    paired = []
    for label, rows in loaded.items():
        keys = {(privacy, factor, comm_label, method)
                for (window, privacy, factor, comm_label, method) in rows}
        for privacy, factor, comm_label, method in sorted(keys):
            if method == args.reference:
                continue
            windows = sorted(w for (w, p, f, c, m) in rows
                             if (p, f, c, m) == (privacy, factor, comm_label, method))
            deltas = {metric: [] for metric in METRICS}
            for window in windows:
                left = rows[(window, privacy, factor, comm_label, method)]
                right = rows.get((window, privacy, factor, comm_label, args.reference))
                if right is None:
                    continue
                for metric in METRICS:
                    a, b = left.get(metric), right.get(metric)
                    if a is not None and b is not None:
                        deltas[metric].append(a-b)
            row = dict(block=label, privacy=privacy, deadline_factor=factor,
                       comm_label=comm_label, method=method, reference=args.reference,
                       direction="method minus reference, paired by time window",
                       paired_windows=len(deltas["sla_failure_rate"]))
            for metric, values in deltas.items():
                for stat, value in stats(values).items():
                    row[f"{metric}_delta_{stat}"] = value
            paired.append(row)
    write_csv(output/"suite_paired_vs_nocabin.csv", paired)

    # ---- 3. paired deltas between blocks --------------------------------
    if len(blocks) >= 2:
        cross = []
        base_label = blocks[0][0]
        base = loaded[base_label]
        for other_label, _ in blocks[1:]:
            other = loaded[other_label]
            base_index = index_without_comm_label(base)
            other_index = index_without_comm_label(other)
            common = set(base_index) & set(other_index)
            groups = {}
            for key in common:
                window, privacy, factor, method = key
                groups.setdefault((privacy, factor, method), []).append(key)
            for (privacy, factor, method), keys in sorted(groups.items()):
                deltas = {metric: [] for metric in METRICS}
                for key in keys:
                    a = other_index[key]
                    b = base_index[key]
                    for metric in METRICS:
                        x, y = a.get(metric), b.get(metric)
                        if x is not None and y is not None:
                            deltas[metric].append(x-y)
                row = dict(base_block=base_label, other_block=other_label,
                           privacy=privacy, deadline_factor=factor, method=method,
                           direction="other minus base, paired by time window",
                           paired_windows=len(deltas["sla_failure_rate"]))
                for metric, values in deltas.items():
                    for stat, value in stats(values).items():
                        row[f"{metric}_delta_{stat}"] = value
                cross.append(row)
        write_csv(output/"suite_policy_paired.csv", cross)

    manifest = dict(blocks=[dict(label=label, path=str(path),
                                 cases=len(rows),
                                 settings=block_settings(path))
                            for label, path in blocks for rows in [loaded[label]]],
                    reference=args.reference,
                    statistical_unit="disjoint chronological window; CI descriptive only",
                    note="no significance test: windows may be temporally dependent")
    (output/"suite_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps({label: len(rows) for label, rows in loaded.items()}, indent=2))
    print(f"wrote {output}/suite_blocks_summary.csv, suite_paired_vs_nocabin.csv, "
          f"suite_policy_paired.csv")


def index_without_comm_label(rows):
    """(window, privacy, factor, method) -> metrics, for cross-block pairing.

    The communication label is dropped on purpose: the blocks under comparison
    differ *in* their communication assumption (1 GiB vs 0 bytes, different
    cabin policy), so the label cannot be part of the pairing key.  It is
    asserted that every block carries exactly one label, otherwise the pairing
    would be ambiguous and the block is rejected.
    """
    labels = {key[3] for key in rows}
    if len(labels) > 1:
        raise SystemExit(f"cross-block pairing needs a single comm label, found {sorted(labels)}")
    index = {}
    for (window, privacy, factor, comm_label, method), data in rows.items():
        index[(window, privacy, factor, method)] = data
    return index


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
