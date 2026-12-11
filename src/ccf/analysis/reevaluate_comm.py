#!/usr/bin/env python3
"""reevaluate_comm.py
====================

Re-evaluate a saved replay under a different communication assumption.

The replay writes `assignments.csv` for every case, so the *placement* can be
re-scored under any communication assumption without re-running the
simulation.  This is what makes the zero-communication control exact rather
than approximate:

    the placement produced when communication is free (comm_bytes = 0) can be
    scored under the stated 1 GiB assumption, which shows directly how much
    communication that placement would have incurred.

Only the derived communication metrics change; acceptance, waiting, deadline
misses and privacy violations are properties of the placement and are copied
from the original metrics.json unchanged.

Usage
-----
    python3 reevaluate_comm.py \
        --case paper_v2/results/replay_v3_main_zero_comm/window_00/high/df1/b0_w0/ccf_full \
        --comm-bytes 1073741824 --intra-bps 1000000000 --inter-bps 100000000
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
import json
from pathlib import Path

from ccf.scheduling import ccf_replay_v3 as v3


def _number(row, key, default=None):
    value = row.get(key)
    if value in (None, ""):
        return default
    return float(value)


def load_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            release = _number(row, "release")
            # Rejected tasks have no start or finish time; the replay records
            # the decision time instead.  Only scheduled rows contribute to
            # the derived communication metrics.
            start = _number(row, "start_time", release)
            finish = _number(row, "finish_time", _number(row, "decision_time", release))
            rows.append({
                "status": row["status"],
                "job_name": row["job_name"],
                "assigned_cabin": row["assigned_cabin"],
                "assigned_machine": row["assigned_machine"],
                "release": release,
                "start_time": start,
                "finish_time": finish,
                "deadline": _number(row, "deadline", release),
                "duration": _number(row, "duration", 0.0),
                "high_security": row["high_security"] in ("True", "true", "1"),
                "trusted": row["trusted"] in ("True", "true", "1"),
                "cpu": _number(row, "cpu", 0.0),
                "memory": _number(row, "memory", 0.0),
                "gpu": _number(row, "gpu", 0.0),
                "canonical_objective_total": _number(row, "canonical_objective_total", 0.0),
                "reason": row.get("reason", ""),
            })
    return rows


def load_machines(path):
    machines = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            machines.append({
                "machine_id": row["machine_id"],
                "cabin": row["cabin"],
                "cpu": float(row["cpu"]),
                "memory": float(row["memory"]),
                "gpu": float(row["gpu"]),
            })
    return machines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True,
                        help="directory containing assignments.csv and metrics.json")
    parser.add_argument("--machines", required=True)
    parser.add_argument("--comm-bytes", type=float, required=True)
    parser.add_argument("--intra-bps", type=float, default=1e9)
    parser.add_argument("--inter-bps", type=float, default=1e8)
    parser.add_argument("--output", default="", help="optional path for a JSON report")
    args = parser.parse_args()

    case = Path(args.case)
    rows = load_rows(case/"assignments.csv")
    machines = load_machines(args.machines)
    original = json.loads((case/"metrics.json").read_text())
    metrics = v3.evaluate_v3(rows, machines, original.get("elapsed_seconds", 0.0),
                              comm_bytes=args.comm_bytes, intra_bps=args.intra_bps,
                              inter_bps=args.inter_bps)
    report = {
        "case": str(case),
        "original_comm_bytes": original.get("comm_model", {}).get("bytes_per_pair"),
        "reevaluated_comm_bytes": args.comm_bytes,
        "intra_bps": args.intra_bps,
        "inter_bps": args.inter_bps,
        "placement_unchanged": {
            "scheduled_tasks": metrics["scheduled_tasks"],
            "rejected_tasks": metrics["rejected_tasks"],
            "sla_failure_rate": metrics["sla_failure_rate"],
            "mean_wait_time": metrics["mean_wait_time"],
            "cabin_locality": metrics["cabin_locality"],
        },
        "derived": {
            "cross_cabin_pairs": metrics["cross_cabin_pairs"],
            "same_cabin_pairs": metrics["same_cabin_pairs"],
            "comm_seconds_total": metrics["comm_seconds_total"],
            "mean_job_makespan_with_comm": metrics["mean_job_makespan_with_comm"],
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
