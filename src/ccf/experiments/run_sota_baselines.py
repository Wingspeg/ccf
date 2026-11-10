"""
Run SOTA baselines (Rubick MLSys 2025, Espresso INFOCOM 2025) on CCF dataset.

Usage:
    python run_sota_baselines.py --inputs data/smart_sampled_500k --output results/sota_baselines
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

from ccf.scheduling.audit_fused_scheduler import audit
from ccf.scheduling.ccf_replay_v2 import load_csv
from ccf.data.continuous_fused_input import prepare_continuous
from ccf.scheduling.fused_scheduler import Model
from ccf.baselines.sota_baselines import rubick_schedule, espresso_schedule


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_method(method_name, schedule_fn, tasks, machines, training, model):
    """Run a single SOTA method and return results."""
    print(f"\n{'='*60}")
    print(f"Running {method_name}...")
    print(f"{'='*60}")

    started = time.monotonic()
    rows = schedule_fn(tasks, machines, model)
    elapsed = time.monotonic() - started

    print(f"{method_name} completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Scheduled {len([r for r in rows if r['status'] == 'scheduled'])} tasks")
    print(f"Rejected {len([r for r in rows if r['status'] == 'rejected'])} tasks")

    return rows, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, help="Input data directory")
    parser.add_argument("--output", required=True, help="Output results directory")
    parser.add_argument("--methods", nargs="+", default=["rubick", "espresso"],
                       choices=["rubick", "espresso"],
                       help="SOTA methods to run")
    args = parser.parse_args()

    root = Path(args.inputs)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading data...")
    training = load_csv(root / "training.csv")
    tasks, machines = prepare_continuous(root)
    print(f"Loaded {len(tasks)} tasks, {len(machines)} machines")

    # Use the improved Ours model for fair comparison
    model = Model(max_wait=300, tee_time_factor=1.1, tee_memory_extra=1,
                  intra_pair_time=0.1, inter_pair_time=1, shared_time_scale=300,
                  static_reserve=0.5, graph_weight=2.0, behavior_weight=0.5, cabin_weight=2.0)

    methods = {
        "rubick": rubick_schedule,
        "espresso": espresso_schedule,
    }

    results = {}
    for method_name in args.methods:
        schedule_fn = methods[method_name]
        rows, elapsed = run_method(method_name, schedule_fn, tasks, machines, training, model)

        # Audit
        print(f"\nAuditing {method_name}...")
        metrics = audit(tasks, machines, rows, model)

        # Write results
        case_dir = output / method_name
        case_dir.mkdir(exist_ok=True)

        result_file = case_dir / "assignments.csv"
        with result_file.open("w", newline="", encoding="utf-8") as f:
            fieldnames = sorted({k for row in rows for k in row})
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        complete_data = {
            "method": method_name,
            "tasks": len(rows),
            "machines": len(machines),
            "metrics": metrics,
            "assignments_sha256": sha(result_file),
            "audit": "passed",
            "elapsed_seconds": elapsed,
            "elapsed_formatted": f"{elapsed/60:.1f} minutes",
        }
        (case_dir / "complete.json").write_text(
            json.dumps(complete_data, indent=2, allow_nan=False) + "\n"
        )

        results[method_name] = complete_data
        print(f"\n{method_name} results saved to {case_dir}")

        # Print key metrics
        scheduled = [r for r in rows if r["status"] == "scheduled"]
        rejected = [r for r in rows if r["status"] == "rejected"]
        if scheduled:
            avg_wait = sum(r.get("start_time", 0) - r["release"] for r in scheduled) / len(scheduled)
            total_comm = sum(r.get("communication_time", 0) for r in scheduled)
            print(f"\nKey metrics for {method_name}:")
            print(f"  Rejection rate: {len(rejected)/len(rows)*100:.2f}%")
            print(f"  Avg wait time: {avg_wait:.3f}")
            print(f"  Total communication: {total_comm:.0f}")

    # Write summary
    summary_file = output / "summary.json"
    summary_file.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"\n{'='*60}")
    print(f"All SOTA baselines completed!")
    print(f"Summary saved to {summary_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
