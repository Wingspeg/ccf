"""
Run ablation study variants for Ours method.

Ablation variants:
- ours: Full Ours method (baseline for comparison)
- ours_no_graph: Remove graph opportunity loss (graph_weight=0)
- ours_no_behavior: Remove behavior prediction (behavior_weight=0)
- ours_no_cabin: Remove cabin state and communication (cabin_weight=0)
- ours_no_dynamic_share: Disable dynamic sharing (use "static" policy)
- ours_no_reservation: Disable resource protection (static_reserve=0)

Usage:
    python run_ablation_study.py --inputs data/smart_sampled_500k --output results/ablation_study
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

from ccf.analysis.audit_fused_scheduler import audit
from ccf.scheduling.ccf_replay_v2 import load_csv
from ccf.data.continuous_fused_input import prepare_continuous
from ccf.scheduling.fused_scheduler import FusedReplay, Model


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_variant(variant_name, policy, model, tasks, machines, training):
    """Run a single ablation variant and return results."""
    print(f"\n{'='*60}")
    print(f"Running {variant_name}...")
    print(f"  Policy: {policy}")
    print(f"  graph_weight: {model.graph_weight}")
    print(f"  behavior_weight: {model.behavior_weight}")
    print(f"  cabin_weight: {model.cabin_weight}")
    print(f"  static_reserve: {model.static_reserve}")
    print(f"  disable_reservation: {model.disable_reservation}")
    print(f"  disable_share_risk: {model.disable_share_risk}")
    print(f"{'='*60}")

    replay = FusedReplay(tasks, machines, training, model, policy=policy, policy_seed=42)
    
    started = time.monotonic()
    rows = replay.run()
    elapsed = time.monotonic() - started

    print(f"{variant_name} completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    
    scheduled = [r for r in rows if r['status'] == 'scheduled']
    rejected = [r for r in rows if r['status'] == 'rejected']
    print(f"Scheduled {len(scheduled)} tasks")
    print(f"Rejected {len(rejected)} tasks")

    return rows, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, help="Input data directory")
    parser.add_argument("--output", required=True, help="Output results directory")
    parser.add_argument("--variants", nargs="+", 
                       default=["ours_no_graph", "ours_no_behavior", 
                               "ours_no_cabin", "ours_no_dynamic_share", "ours_no_reservation"],
                       choices=["ours", "ours_no_graph", "ours_no_behavior", 
                               "ours_no_cabin", "ours_no_dynamic_share", "ours_no_reservation"],
                       help="Ablation variants to run (default: skip 'ours' since we already have it from table1)")
    args = parser.parse_args()

    root = Path(args.inputs)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Load data (window_00 only: 388,133 tasks)
    print("Loading data (window_00 only)...")
    training = load_csv(root / "training.csv")
    tasks, machines = prepare_continuous(root, max_tasks=388133)
    print(f"Loaded {len(tasks)} tasks, {len(machines)} machines")

    # Define base model parameters (same as SOTA baselines for fairness)
    base_params = dict(
        max_wait=300, 
        tee_time_factor=1.1, 
        tee_memory_extra=1,
        intra_pair_time=0.1, 
        inter_pair_time=1, 
        shared_time_scale=300
    )

    # Define ablation variants
    variant_configs = {
        "ours": {
            "policy": "ours",
            "model": Model(**base_params, static_reserve=0.5, graph_weight=2.0, 
                          behavior_weight=0.5, cabin_weight=2.0)
        },
        "ours_no_graph": {
            "policy": "ours",
            "model": Model(**base_params, static_reserve=0.5, graph_weight=0.0, 
                          behavior_weight=0.5, cabin_weight=2.0)
        },
        "ours_no_behavior": {
            "policy": "ours",
            "model": Model(**base_params, static_reserve=0.5, graph_weight=2.0, 
                          behavior_weight=0.0, cabin_weight=2.0)
        },
        "ours_no_cabin": {
            "policy": "ours",
            "model": Model(**base_params, static_reserve=0.5, graph_weight=2.0, 
                          behavior_weight=0.5, cabin_weight=0.0)
        },
        "ours_no_dynamic_share": {
            "policy": "ours",  # Keep ours policy; disable share_risk component only
            "model": Model(**base_params, static_reserve=0.5, graph_weight=2.0, 
                          behavior_weight=0.5, cabin_weight=2.0, disable_share_risk=True)
        },
        "ours_no_reservation": {
            "policy": "ours",  # Keep ours policy; disable reservation guard only
            "model": Model(**base_params, static_reserve=0.5, graph_weight=2.0, 
                          behavior_weight=0.5, cabin_weight=2.0, disable_reservation=True)
        },
    }

    results = {}
    for variant_name in args.variants:
        config = variant_configs[variant_name]
        policy = config["policy"]
        model = config["model"]
        
        rows, elapsed = run_variant(variant_name, policy, model, tasks, machines, training)

        # Audit
        print(f"\nAuditing {variant_name}...")
        metrics = audit(tasks, machines, rows, model)

        # Write results
        case_dir = output / variant_name
        case_dir.mkdir(exist_ok=True)

        result_file = case_dir / "assignments.csv"
        with result_file.open("w", newline="", encoding="utf-8") as f:
            fieldnames = sorted({k for row in rows for k in row})
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        complete_data = {
            "variant": variant_name,
            "policy": policy,
            "model_params": {
                "graph_weight": model.graph_weight,
                "behavior_weight": model.behavior_weight,
                "cabin_weight": model.cabin_weight,
                "static_reserve": model.static_reserve,
                "disable_reservation": model.disable_reservation,
                "disable_share_risk": model.disable_share_risk,
            },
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

        results[variant_name] = complete_data
        print(f"\n{variant_name} results saved to {case_dir}")

        # Print key metrics
        scheduled = [r for r in rows if r["status"] == "scheduled"]
        rejected = [r for r in rows if r["status"] == "rejected"]
        if scheduled:
            avg_wait = sum(r.get("start_time", 0) - r["release"] for r in scheduled) / len(scheduled)
            total_comm = sum(r.get("communication_time", 0) for r in scheduled)
            print(f"\nKey metrics for {variant_name}:")
            print(f"  Rejection rate: {len(rejected)/len(rows)*100:.2f}%")
            print(f"  Avg wait time: {avg_wait:.3f}")
            print(f"  Total communication: {total_comm:.0f}")

    # Write summary
    summary_file = output / "summary.json"
    summary_file.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"\n{'='*60}")
    print(f"All ablation variants completed!")
    print(f"Summary saved to {summary_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
