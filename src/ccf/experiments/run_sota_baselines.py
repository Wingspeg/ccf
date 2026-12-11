"""
Run SOTA baselines (Rubick MLSys 2025, Espresso INFOCOM 2025) on CCF dataset.

Usage:
    python run_sota_baselines.py --inputs data/smart_sampled_500k --output results/sota_baselines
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
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

from ccf.analysis.audit_fused_scheduler import audit
from ccf.scheduling.ccf_replay_v2 import load_csv
from ccf.data.continuous_fused_input import prepare_continuous
from ccf.scheduling.failure_model import FailurePlan
from ccf.scheduling.fused_scheduler import Model
from ccf.baselines.sota_baselines import rubick_schedule, espresso_schedule

CODE_FILES = (
    Path(__file__).resolve(),
    _SRC_ROOT / 'ccf' / 'baselines' / 'sota_baselines.py',
    _SRC_ROOT / 'ccf' / 'scheduling' / 'failure_model.py',
    _SRC_ROOT / 'ccf' / 'scheduling' / 'ccf_replay_v2.py',
    _SRC_ROOT / 'ccf' / 'data' / 'continuous_fused_input.py',
    _SRC_ROOT / 'ccf' / 'analysis' / 'audit_fused_scheduler.py',
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_method(method_name, schedule_fn, tasks, machines, training, model, plan=None):
    """Run a single SOTA method and return results."""
    print(f"\n{'='*60}")
    print(f"Running {method_name}...")
    print(f"{'='*60}")

    started = time.monotonic()
    rows = schedule_fn(tasks, machines, model, plan=plan)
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
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of tasks (pilot runs only)")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for synthetic security/trust labels and machine subset order")
    parser.add_argument("--scenario", choices=("low", "medium", "high"), default="high",
                        help="sensitive fraction / trusted fraction preset")
    parser.add_argument("--machine-fraction", type=float, default=1.0)
    parser.add_argument("--arrival-scale", type=float, default=1.0)
    parser.add_argument("--failure-seed", type=int)
    parser.add_argument("--failure-fraction", type=float)
    parser.add_argument("--failure-start", type=float)
    parser.add_argument("--failure-end", type=float)
    args = parser.parse_args()

    failures = None
    supplied = [args.failure_seed, args.failure_fraction, args.failure_start, args.failure_end]
    if any(x is not None for x in supplied):
        if any(x is None for x in supplied):
            raise SystemExit("failure injection needs all four of --failure-seed/-fraction/-start/-end")
        failures = dict(seed=args.failure_seed, fraction=args.failure_fraction,
                        start=args.failure_start, end=args.failure_end)

    root = Path(args.inputs)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading data...")
    training = load_csv(root / "training.csv")
    tasks, machines = prepare_continuous(root, scenario=args.scenario, seed=args.seed,
                                         max_tasks=args.limit,
                                         machine_fraction=args.machine_fraction,
                                         arrival_scale=args.arrival_scale)
    print(f"Loaded {len(tasks)} tasks, {len(machines)} machines")

    # Use the improved Ours model for fair comparison
    model = Model(max_wait=300, tee_time_factor=1.1, tee_memory_extra=1,
                  intra_pair_time=0.1, inter_pair_time=1, shared_time_scale=300,
                  static_reserve=0.5, graph_weight=2.0, behavior_weight=0.5, cabin_weight=2.0)

    # The schedule is a pure function of the spec, so rebuilding it per method
    # gives every method the same outages at the same instants while keeping
    # each method's own ledger and placement sequence.
    def new_plan():
        if not failures:
            return None
        return FailurePlan([m["machine_id"] for m in machines],
                           min(t["release"] for t in tasks),
                           max(t["release"] for t in tasks) + model.max_wait, failures)

    manifest = json.loads((root / "manifest.json").read_text())
    inputs = [root / n for n in ("manifest.json", "machines.csv", "training.csv")]
    inputs += [root / w["file"] for w in manifest["windows"]]
    protocol = dict(scenario=args.scenario, seed=args.seed, limit=args.limit,
                    machine_fraction=args.machine_fraction, arrival_scale=args.arrival_scale,
                    failures=failures, tasks=len(tasks), machines=len(machines),
                    model=asdict(model), python=sys.version, host=platform.node(),
                    input_sha256={p.name: sha(p) for p in inputs},
                    code_sha256={p.name: sha(p) for p in CODE_FILES})

    methods = {
        "rubick": rubick_schedule,
        "espresso": espresso_schedule,
    }

    results = {}
    for method_name in args.methods:
        schedule_fn = methods[method_name]
        plan = new_plan()
        rows, elapsed = run_method(method_name, schedule_fn, tasks, machines, training, model, plan)

        # Audit
        print(f"\nAuditing {method_name}...")
        metrics = audit(tasks, machines, rows, model,
                        failure_ledger=plan.ledger if plan else (),
                        machine_outages=plan.outages if plan else ())

        # Write results
        case_dir = output / method_name
        case_dir.mkdir(exist_ok=True)

        (case_dir / "protocol.json").write_text(
            json.dumps(dict(method=method_name, **protocol), indent=2, allow_nan=False) + "\n")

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
            "machine_outages": len(plan.outages) if plan else 0,
            "aborted_placements": len(plan.ledger) if plan else 0,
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
