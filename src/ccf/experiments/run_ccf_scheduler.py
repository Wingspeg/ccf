#!/usr/bin/env python3
"""Run the trace-driven CCF scheduler and emit assignments/metrics."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
import json
import os
import time

from ccf.scheduling.ccf_modules import (CCFScheduler, CabinOrchestrator, BehaviorPredictor,
                         CCFObjective, GraphRepresentation, PrivacyAwarePolicy,
                         read_tasks)


def write_rows(path, rows):
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--cabins", required=False)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--privacy-scenario", default="uniform_low", choices=["uniform_low", "workload_tiered", "mixed_random_seeded"])
    parser.add_argument("--ablate", default="", help="comma-separated route names: graph,behavior,cabin,privacy")
    parser.add_argument("--deadline-factor", type=float, default=2.0)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    start = time.time()
    graph = GraphRepresentation(args.nodes, args.tasks, args.cabins)
    tasks = read_tasks(args.tasks, args.split, args.limit)
    for task in tasks:
        task["deadline"] = task["release"] + max(30.0, args.deadline_factor * task["duration"])
    predictor = BehaviorPredictor()
    policy = PrivacyAwarePolicy(args.privacy_scenario)
    disabled = {item.strip() for item in args.ablate.split(",") if item.strip()}
    objective = CCFObjective(graph, predictor, policy, disabled)
    scheduler = CCFScheduler(graph, predictor, CabinOrchestrator(graph, policy, disabled), policy, objective)
    assignments = scheduler.run(tasks)
    elapsed = time.time() - start
    scheduled = [row for row in assignments if row["status"] == "scheduled"]
    rejected = [row for row in assignments if row["status"] != "scheduled"]
    deadline_violations = [row for row in scheduled if row["finish_time"] > row["deadline"]]
    canonical = [row["canonical_objective_total"] for row in scheduled]
    metrics = {
        "privacy_scenario": args.privacy_scenario,
        "split": args.split,
        "requested_tasks": len(tasks),
        "scheduled_tasks": len(scheduled),
        "rejected_tasks": len(rejected),
        "schedule_success_rate": len(scheduled) / len(tasks) if tasks else 0.0,
        "deadline_violation_rate": len(deadline_violations) / len(scheduled) if scheduled else 0.0,
        "machines_used": len({row["assigned_machine"] for row in scheduled}),
        "elapsed_seconds": elapsed,
        "tasks_per_second": len(tasks) / elapsed if elapsed else 0.0,
        "mean_canonical_objective": sum(canonical) / len(canonical) if canonical else None,
        "mean_flow_time": sum(row["finish_time"] - row["release"] for row in scheduled) / len(scheduled) if scheduled else None,
        "implementation": "interpretable CCF: graph matching + EWMA behavior prediction + cabin orchestration + privacy policy",
        "security_labels_are_synthetic_scenarios": True,
        "architecture": "graph-affinity -> cabin-level aggregation -> privacy filtering -> node placement",
        "ablation": sorted(disabled),
        "objective_weights": {"graph": 0.35, "behavior": 0.25, "cabin": 0.20,
                              "privacy": 0.15, "fragmentation": 0.05},
        "deadline_factor": args.deadline_factor,
    }
    write_rows(os.path.join(args.output_dir, "assignments.csv"), assignments)
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
