#!/usr/bin/env python3
"""Comparable scheduling baselines using the same trace-driven inputs."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
import json
import os
import random
import time

from ccf.scheduling.ccf_modules import CCFObjective, GraphRepresentation, PrivacyAwarePolicy, read_tasks


def feasible(task, machine, used):
    return (used[0] + task["cpu"] <= machine["cpu"] and
            used[1] + task["memory"] <= machine["memory"] and
            used[2] + task["gpu"] <= machine["gpu"])


def run_baseline(name, tasks, graph, policy, deadline_factor, seed):
    rng = random.Random(seed)
    used = {mid: [0.0, 0.0, 0.0] for mid in graph.machines}
    release = {mid: [] for mid in graph.machines}
    objective = CCFObjective(graph, None, policy)
    assignments = []
    for task in tasks:
        for mid, events in release.items():
            remaining = []
            for finish, cpu, memory, gpu in events:
                if finish <= task["release"]:
                    used[mid][0] -= cpu
                    used[mid][1] -= memory
                    used[mid][2] -= gpu
                else:
                    remaining.append((finish, cpu, memory, gpu))
            release[mid] = remaining
        candidates = [m for m in graph.machines.values() if feasible(task, m, used[m["machine_id"]])]
        if task.get("gpu_type"):
            exact = [m for m in candidates if task["gpu_type"] in (m["gpu_type"], "MISC")]
            if exact:
                candidates = exact
        if name == "first_fit":
            candidates.sort(key=lambda m: m["machine_id"])
        elif name == "greedy_load":
            candidates.sort(key=lambda m: sum(used[m["machine_id"]][i] / max(m[k], 1.0)
                                              for i, k in enumerate(("cpu", "memory", "gpu"))))
        elif name == "heft":
            candidates.sort(key=lambda m: (-(m["cpu"] + 8 * m["gpu"]), m["machine_id"]))
        elif name == "random":
            rng.shuffle(candidates)
        if not candidates:
            assignments.append({**task, "status": "rejected"})
            continue
        machine = candidates[0]
        mid = machine["machine_id"]
        old = used[mid][:]
        parts = {
            "graph": 1.0 - graph.graph_affinity(task, machine),
            "behavior": old[0] / max(machine["cpu"], 1.0),
            "cabin": 0.0,
            "privacy": 0.0 if policy.allow(task, machine) else 1.0,
            "fragmentation": sum((machine[k] - old[i] - task[k]) / max(machine[k], 1.0)
                                  for i, k in enumerate(("cpu", "memory", "gpu"))) / 3.0,
        }
        used[mid][0] += task["cpu"]
        used[mid][1] += task["memory"]
        used[mid][2] += task["gpu"]
        finish = task["release"] + task["duration"]
        release[mid].append((finish, task["cpu"], task["memory"], task["gpu"]))
        assignments.append({**task, "status": "scheduled", "assigned_machine": mid,
                            "finish_time": finish, "canonical_objective_total": objective.canonical_total(parts),
                            "graph_cost": parts["graph"], "behavior_cost": parts["behavior"],
                            "cabin_cost": parts["cabin"], "privacy_cost": parts["privacy"]})
    return assignments


def write_metrics(path, rows, name, seed, deadline_factor, elapsed):
    scheduled = [r for r in rows if r["status"] == "scheduled"]
    violations = [r for r in scheduled if r["finish_time"] > r["deadline"]]
    metrics = {
        "method": name, "seed": seed, "deadline_factor": deadline_factor,
        "requested_tasks": len(rows), "scheduled_tasks": len(scheduled),
        "rejected_tasks": len(rows) - len(scheduled),
        "schedule_success_rate": len(scheduled) / len(rows) if rows else 0.0,
        "deadline_violation_rate": len(violations) / len(scheduled) if scheduled else 0.0,
        "mean_canonical_objective": sum(r["canonical_objective_total"] for r in scheduled) / len(scheduled) if scheduled else None,
        "mean_flow_time": sum(r["finish_time"] - r["release"] for r in scheduled) / len(scheduled) if scheduled else None,
        "machines_used": len({r["assigned_machine"] for r in scheduled}),
        "elapsed_seconds": elapsed,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--deadline-factor", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    graph = GraphRepresentation(args.nodes, args.tasks)
    tasks = read_tasks(args.tasks, args.split, args.limit)
    for task in tasks:
        task["deadline"] = task["release"] + max(30.0, args.deadline_factor * task["duration"])
    policy = PrivacyAwarePolicy("workload_tiered")
    for method in ("first_fit", "greedy_load", "heft", "random"):
        start = time.time()
        rows = run_baseline(method, tasks, graph, policy, args.deadline_factor, args.seed)
        method_dir = os.path.join(args.output_dir, method)
        os.makedirs(method_dir, exist_ok=True)
        with open(os.path.join(method_dir, "assignments.csv"), "w", newline="", encoding="utf-8") as handle:
            fields = sorted({k for row in rows for k in row})
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        write_metrics(os.path.join(method_dir, "metrics.json"), rows, method, args.seed,
                      args.deadline_factor, time.time() - start)
    print(json.dumps({"methods": 4, "tasks": len(tasks), "seed": args.seed}, indent=2))


if __name__ == "__main__":
    main()
