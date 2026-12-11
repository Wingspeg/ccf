#!/usr/bin/env python3
"""Run a resumable overnight CCF experiment matrix."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import module_path_for

import argparse
import json
import os
import subprocess
import sys
import time


def run_case(runner, nodes, tasks, cabins, output_dir, split, limit, scenario, name, ablation):
    case_dir = os.path.join(output_dir, split, scenario, name)
    os.makedirs(case_dir, exist_ok=True)
    metrics_path = os.path.join(case_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as handle:
            return {"status": "cached", "metrics": json.load(handle)}
    command = [sys.executable, runner, "--nodes", nodes, "--tasks", tasks,
               "--cabins", cabins, "--output-dir", case_dir, "--split", split,
               "--limit", str(limit), "--privacy-scenario", scenario]
    if ablation:
        command += ["--ablate", ablation]
    started = time.time()
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        metrics = json.load(open(metrics_path, encoding="utf-8"))
        return {"status": "ok", "elapsed_wall_seconds": time.time() - started, "metrics": metrics,
                "stdout_tail": completed.stdout[-500:]}
    except subprocess.CalledProcessError as error:
        return {"status": "failed", "elapsed_wall_seconds": time.time() - started,
                "returncode": error.returncode, "stdout_tail": error.stdout[-500:],
                "stderr_tail": error.stderr[-1000:]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--cabins", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=10000)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    runner = str(module_path_for("run_ccf_scheduler.py"))
    cases = {"ccf_full": "", "no_graph": "graph", "no_behavior": "behavior",
             "no_cabin": "cabin", "no_privacy": "privacy"}
    results_path = os.path.join(args.output_dir, "overnight_results.json")
    if os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as handle:
            results = json.load(handle)
    else:
        results = {}
    for split in ("validation", "test"):
        for scenario in ("uniform_low", "workload_tiered"):
            for name, ablation in cases.items():
                key = "/".join((split, scenario, name))
                print("START", key, flush=True)
                results[key] = run_case(runner, args.nodes, args.tasks, args.cabins,
                                        args.output_dir, split, args.limit, scenario, name, ablation)
                with open(results_path, "w", encoding="utf-8") as handle:
                    json.dump(results, handle, indent=2, sort_keys=True)
                print("DONE", key, results[key]["status"], flush=True)
    print(json.dumps({"completed": len(results), "results_path": results_path}, indent=2))


if __name__ == "__main__":
    main()
