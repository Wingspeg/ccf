#!/usr/bin/env python3
"""Run CCF and route ablations on the same temporal sample."""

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--cabins", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--deadline-factor", type=float, default=2.0)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    cases = {
        "ccf_full": "",
        "no_graph": "graph",
        "no_behavior": "behavior",
        "no_cabin": "cabin",
        "no_privacy": "privacy",
    }
    results = {}
    runner = str(module_path_for("run_ccf_scheduler.py"))
    for name, ablation in cases.items():
        case_dir = os.path.join(args.output_dir, name)
        command = [sys.executable, runner, "--nodes", args.nodes, "--tasks", args.tasks,
                   "--cabins", args.cabins, "--output-dir", case_dir, "--split", args.split,
                   "--limit", str(args.limit), "--privacy-scenario", "workload_tiered"]
        command += ["--deadline-factor", str(args.deadline_factor)]
        if ablation:
            command += ["--ablate", ablation]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        results[name] = json.load(open(os.path.join(case_dir, "metrics.json"), encoding="utf-8"))
        print(completed.stdout.strip())
    with open(os.path.join(args.output_dir, "benchmark.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
