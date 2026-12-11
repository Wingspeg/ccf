#!/usr/bin/env python3
"""Resumable paper-scale matrix: CCF ablations plus external baselines."""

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
from concurrent.futures import ThreadPoolExecutor, as_completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--cabins", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    ccf_runner = str(module_path_for("run_ccf_scheduler.py"))
    base_runner = str(module_path_for("run_paper_baselines.py"))
    cases = [("ccf_full", ""), ("no_graph", "graph"), ("no_behavior", "behavior"),
             ("no_cabin", "cabin"), ("no_privacy", "privacy")]
    results = {}
    jobs = []
    for split in ("validation", "test"):
        for factor in (0.5, 1.0, 2.0):
            factor_name = "df" + str(factor).replace(".", "")
            for seed in range(5):
                base = os.path.join(args.output_dir, split, factor_name, "seed" + str(seed))
                os.makedirs(base, exist_ok=True)
                for name, ablation in cases:
                    case_dir = os.path.join(base, name)
                    if not os.path.exists(os.path.join(case_dir, "metrics.json")):
                        cmd = [sys.executable, ccf_runner, "--nodes", args.nodes, "--tasks", args.tasks,
                               "--cabins", args.cabins, "--output-dir", case_dir, "--split", split,
                               "--limit", str(args.limit), "--deadline-factor", str(factor),
                               "--privacy-scenario", "workload_tiered"]
                        if ablation:
                            cmd += ["--ablate", ablation]
                        jobs.append((cmd, split, factor, seed, name))
                base_dir = os.path.join(base, "external")
                if not os.path.exists(os.path.join(base_dir, "first_fit", "metrics.json")):
                    jobs.append(([sys.executable, base_runner, "--nodes", args.nodes, "--tasks", args.tasks,
                                  "--output-dir", base_dir, "--split", split, "--limit", str(args.limit),
                                  "--deadline-factor", str(factor), "--seed", str(seed)],
                                 split, factor, seed, "external"))

    def execute(job):
        cmd, split, factor, seed, name = job
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return split, factor, seed, name

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, job) for job in jobs]
        for future in as_completed(futures):
            print("DONE", *future.result(), flush=True)
    print(json.dumps({"status": "complete", "splits": 2, "deadline_factors": 3, "seeds": 5}, indent=2))


if __name__ == "__main__":
    main()
