#!/usr/bin/env python3
"""运行缩减版实验（100k 任务）。"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, module_path_for
import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

from ccf.experiments.run_continuous_pilot import METHODS, _run_method, pilot_model, sha
from ccf.experiments.run_continuous_full import write_json, validate_case


def run(root, output, workers=4, resume=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    
    windows = manifest["windows"]
    expected = sum(int(w["rows"]) for w in windows)
    print(f"Total tasks: {expected}")
    print(f"Machines: {manifest['machines']}")
    print(f"Time span: {windows[0]['release_span_s']:.2f} seconds")
    
    inputs = [root / name for name in ("manifest.json", "machines.csv", "training.csv")]
    inputs.extend(root / window["file"] for window in windows)
    
    code = PROJECT_ROOT
    codefiles = [module_path_for(name) for name in ("run_continuous_full.py", "run_continuous_pilot.py",
        "continuous_fused_input.py", "ccf_replay_v2.py", "fused_scheduler.py",
        "task_resource_graph.py", "audit_fused_scheduler.py", "behavior_models.py",
        "behavior_gnn_numpy.py")]
    
    from dataclasses import asdict
    protocol = dict(role="truncated_100k_experiment", methods=list(METHODS),
                    expected_tasks=expected, machine_fraction=1.0, arrival_scale=1.0,
                    initial_state="empty_at_evaluation_start", scenario="high", seed=0,
                    model=asdict(pilot_model()),
                    policy_seed=0, workers=workers, executable=sys.executable,
                    python=sys.version,
                    input_hashes={p.name: sha(p) for p in inputs},
                    code_hashes={p.name: sha(p) for p in codefiles})
    
    if resume and (output / "protocol.json").exists():
        existing = json.loads((output / "protocol.json").read_text())
        if existing != protocol:
            raise ValueError("Resume protocol mismatch")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "protocol.json", protocol)
    
    lock = output / "running.lock"
    with lock.open("x") as handle:
        json.dump(dict(pid=os.getpid()), handle)
    
    try:
        _run_cases(root, output, workers, manifest, expected, resume)
    finally:
        lock.unlink()


def _run_cases(root, output, workers, manifest, expected, resume):
    results, pending = [], []
    for method in METHODS:
        case = output / method
        if resume and (case / "complete.json").is_file():
            validate_case(output, method, expected, int(manifest["machines"]))
            results.append(dict(method=method, status="passed", reused=True))
            print(f"{method}: reused")
        else:
            if case.exists():
                preserved = output / "interrupted"
                preserved.mkdir(exist_ok=True)
                case.rename(preserved / f"{method}-{time.time_ns()}")
            pending.append(method)
    
    cutoff = float(manifest["training_cutoff"])
    print(f"\nRunning {len(pending)} methods: {pending}")
    print(f"Workers: {workers}")
    print("-" * 50)
    
    started = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_method, root, output, None, method, cutoff): method 
                   for method in pending}
        for future in concurrent.futures.as_completed(futures):
            method = futures[future]
            elapsed = time.time() - started
            try:
                future.result()
                validate_case(output, method, expected, int(manifest["machines"]))
                result = dict(method=method, status="passed", elapsed=elapsed)
                print(f"[{elapsed:.1f}s] {method}: PASSED")
            except Exception as exc:
                result = dict(method=method, status="failed", error=repr(exc), elapsed=elapsed)
                print(f"[{elapsed:.1f}s] {method}: FAILED - {exc}")
            results.append(result)
            write_json(output / "progress.json", dict(cases=results, total=len(METHODS)))
    
    total_elapsed = time.time() - started
    success = len(results) == len(METHODS) and all(r["status"] == "passed" for r in results)
    write_json(output / "summary.json", dict(complete=success, cases=results, 
                                              total_elapsed_seconds=total_elapsed))
    print("-" * 50)
    print(f"Total time: {total_elapsed:.1f} seconds ({total_elapsed/60:.1f} minutes)")
    print(f"Experiment complete: {success}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run truncated 100k experiment")
    parser.add_argument("--root", type=Path, required=True, help="Input directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers (1-4)")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted run")
    args = parser.parse_args()
    
    if not 1 <= args.workers <= 4:
        parser.error("workers must be between 1 and 4")
    
    run(args.root, args.output, args.workers, args.resume)
