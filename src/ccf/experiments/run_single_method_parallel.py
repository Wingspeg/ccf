#!/usr/bin/env python3
"""单方法运行器 - 支持并行运行多个实验"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, module_path_for
import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from ccf.experiments.run_continuous_pilot import pilot_model, improved_ours_model, sha
from ccf.experiments.run_continuous_full import write_json, validate_case

ALL_METHODS = ("secure_load", "secure_first_fit", "secure_random_fit", "secure_locality", "ours")
from ccf.analysis.audit_fused_scheduler import audit
from ccf.scheduling.ccf_replay_v2 import load_csv
from ccf.data.continuous_fused_input import prepare_continuous
from ccf.scheduling.fused_scheduler import FusedReplay


def run_single_method(root, output, method, task_limit=None, seed=0, scenario="high",
                      machine_fraction=1.0, arrival_scale=1.0, failures=None):
    """运行单个方法"""
    root, output = Path(root).resolve(), Path(output).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    
    windows = manifest["windows"]
    expected = sum(int(w["rows"]) for w in windows)
    
    if task_limit and task_limit < expected:
        expected = task_limit
    
    print(f"\n{'='*60}")
    print(f"[{method}] 开始运行")
    print(f"{'='*60}")
    print(f"任务数: {expected}")
    print(f"机器数: {manifest['machines']}")
    print(f"输出: {output / method}")
    print(f"{'='*60}\n")
    
    # 准备协议
    inputs = [root / name for name in ("manifest.json", "machines.csv", "training.csv")]
    inputs.extend(root / window["file"] for window in windows)
    
    code = PROJECT_ROOT
    codefiles = [module_path_for(name) for name in ("run_single_method_parallel.py", "run_continuous_pilot.py",
        "continuous_fused_input.py", "ccf_replay_v2.py", "fused_scheduler.py",
        "task_resource_graph.py", "audit_fused_scheduler.py", "behavior_models.py",
        "behavior_gnn_numpy.py")]
    
    # Choose the model before the protocol is written, so the protocol records
    # the model the replay actually uses rather than a fixed placeholder.
    model = improved_ours_model() if method == "ours" else pilot_model()

    protocol = dict(role="parallel_single_method", method=method,
                    expected_tasks=expected, machine_fraction=machine_fraction,
                    arrival_scale=arrival_scale,
                    initial_state="empty_at_evaluation_start", scenario=scenario, seed=seed,
                    failures=failures,
                    model=asdict(model),
                    policy_seed=0, executable=sys.executable,
                    python=sys.version, task_limit=task_limit,
                    input_hashes={p.name: sha(p) for p in inputs},
                    code_hashes={p.name: sha(p) for p in codefiles})
    
    case = output / method
    case.mkdir(parents=True, exist_ok=True)
    write_json(case / "protocol.json", protocol)
    
    started = time.time()
    
    try:
        # 加载数据
        print(f"[{method}] 加载训练数据...")
        training = load_csv(root / "training.csv")
        cutoff = float(manifest["training_cutoff"])
        if not training or any(float(t["completed_at"]) >= cutoff or float(t["release"]) >= cutoff
                               for t in training):
            raise ValueError("训练数据必须在截止时间之前")
        
        print(f"[{method}] 加载任务和机器...")
        tasks, machines = prepare_continuous(root, scenario=scenario, seed=seed, max_tasks=expected,
                                             machine_fraction=machine_fraction,
                                             arrival_scale=arrival_scale)

        if len(tasks) != expected:
            raise ValueError(f"期望 {expected} 个任务，实际 {len(tasks)} 个")

        # 运行回放
        print(f"[{method}] 开始回放 {len(tasks)} 个任务...")
        replay_started = time.time()
        replay = FusedReplay(tasks, machines, training, model, policy=method, failures=failures)
        rows = replay.run()
        replay_elapsed = time.time() - replay_started

        print(f"[{method}] 回放完成，耗时 {replay_elapsed:.1f}s ({replay_elapsed/60:.1f}min)")

        # 审计
        print(f"[{method}] 运行审计...")
        metrics = audit(tasks, machines, rows, model,
                        failure_ledger=replay.failure_ledger,
                        machine_outages=replay.machine_outages)
        
        # 写入结果
        print(f"[{method}] 写入分配结果...")
        result = case / "assignments.csv"
        with result.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted({k for row in rows for k in row}))
            writer.writeheader()
            writer.writerows(rows)
        
        elapsed = time.time() - started
        complete_data = dict(
            method=method, 
            tasks=len(rows), 
            machines=len(machines), 
            metrics=metrics,
            machine_outages=len(replay.machine_outages),
            aborted_placements=len(replay.failure_ledger),
            assignments_sha256=sha(result), 
            audit="passed", 
            elapsed_seconds=elapsed,
            elapsed_formatted=f"{elapsed/60:.1f} minutes"
        )
        (case / "complete.json").write_text(json.dumps(complete_data, indent=2, allow_nan=False) + "\n")
        
        print(f"\n{'='*60}")
        print(f"[{method}] ✓ 完成！耗时 {elapsed:.1f}s ({elapsed/60:.1f}min)")
        print(f"{'='*60}\n")
        return True
        
    except Exception as exc:
        elapsed = time.time() - started
        print(f"\n{'='*60}")
        print(f"[{method}] ✗ 失败！耗时 {elapsed:.1f}s")
        print(f"错误: {exc}")
        print(f"{'='*60}\n")
        import traceback
        traceback.print_exc()
        
        error_data = dict(method=method, error=str(exc), elapsed_seconds=elapsed)
        (case / "error.json").write_text(json.dumps(error_data, indent=2) + "\n")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run single method in parallel")
    parser.add_argument("--root", type=Path, required=True, help="Input directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--method", type=str, required=True, choices=ALL_METHODS, help="Method to run")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of tasks")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for synthetic security/trust labels; baselines are deterministic")
    parser.add_argument("--scenario", choices=("low", "medium", "high"), default="high")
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

    success = run_single_method(args.root, args.output, args.method, args.limit,
                                args.seed, args.scenario, args.machine_fraction,
                                args.arrival_scale, failures)
    sys.exit(0 if success else 1)
