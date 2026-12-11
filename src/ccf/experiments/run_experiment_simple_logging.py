#!/usr/bin/env python3
"""带实时日志的实验运行器（简化版）。

特点：
1. 实时输出进度日志
2. 每个方法单独计时
3. 详细的性能统计
"""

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

from ccf.experiments.run_continuous_pilot import METHODS, pilot_model, sha
from ccf.experiments.run_continuous_full import write_json, validate_case
from ccf.analysis.audit_fused_scheduler import audit
from ccf.scheduling.ccf_replay_v2 import load_csv
from ccf.data.continuous_fused_input import prepare_continuous
from ccf.scheduling.fused_scheduler import FusedReplay


def run_with_logging(root, output, resume=False, task_limit=None):
    """运行实验并记录详细日志。"""
    root, output = Path(root).resolve(), Path(output).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    
    windows = manifest["windows"]
    expected = sum(int(w["rows"]) for w in windows)
    
    if task_limit and task_limit < expected:
        expected = task_limit
        print(f"Limiting to {task_limit} tasks (from {sum(int(w['rows']) for w in windows)})")
    
    print(f"\n{'='*60}")
    print(f"Experiment Configuration")
    print(f"{'='*60}")
    print(f"Total tasks: {expected}")
    print(f"Machines: {manifest['machines']}")
    print(f"Time span: {windows[0]['release_span_s']:.2f} seconds ({windows[0]['release_span_s']/3600:.2f} hours)")
    print(f"Methods: {', '.join(METHODS)}")
    print(f"Output: {output}")
    print(f"{'='*60}\n")
    
    # 准备协议
    inputs = [root / name for name in ("manifest.json", "machines.csv", "training.csv")]
    inputs.extend(root / window["file"] for window in windows)
    
    code = PROJECT_ROOT
    codefiles = [module_path_for(name) for name in ("run_experiment_simple_logging.py", "run_continuous_pilot.py",
        "continuous_fused_input.py", "ccf_replay_v2.py", "fused_scheduler.py",
        "task_resource_graph.py", "audit_fused_scheduler.py", "behavior_models.py",
        "behavior_gnn_numpy.py")]
    
    protocol = dict(role="logged_experiment", methods=list(METHODS),
                    expected_tasks=expected, machine_fraction=1.0, arrival_scale=1.0,
                    initial_state="empty_at_evaluation_start", scenario="high", seed=0,
                    model=asdict(pilot_model()),
                    policy_seed=0, executable=sys.executable,
                    python=sys.version, task_limit=task_limit,
                    input_hashes={p.name: sha(p) for p in inputs},
                    code_hashes={p.name: sha(p) for p in codefiles})
    
    if resume and (output / "protocol.json").exists():
        existing = json.loads((output / "protocol.json").read_text())
        if existing != protocol:
            raise ValueError("Resume protocol mismatch")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "protocol.json", protocol)
    
    # 主日志文件
    main_log = output / "experiment.log"
    with open(main_log, "w", encoding="utf-8") as f:
        f.write(f"Experiment started at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Configuration: tasks={expected}, machines={manifest['machines']}\n\n")
    
    lock = output / "running.lock"
    with lock.open("x") as handle:
        json.dump(dict(pid=os.getpid(), started=time.time()), handle)
    
    try:
        _run_cases_with_logging(root, output, manifest, expected, resume, main_log)
    finally:
        lock.unlink()
        with open(main_log, "a", encoding="utf-8") as f:
            f.write(f"\nExperiment finished at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def _run_cases_with_logging(root, output, manifest, expected, resume, main_log):
    """运行所有方法并记录进度。"""
    results = []
    cutoff = float(manifest["training_cutoff"])
    
    started_total = time.time()
    
    # 串行运行每个方法
    for method in METHODS:
        case = output / method
        
        # 检查是否已完成
        if (case / "complete.json").is_file():
            complete = json.loads((case / "complete.json").read_text())
            results.append(dict(method=method, status="passed", reused=True, 
                               elapsed_seconds=complete.get("elapsed_seconds", 0)))
            log_msg = f"{method}: reused previous result ({complete.get('elapsed_seconds', 0):.1f}s)"
            print(log_msg)
            with open(main_log, "a") as f:
                f.write(log_msg + "\n")
            continue
        
        method_start = time.time()
        log_msg = f"\n{'='*60}\n[{time.strftime('%H:%M:%S')}] Starting {method}\n{'='*60}\n"
        print(log_msg)
        with open(main_log, "a") as f:
            f.write(log_msg)
        
        try:
            # 运行单个方法
            _run_single_method(root, output, method, cutoff, expected, main_log)
            
            # 验证结果
            validate_case(output, method, expected, int(manifest["machines"]))
            
            elapsed = time.time() - method_start
            result = dict(method=method, status="passed", elapsed_seconds=elapsed)
            log_msg = f"\n{'='*60}\n[{time.strftime('%H:%M:%S')}] {method}: PASSED in {elapsed:.1f}s ({elapsed/60:.1f}min)\n{'='*60}\n"
            print(log_msg)
            with open(main_log, "a") as f:
                f.write(log_msg)
            
        except Exception as exc:
            elapsed = time.time() - method_start
            result = dict(method=method, status="failed", error=str(exc), elapsed_seconds=elapsed)
            log_msg = f"\n{'='*60}\n[{time.strftime('%H:%M:%S')}] {method}: FAILED in {elapsed:.1f}s - {exc}\n{'='*60}\n"
            print(log_msg)
            with open(main_log, "a") as f:
                f.write(log_msg)
            import traceback
            traceback.print_exc()
        
        results.append(result)
        write_json(output / "progress.json", dict(cases=results, total=len(METHODS)))
    
    total_elapsed = time.time() - started_total
    success = len([r for r in results if r["status"] == "passed"]) == len(METHODS)
    
    summary = dict(
        complete=success, 
        cases=results,
        total_elapsed_seconds=total_elapsed,
        total_elapsed_formatted=f"{total_elapsed/60:.1f} minutes"
    )
    write_json(output / "summary.json", summary)
    
    log_msg = f"\n{'='*60}\n[{time.strftime('%H:%M:%S')}] Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)\nAll methods complete: {success}\n{'='*60}\n"
    print(log_msg)
    with open(main_log, "a") as f:
        f.write(log_msg)


def _run_single_method(root, output, method, cutoff, expected, main_log):
    """运行单个方法并记录进度。"""
    started = time.time()
    
    # 加载数据
    log_msg = f"[{method}] Loading training data..."
    print(log_msg)
    with open(main_log, "a") as f:
        f.write(log_msg + "\n")
    
    training = load_csv(root / "training.csv")
    if not training or any(float(t["completed_at"]) >= cutoff or float(t["release"]) >= cutoff
                           for t in training):
        raise ValueError("training records must precede cutoff")
    
    log_msg = f"[{method}] Loading tasks and machines..."
    print(log_msg)
    with open(main_log, "a") as f:
        f.write(log_msg + "\n")
    
    model = pilot_model()
    tasks, machines = prepare_continuous(root, max_tasks=expected)
    
    if len(tasks) != expected:
        raise ValueError(f"Expected {expected} tasks, got {len(tasks)}")
    
    log_msg = f"[{method}] Starting replay with {len(tasks)} tasks..."
    print(log_msg)
    with open(main_log, "a") as f:
        f.write(log_msg + "\n")
    
    # 运行回放
    replay_started = time.time()
    rows = FusedReplay(tasks, machines, training, model, policy=method).run()
    replay_elapsed = time.time() - replay_started
    
    log_msg = f"[{method}] Replay complete in {replay_elapsed:.1f}s ({replay_elapsed/60:.1f}min)"
    print(log_msg)
    with open(main_log, "a") as f:
        f.write(log_msg + "\n")
    
    # 审计
    log_msg = f"[{method}] Running audit..."
    print(log_msg)
    with open(main_log, "a") as f:
        f.write(log_msg + "\n")
    
    metrics = audit(tasks, machines, rows, model)
    
    # 写入结果
    case = output / method
    case.mkdir(exist_ok=True)
    result = case / "assignments.csv"
    
    log_msg = f"[{method}] Writing assignments..."
    print(log_msg)
    with open(main_log, "a") as f:
        f.write(log_msg + "\n")
    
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
        assignments_sha256=sha(result), 
        audit="passed", 
        elapsed_seconds=elapsed
    )
    (case / "complete.json").write_text(json.dumps(complete_data, indent=2, allow_nan=False) + "\n")
    
    log_msg = f"[{method}] Complete in {elapsed:.1f}s ({elapsed/60:.1f}min)"
    print(log_msg)
    with open(main_log, "a") as f:
        f.write(log_msg + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run experiment with detailed logging")
    parser.add_argument("--root", type=Path, required=True, help="Input directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted run")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of tasks")
    args = parser.parse_args()
    
    run_with_logging(args.root, args.output, args.resume, args.limit)
