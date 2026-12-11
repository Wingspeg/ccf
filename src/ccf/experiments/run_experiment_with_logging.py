#!/usr/bin/env python3
"""带实时日志的缩减版实验运行器。

特点：
1. 实时输出进度日志
2. 每个方法单独计时
3. 可中断恢复
4. 详细的性能统计
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, module_path_for
import argparse
import concurrent.futures
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from ccf.experiments.run_continuous_pilot import METHODS, _run_method, pilot_model, sha
from ccf.experiments.run_continuous_full import write_json, validate_case


class ProgressLogger:
    """实时进度日志记录器。"""
    
    def __init__(self, log_file: Path, method: str, total_tasks: int):
        self.log_file = log_file
        self.method = method
        self.total_tasks = total_tasks
        self.start_time = time.time()
        self.last_update = self.start_time
        
    def update(self, position: int, completed: int, pending: int, running: int):
        """更新进度日志。"""
        now = time.time()
        elapsed = now - self.start_time
        
        # 计算速率
        if elapsed > 0:
            rate = completed / elapsed
            eta = (self.total_tasks - completed) / rate if rate > 0 else 0
        else:
            rate = 0
            eta = 0
        
        # 格式化时间
        elapsed_str = self._format_time(elapsed)
        eta_str = self._format_time(eta)
        
        # 进度百分比
        progress = completed / self.total_tasks * 100 if self.total_tasks > 0 else 0
        
        # 写入日志
        log_line = (
            f"[{self.method}] "
            f"progress={progress:.1f}% "
            f"completed={completed}/{self.total_tasks} "
            f"pending={pending} running={running} "
            f"rate={rate:.1f} tasks/s "
            f"elapsed={elapsed_str} eta={eta_str}"
        )
        
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(log_line + "\n")
        
        # 同时输出到控制台
        print(log_line, flush=True)
        
        self.last_update = now
    
    def _format_time(self, seconds: float) -> str:
        """格式化时间为可读字符串。"""
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            return f"{seconds/60:.1f}min"
        else:
            return f"{seconds/3600:.1f}h"


def run_with_logging(root, output, workers=4, resume=False, task_limit=None):
    """运行实验并记录详细日志。"""
    root, output = Path(root).resolve(), Path(output).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    
    windows = manifest["windows"]
    expected = sum(int(w["rows"]) for w in windows)
    
    # 如果指定了任务限制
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
    print(f"Workers: {workers}")
    print(f"Output: {output}")
    print(f"{'='*60}\n")
    
    # 准备输入和代码哈希
    inputs = [root / name for name in ("manifest.json", "machines.csv", "training.csv")]
    inputs.extend(root / window["file"] for window in windows)
    
    code = PROJECT_ROOT
    codefiles = [module_path_for(name) for name in ("run_continuous_full.py", "run_continuous_pilot.py",
        "continuous_fused_input.py", "ccf_replay_v2.py", "fused_scheduler.py",
        "task_resource_graph.py", "audit_fused_scheduler.py", "behavior_models.py",
        "behavior_gnn_numpy.py")]
    
    protocol = dict(role="logged_experiment", methods=list(METHODS),
                    expected_tasks=expected, machine_fraction=1.0, arrival_scale=1.0,
                    initial_state="empty_at_evaluation_start", scenario="high", seed=0,
                    model=asdict(pilot_model()),
                    policy_seed=0, workers=workers, executable=sys.executable,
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
        f.write(f"Configuration: {json.dumps(protocol, indent=2)}\n\n")
    
    lock = output / "running.lock"
    with lock.open("x") as handle:
        json.dump(dict(pid=os.getpid(), started=time.time()), handle)
    
    try:
        _run_cases_with_logging(root, output, workers, manifest, expected, resume, main_log)
    finally:
        lock.unlink()
        with open(main_log, "a", encoding="utf-8") as f:
            f.write(f"\nExperiment finished at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def _run_cases_with_logging(root, output, workers, manifest, expected, resume, main_log):
    """运行所有方法并记录进度。"""
    results, pending = [], []
    
    for method in METHODS:
        case = output / method
        if resume and (case / "complete.json").is_file():
            validate_case(output, method, expected, int(manifest["machines"]))
            results.append(dict(method=method, status="passed", reused=True))
            log_msg = f"{method}: reused previous result"
            print(log_msg)
            with open(main_log, "a") as f:
                f.write(log_msg + "\n")
        else:
            if case.exists():
                preserved = output / "interrupted"
                preserved.mkdir(exist_ok=True)
                case.rename(preserved / f"{method}-{time.time_ns()}")
            pending.append(method)
    
    cutoff = float(manifest["training_cutoff"])
    log_msg = f"\nRunning {len(pending)} methods: {pending}\n"
    print(log_msg)
    with open(main_log, "a") as f:
        f.write(log_msg)
    
    started = time.time()
    
    # 串行运行每个方法（避免资源竞争）
    for method in pending:
        method_start = time.time()
        log_msg = f"\n{'='*60}\nStarting {method} at {time.strftime('%H:%M:%S')}\n{'='*60}\n"
        print(log_msg)
        with open(main_log, "a") as f:
            f.write(log_msg)
        
        # 创建该方法的进度日志文件
        method_log = output / f"{method}.progress.log"
        
        try:
            # 运行单个方法
            _run_single_method_with_progress(
                root, output, method, cutoff, expected, method_log
            )
            
            # 验证结果
            validate_case(output, method, expected, int(manifest["machines"]))
            
            elapsed = time.time() - method_start
            result = dict(method=method, status="passed", elapsed_seconds=elapsed)
            log_msg = f"\n{'='*60}\n{method}: PASSED in {elapsed:.1f}s ({elapsed/60:.1f}min)\n{'='*60}\n"
            print(log_msg)
            with open(main_log, "a") as f:
                f.write(log_msg)
            
        except Exception as exc:
            elapsed = time.time() - method_start
            result = dict(method=method, status="failed", error=str(exc), elapsed_seconds=elapsed)
            log_msg = f"\n{'='*60}\n{method}: FAILED in {elapsed:.1f}s - {exc}\n{'='*60}\n"
            print(log_msg)
            with open(main_log, "a") as f:
                f.write(log_msg)
        
        results.append(result)
        write_json(output / "progress.json", dict(cases=results, total=len(METHODS)))
    
    total_elapsed = time.time() - started
    success = len([r for r in results if r["status"] == "passed"]) == len(METHODS)
    
    summary = dict(
        complete=success, 
        cases=results,
        total_elapsed_seconds=total_elapsed,
        total_elapsed_formatted=f"{total_elapsed/3600:.2f} hours"
    )
    write_json(output / "summary.json", summary)
    
    log_msg = f"\n{'='*60}\nTotal time: {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)\nAll methods complete: {success}\n{'='*60}\n"
    print(log_msg)
    with open(main_log, "a") as f:
        f.write(log_msg)


def _run_single_method_with_progress(root, output, method, cutoff, expected, log_file):
    """运行单个方法并记录进度。"""
    from ccf.analysis.audit_fused_scheduler import audit
    from ccf.scheduling.ccf_replay_v2 import load_csv
    from ccf.data.continuous_fused_input import prepare_continuous
    from ccf.scheduling.fused_scheduler import FusedReplay, Model
    
    started = time.time()
    
    # 加载数据
    print(f"[{method}] Loading training data...")
    training = load_csv(root / "training.csv")
    if not training or any(float(t["completed_at"]) >= cutoff or float(t["release"]) >= cutoff
                           for t in training):
        raise ValueError("training records must precede cutoff")
    
    print(f"[{method}] Loading tasks and machines...")
    model = pilot_model()
    tasks, machines = prepare_continuous(root, max_tasks=expected)
    
    if len(tasks) != expected:
        raise ValueError(f"Expected {expected} tasks, got {len(tasks)}")
    
    print(f"[{method}] Starting replay with {len(tasks)} tasks...")
    
    # 创建进度回调
    progress_logger = ProgressLogger(log_file, method, len(tasks))
    
    # 运行回放（带进度）
    rows = FusedReplay(tasks, machines, training, model, policy=method).run(
        progress=lambda pos, completed, pending, running: progress_logger.update(
            pos, completed, len(pending), len(running)
        )
    )
    
    print(f"[{method}] Running audit...")
    metrics = audit(tasks, machines, rows, model)
    
    # 写入结果
    case = output / method
    case.mkdir(exist_ok=True)
    result = case / "assignments.csv"
    
    print(f"[{method}] Writing assignments...")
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
    
    print(f"[{method}] Complete in {elapsed:.1f}s ({elapsed/60:.1f}min)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run experiment with detailed logging")
    parser.add_argument("--root", type=Path, required=True, help="Input directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers (recommend 1 for logging)")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted run")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of tasks")
    args = parser.parse_args()
    
    run_with_logging(args.root, args.output, args.workers, args.resume, args.limit)
