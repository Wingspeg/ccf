#!/usr/bin/env python3
"""Resumable, logged matrix and paired-window result inspection for CCF v2."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, module_path_for

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ccf.scheduling.ccf_replay_v2 import CABIN_POLICIES, METHODS, SCENARIOS, VERSION, atomic_json, write_csv


METRICS = ("schedule_success_rate", "sla_failure_rate", "deadline_violation_rate",
           "mean_flow_time", "mean_wait_time", "mean_canonical_objective",
           "privacy_violation_rate", "high_security_violation_rate", "cabin_locality",
           "cpu_utilization", "memory_utilization", "gpu_utilization", "elapsed_seconds")


def digest(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def stats(values):
    if not values:
        return dict(n=0, mean=None, std=None, ci95_half_width=None)
    n = len(values)
    std = statistics.stdev(values) if n > 1 else None
    # Student t, df=1..30; larger n uses a conservative df=30 critical value.
    critical = (None, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
                2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110,
                2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
                2.052, 2.048, 2.045, 2.042)
    return dict(n=n, mean=statistics.mean(values), std=std,
                ci95_half_width=critical[min(n-1, 30)]*std/n**0.5 if n > 1 else None)


def summarize(output, cases):
    groups, paired, missing, failures = defaultdict(list), {}, [], []
    for case in cases:
        path = output/case["relative"]/"metrics.json"
        stamp = output/case["relative"]/"completed.json"
        if not path.exists() or not stamp.exists():
            missing.append(case["relative"])
            continue
        if json.loads(stamp.read_text())["fingerprint"] != case["fingerprint"]:
            missing.append(case["relative"])
            continue
        row = json.loads(path.read_text())
        for metric in METRICS:
            value = row.get(metric)
            if value is not None and (metric.endswith("_rate") or metric.endswith("_utilization") or metric == "cabin_locality"):
                if not 0 <= value <= 1+1e-8:
                    failures.append(f"{case['relative']}: invalid {metric}")
        if row["method"] != "no_privacy" and row["privacy_violations"]:
            failures.append(f"{case['relative']}: privacy enforcement violated")
        if row["scheduled_tasks"]+row["rejected_tasks"] != row["requested_tasks"]:
            failures.append(f"{case['relative']}: task accounting mismatch")
        if row["deadline_factor"] < 1 and row["scheduled_tasks"] and row["deadline_violation_rate"] != 1:
            failures.append(f"{case['relative']}: impossible fixed-duration SLA reported successful")
        key = (case["privacy"], case["factor"], case["method"])
        groups[key].append((case["window"], row))
        paired[(case["window"], *key)] = row
    table, comparisons = [], []
    for (privacy, factor, method), rows in sorted(groups.items()):
        row = dict(privacy=privacy, deadline_factor=factor, method=method, windows=len(rows))
        for metric in METRICS:
            for key, value in stats([r[metric] for _, r in rows if r.get(metric) is not None]).items():
                row[metric+"_"+key] = value
        table.append(row)
        if method == "ccf_full":
            continue
        comparison = dict(privacy=privacy, deadline_factor=factor, method=method,
                          delta_direction="method minus ccf_full, paired by time window")
        for metric in METRICS:
            values = []
            for window, r in rows:
                full = paired.get((window, privacy, factor, "ccf_full"))
                if full and r.get(metric) is not None and full.get(metric) is not None:
                    values.append(r[metric]-full[metric])
            for key, value in stats(values).items():
                comparison[metric+"_delta_"+key] = value
        comparisons.append(comparison)
    diagnostics = []
    for (privacy, factor, method), rows in sorted(groups.items()):
        if method == "no_privacy" and all(r["privacy_violations"] == 0 for _, r in rows):
            diagnostics.append(f"{privacy}/df{factor}: No-Privacy has no violations; privacy effect unproven")
        if method == "ccf_full" and all(r["mean_wait_time"] in (None, 0) for _, r in rows):
            diagnostics.append(f"{privacy}/df{factor}: no CCF queueing; inspect resource pressure")
    for row in comparisons:
        keys = ("sla_failure_rate", "mean_flow_time", "mean_canonical_objective", "privacy_violation_rate", "cabin_locality")
        if all(row[k+"_delta_mean"] in (None, 0) for k in keys):
            diagnostics.append(f"{row['privacy']}/df{row['deadline_factor']}/{row['method']}: no observed effect")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"summary_mean_std_ci95.csv", table)
    write_csv(output/"paired_deltas.csv", comparisons)
    report = dict(expected_cases=len(cases), complete_cases=len(cases)-len(missing),
                  missing_cases=missing, integrity_failures=failures, diagnostics=diagnostics,
                  statistical_unit="disjoint chronological window; CI descriptive, temporal dependence possible",
                  deadline_note="factor < 1 is an infeasible control under fixed observed service times",
                  acceptance="complete and integrity-valid does not imply CCF improves outcomes")
    atomic_json(output/"inspection.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS[:5]))
    parser.add_argument("--factors", nargs="+", type=float, default=[0.8, 1.0, 1.2])
    parser.add_argument("--privacy", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--window-limit", type=int, default=0)
    parser.add_argument("--machine-fraction", type=float, default=1.0)
    parser.add_argument("--arrival-scale", type=float, default=1.0)
    parser.add_argument("--cabin-policy", choices=CABIN_POLICIES, default="legacy_mean")
    parser.add_argument("--guard-margin", type=float, default=0.05)
    parser.add_argument("--max-wait-factor", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0, help="Shared synthetic label seed; not an independent replicate")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.window_limit < 0 or any(f <= 0 for f in args.factors):
        parser.error("workers/factors must be positive and window-limit nonnegative")
    if not math.isfinite(args.guard_margin) or not 0 <= args.guard_margin <= 1:
        parser.error("guard-margin must be finite and between 0 and 1")
    for name in ("methods", "factors", "privacy"):
        if len(getattr(args, name)) != len(set(getattr(args, name))):
            parser.error(f"Duplicate {name}")
    inputs, output = Path(args.inputs).resolve(), Path(args.output_dir).resolve()
    manifest = json.loads((inputs/"manifest.json").read_text())
    windows = manifest["windows"][:args.window_limit or None]
    code = PROJECT_ROOT
    hashes = {name: digest(inputs/name) for name in
              ["manifest.json", "machines.csv", "training.csv"] + [w["file"] for w in windows]}
    code_hashes = {name: digest(module_path_for(name)) for name in ("ccf_replay_v2.py", "run_paper_v2_fast.py")}
    config = dict(version=VERSION, input_hashes=hashes, code_hashes=code_hashes,
                  methods=args.methods, factors=args.factors, privacy=args.privacy,
                  windows=[w["name"] for w in windows], machine_fraction=args.machine_fraction,
                  cabin_policy=args.cabin_policy, guard_margin=args.guard_margin,
                  arrival_scale=args.arrival_scale, max_wait_factor=args.max_wait_factor, seed=args.seed)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    protocol = output/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != config:
        raise SystemExit("Protocol/input/code changed. Choose a new output directory; old metrics cannot be reused.")
    cases = []
    for window in windows:
        for privacy in args.privacy:
            for factor in args.factors:
                for method in args.methods:
                    relative = f"{window['name']}/{privacy}/df{factor:g}/{method}"
                    command = [sys.executable, str(module_path_for("ccf_replay_v2.py")), "--tasks", str(inputs/window["file"]),
                               "--machines", str(inputs/"machines.csv"), "--training", str(inputs/"training.csv"),
                               "--output-dir", str(output/relative), "--method", method, "--privacy", privacy,
                               "--deadline-factor", str(factor), "--max-wait-factor", str(args.max_wait_factor),
                               "--machine-fraction", str(args.machine_fraction), "--arrival-scale", str(args.arrival_scale),
                               "--cabin-policy", args.cabin_policy, "--guard-margin", str(args.guard_margin),
                               "--seed", str(args.seed)]
                    cases.append(dict(window=window["name"], privacy=privacy, factor=factor, method=method,
                                      relative=relative, command=command, fingerprint=fingerprint))
    if args.inspect_only:
        print(json.dumps(summarize(output, cases), indent=2))
        return
    # O_EXCL prevents two coordinators from writing the same run. Stale locks
    # are not removed automatically: verify the recorded PID first.
    lock = output/"running.lock"
    try:
        fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise SystemExit(f"Run lock exists: {lock}. Inspect its PID before resuming.")
    with os.fdopen(fd, "w") as handle:
        json.dump(dict(pid=os.getpid(), started=time.time()), handle)
    state = dict(pid=os.getpid(), expected=len(cases), cached=0, completed=0, failed=0, cases={})

    def execute(case):
        case_dir = output/case["relative"]
        case_dir.mkdir(parents=True, exist_ok=True)
        completed = case_dir/"completed.json"
        if completed.exists() and (case_dir/"metrics.json").exists():
            if json.loads(completed.read_text()).get("fingerprint") == fingerprint:
                return case, "cached", 0
        started = time.perf_counter()
        with open(case_dir/"run.log", "w", encoding="utf-8") as log:
            process = subprocess.run(case["command"], stdout=log, stderr=subprocess.STDOUT,
                                     env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        if process.returncode:
            return case, "failed", time.perf_counter()-started
        metrics = json.loads((case_dir/"metrics.json").read_text())
        if metrics["version"] != VERSION:
            raise ValueError("Unexpected replay version")
        atomic_json(completed, dict(fingerprint=fingerprint, finished=time.time()))
        return case, "completed", time.perf_counter()-started

    try:
        # Recheck after obtaining the exclusive lock. Do not race another
        # coordinator's atomic protocol write before the lock is held.
        if protocol.exists() and json.loads(protocol.read_text()) != config:
            raise SystemExit("Protocol/input/code changed. Choose a new output directory.")
        atomic_json(protocol, config)
        print(f"START coordinator_pid={os.getpid()} cases={len(cases)} workers={args.workers} output={output}", flush=True)
        atomic_json(output/"progress.json", state)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(execute, case): case for case in cases}
            for future in as_completed(futures):
                case = futures[future]
                try:
                    case, status, elapsed = future.result()
                    detail = dict(status=status, elapsed_seconds=elapsed)
                except Exception as error:
                    status, detail = "failed", dict(status="failed", error=repr(error))
                state[status] += 1
                state["cases"][case["relative"]] = detail
                atomic_json(output/"progress.json", state)
                print(f"{status.upper()} {len(state['cases'])}/{len(cases)} {case['relative']}", flush=True)
        report = summarize(output, cases)
        print(json.dumps(report, indent=2), flush=True)
        if report["missing_cases"] or report["integrity_failures"]:
            raise SystemExit(1)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
