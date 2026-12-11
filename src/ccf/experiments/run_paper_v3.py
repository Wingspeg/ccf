#!/usr/bin/env python3
"""Resumable matrix driver for the CCF v3 replay (v2 + labeled comm model).

Same discipline as run_paper_v2_fast.py: exclusive run lock, per-case logs,
atomic metrics, input/code hashes in an immutable protocol, resumable
completion markers.  The communication parameters are part of the protocol, so
a sweep over communication assumptions can never be mixed with another one.
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, WORKSPACE_ROOT, module_path_for

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ccf.scheduling.ccf_replay_v2 import METHODS, MODELS, SCENARIOS, atomic_json, write_csv
from ccf.scheduling.ccf_replay_v3 import CABIN_POLICIES3, VERSION
from ccf.experiments.run_paper_v2_fast import stats
from ccf.core.experiment_protocol import (code_hashes as hash_code, completion, digest, environment,
                                 source_context, valid_completion)


METRICS = ("schedule_success_rate", "sla_failure_rate", "deadline_violation_rate",
           "mean_flow_time", "mean_wait_time", "mean_canonical_objective",
           "privacy_violation_rate", "high_security_violation_rate", "cabin_locality",
           "cross_cabin_pairs", "same_cabin_pairs", "comm_seconds_total",
           "mean_job_makespan_with_comm",
           "cpu_utilization", "memory_utilization", "gpu_utilization", "elapsed_seconds",
           "rejected_tasks", "placement_attempts", "cpu_seconds", "peak_rss_bytes")


def summarize(output, cases):
    groups, paired, missing, failures = {}, {}, [], []
    for case in cases:
        path = output/case["relative"]/"metrics.json"
        stamp = output/case["relative"]/"completed.json"
        if not path.exists() or not stamp.exists():
            missing.append(case["relative"])
            continue
        if not valid_completion(path.parent, case["fingerprint"]):
            missing.append(case["relative"])
            continue
        row = json.loads(path.read_text())
        for metric in METRICS:
            value = row.get(metric)
            if value is not None and (metric.endswith("_rate") or metric.endswith("_utilization")
                                      or metric == "cabin_locality"):
                if not 0 <= value <= 1+1e-8:
                    failures.append(f"{case['relative']}: invalid {metric}")
        if row["method"] != "no_privacy" and row["privacy_violations"]:
            failures.append(f"{case['relative']}: privacy enforcement violated")
        if row["scheduled_tasks"]+row["rejected_tasks"] != row["requested_tasks"]:
            failures.append(f"{case['relative']}: task accounting mismatch")
        key = (case["privacy"], case["factor"], case["method"], case["comm_label"])
        groups.setdefault(key, []).append((case["window"], row))
        paired[(case["window"], *key)] = row
    table, comparisons = [], []
    for key, rows in sorted(groups.items()):
        privacy, factor, method, comm_label = key
        row = dict(privacy=privacy, deadline_factor=factor, method=method,
                   comm_label=comm_label, windows=len(rows))
        for metric in METRICS:
            for stat, value in stats([r[metric] for _, r in rows if r.get(metric) is not None]).items():
                row[metric+"_"+stat] = value
        table.append(row)
        if method == "ccf_full":
            continue
        comparison = dict(privacy=privacy, deadline_factor=factor, method=method,
                          comm_label=comm_label,
                          delta_direction="method minus ccf_full, paired by time window")
        for metric in METRICS:
            values = []
            for window, r in rows:
                full = paired.get((window, privacy, factor, "ccf_full", comm_label))
                if full and r.get(metric) is not None and full.get(metric) is not None:
                    values.append(r[metric]-full[metric])
            for stat, value in stats(values).items():
                comparison[metric+"_delta_"+stat] = value
        comparisons.append(comparison)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"summary_mean_std_ci95.csv", table)
    write_csv(output/"paired_deltas.csv", comparisons)
    report = dict(expected_cases=len(cases), complete_cases=len(cases)-len(missing),
                  missing_cases=missing, integrity_failures=failures,
                  statistical_unit="disjoint chronological window; CI descriptive, temporal dependence possible",
                  deadline_note="factor < 1 is an infeasible control under fixed observed service times",
                  comm_note="communication volume and bandwidth are explicit assumptions, not Alibaba fields",
                  acceptance="complete and integrity-valid does not imply CCF improves outcomes")
    atomic_json(output/"inspection.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["ccf_full", "no_cabin"])
    parser.add_argument("--factors", nargs="+", type=float, default=[1.0])
    parser.add_argument("--privacy", nargs="+", choices=SCENARIOS, default=["high"])
    parser.add_argument("--window-limit", type=int, default=0)
    parser.add_argument("--machine-fraction", type=float, default=1.0)
    parser.add_argument("--arrival-scale", type=float, default=1.0)
    parser.add_argument("--cabin-policy", choices=CABIN_POLICIES3, default="legacy_mean")
    parser.add_argument("--guard-margin", type=float, default=0.05)
    parser.add_argument("--max-wait-factor", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--comm-bytes", nargs="+", type=float, default=[0.0],
                        help="Modeled bytes per interacting pair; 0 is the zero-communication control")
    parser.add_argument("--comm-weights", nargs="+", type=float, default=[0.0])
    parser.add_argument("--behavior-model", choices=MODELS, default="median",
                        help="historical median baseline or typed graph predictor")
    parser.add_argument("--intra-bps", type=float, default=1e9)
    parser.add_argument("--inter-bps", type=float, default=1e8)
    parser.add_argument("--behavior-update", choices=("online", "frozen"), default="frozen")
    parser.add_argument("--require-clean", action="store_true",
                        help="Require a committed clean Git checkout for frozen experiments")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--queue-policy", choices=("oracle", "historical"), default="oracle")
    parser.add_argument("--candidate-queue", choices=("deadline", "shortest", "fresh", "fresh_shared", "response_shared", "resource_response_shared", "resource_aging_shared", "scarcity_shared"), default="deadline")
    parser.add_argument("--reserve-scarce", action="store_true")
    parser.add_argument("--reserve-waiting-high", action="store_true")
    parser.add_argument("--placement-policy", choices=("standard", "queue_pressure", "balanced_guard", "adaptive_guard", "forecast_guard"), default="standard")
    parser.add_argument("--behavior-signal", choices=("legacy", "resource_time"), default="legacy")
    args = parser.parse_args()
    if args.intra_bps < args.inter_bps:
        parser.error("intra-bps must be >= inter-bps")
    if args.behavior_update == "online" and args.behavior_model != "median":
        parser.error("online updates are supported only for median")
    if args.workers < 1:
        parser.error("workers must be positive")
    inputs, output = Path(args.inputs).resolve(), Path(args.output_dir).resolve()
    manifest = json.loads((inputs/"manifest.json").read_text())
    windows = manifest["windows"][:args.window_limit or None]
    code = PROJECT_ROOT
    hashes = {name: digest(inputs/name) for name in
              ["manifest.json", "machines.csv", "training.csv"] + [w["file"] for w in windows]}
    code_hashes = hash_code(code)
    source = source_context(WORKSPACE_ROOT)
    if args.require_clean and not source["clean"]:
        parser.error("--require-clean requires committed source and a clean worktree")
    runtime = environment()
    requirements = {p.name: digest(p) for p in WORKSPACE_ROOT.glob("requirements*.txt")}
    if not windows:
        parser.error("input manifest has no selected windows")
    comm_settings = [(bytes_, weight) for bytes_ in args.comm_bytes for weight in args.comm_weights]
    config = dict(version=VERSION, protocol_version=2, input_hashes=hashes, code_hashes=code_hashes,
                  source=source, environment=runtime, requirements=requirements,
                  methods=args.methods, factors=args.factors, privacy=args.privacy,
                  windows=[w["name"] for w in windows], machine_fraction=args.machine_fraction,
                  cabin_policy=args.cabin_policy, guard_margin=args.guard_margin,
                  arrival_scale=args.arrival_scale, max_wait_factor=args.max_wait_factor,
                  behavior_model=args.behavior_model, behavior_update=args.behavior_update,
                  queue_policy=args.queue_policy, reserve_scarce=args.reserve_scarce,
                  candidate_queue=args.candidate_queue,
                  reserve_waiting_high=args.reserve_waiting_high,
                  placement_policy=args.placement_policy,
                  behavior_signal=args.behavior_signal,
                  seed=args.seed, comm_bytes=args.comm_bytes, comm_weights=args.comm_weights,
                  intra_bps=args.intra_bps, inter_bps=args.inter_bps)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    protocol = output/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != config:
        raise SystemExit("Protocol/input/code changed. Choose a new output directory; old metrics cannot be reused.")
    cases = []
    for window in windows:
        for privacy in args.privacy:
            for factor in args.factors:
                for bytes_, weight in comm_settings:
                    label = f"b{bytes_:g}_w{weight:g}"
                    for method in args.methods:
                        relative = f"{window['name']}/{privacy}/df{factor:g}/{label}/{method}"
                        command = [sys.executable, str(module_path_for("ccf_replay_v3.py")),
                                   "--tasks", str(inputs/window["file"]),
                                   "--machines", str(inputs/"machines.csv"),
                                   "--training", str(inputs/"training.csv"),
                                   "--output-dir", str(output/relative), "--method", method,
                                   "--privacy", privacy, "--deadline-factor", str(factor),
                                   "--max-wait-factor", str(args.max_wait_factor),
                                   "--machine-fraction", str(args.machine_fraction),
                                   "--arrival-scale", str(args.arrival_scale),
                                   "--cabin-policy", args.cabin_policy,
                                   "--guard-margin", str(args.guard_margin),
                                   "--seed", str(args.seed),
                                   "--comm-bytes", str(bytes_), "--comm-weight", str(weight),
                                   "--intra-bps", str(args.intra_bps),
                                   "--inter-bps", str(args.inter_bps)]
                        command += ["--behavior-model", args.behavior_model, "--behavior-update", args.behavior_update]
                        command += ["--queue-policy", args.queue_policy, "--behavior-signal", args.behavior_signal,
                                    "--candidate-queue", args.candidate_queue, "--placement-policy", args.placement_policy]
                        if args.reserve_scarce:
                            command.append("--reserve-scarce")
                        if args.reserve_waiting_high:
                            command.append("--reserve-waiting-high")
                        cases.append(dict(window=window["name"], privacy=privacy, factor=factor,
                                          method=method, comm_label=label,
                                          relative=relative, command=command,
                                          fingerprint=fingerprint))
    if args.inspect_only:
        report = summarize(output, cases)
        print(json.dumps(report, indent=2))
        if report["missing_cases"] or report["integrity_failures"]:
            raise SystemExit(1)
        return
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
        if valid_completion(case_dir, fingerprint):
            return case, "cached", 0
        completed.unlink(missing_ok=True)
        started = time.perf_counter()
        with open(case_dir/"run.log", "w", encoding="utf-8") as log:
            process = subprocess.run(case["command"], stdout=log, stderr=subprocess.STDOUT,
                                     env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        if process.returncode:
            return case, "failed", time.perf_counter()-started
        metrics = json.loads((case_dir/"metrics.json").read_text())
        if metrics["version"] != VERSION:
            raise ValueError("Unexpected replay version")
        if hash_code(code) != code_hashes or source_context(WORKSPACE_ROOT) != source:
            raise ValueError("Source changed during execution; case is not accepted")
        if any(digest(inputs/name) != expected for name, expected in hashes.items()):
            raise ValueError("Inputs changed during execution; case is not accepted")
        atomic_json(completed, dict(**completion(case_dir, fingerprint), finished=time.time()))
        return case, "completed", time.perf_counter()-started

    try:
        if protocol.exists() and json.loads(protocol.read_text()) != config:
            raise SystemExit("Protocol/input/code changed. Choose a new output directory.")
        atomic_json(protocol, config)
        invocation = output / "invocations"
        invocation.mkdir(exist_ok=True)
        atomic_json(invocation / f"{time.time_ns()}.json", dict(
            command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
            cwd=os.getcwd(), started=time.time(), workers=args.workers,
            source=source, environment=runtime))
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
        if state["failed"] or report["missing_cases"] or report["integrity_failures"]:
            raise SystemExit(1)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
