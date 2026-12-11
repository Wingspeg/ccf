"""Frozen exploratory replay: per-case subprocesses, saved rows and audit.

Outputs are never overwritten. A case is complete only after independent audit.
All windows and security scenarios are development data and synthetic labels.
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
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ccf.analysis.audit_fused_scheduler import audit
from ccf.scheduling.ccf_replay_v2 import load_csv, prepare
from ccf.scheduling.fused_scheduler import FusedReplay, Model


METHODS = ("secure_load", "secure_first_fit", "secure_random_fit", "secure_locality", "ours")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def run_case(root, output, window_name, method):
    protocol = json.loads((output / "protocol.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("full_evaluation") and not protocol["limit"]:
        raise ValueError("legacy per-window runner cannot run full evaluation: "
                         "it resets cross-window state")
    window = next(w for w in manifest["windows"] if w["name"] == window_name)
    tasks, machines = prepare(root / window["file"], root / "machines.csv", protocol["privacy"],
                              protocol["seed"], protocol["machine_fraction"], protocol["arrival_scale"])
    if protocol["limit"]:
        tasks = tasks[:protocol["limit"]]
    if protocol["limit"] and len(tasks) != protocol["limit"]:
        raise ValueError("window contains fewer tasks than requested")
    training = load_csv(root / "training.csv")
    if not training or any(float(t["completed_at"]) >= float(window["trace_origin"]) for t in training):
        raise ValueError("historical training is not complete before window")
    model = Model(**protocol["model"])
    started = time.monotonic()
    rows = FusedReplay(tasks, machines, training, model, policy=method).run()
    metrics = audit(tasks, machines, rows, model)
    case = output / window_name / method
    case.mkdir(parents=True, exist_ok=False)
    rowfile = case / "assignments.csv"
    with rowfile.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    write_json(case / "complete.json", dict(window=window_name, method=method,
               metrics=metrics, assignments_sha256=sha(rowfile), tasks=len(rows),
               elapsed_seconds=time.monotonic() - started, audit="passed"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, required=True,
                   help="0 replays every task in each selected window")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--case-timeout", type=int, default=5400)
    p.add_argument("--case", nargs=2, metavar=("WINDOW", "METHOD"))
    p.add_argument("--resume", action="store_true",
                   help="reuse an existing output directory and skip audited cases")
    a = p.parse_args()
    root, out = Path(a.inputs).resolve(), Path(a.output).resolve()
    if a.case:
        run_case(root, out, *a.case)
        return
    if a.limit < 0 or not 1 <= a.workers <= 8 or a.case_timeout < 1:
        p.error("invalid limit, workers or timeout")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("full_evaluation") and not a.limit:
        p.error("legacy per-window runner cannot run full evaluation: "
                "it resets cross-window state")
    windows = [w["name"] for w in manifest["windows"]]
    if not windows or (a.limit and any(int(w["rows"]) < a.limit for w in manifest["windows"])):
        p.error("not all windows contain the requested task count")
    if a.resume:
        if not out.is_dir() or not (out / "protocol.json").is_file():
            p.error("--resume requires an existing output directory with protocol.json")
        existing_protocol = json.loads((out / "protocol.json").read_text())
        if existing_protocol.get("limit") != a.limit:
            p.error("resume limit does not match the existing protocol")
        if tuple(existing_protocol.get("windows", ())) != tuple(windows):
            p.error("resume windows do not match the existing protocol")
        if tuple(existing_protocol.get("methods", ())) != tuple(a.methods):
            p.error("resume methods do not match the existing protocol")
        write_json(out / "resume_protocol.json", dict(
            base_protocol="protocol.json", workers=a.workers,
            case_timeout=a.case_timeout, resumed_at=time.time(),
        ))
    else:
        out.mkdir(parents=True, exist_ok=False)
    files = [root / "manifest.json", root / "machines.csv", root / "training.csv"]
    files += [root / w["file"] for w in manifest["windows"]]
    code = PROJECT_ROOT
    codefiles = ("run_fused_overnight.py", "fused_scheduler.py", "task_resource_graph.py",
                 "audit_fused_scheduler.py", "ccf_replay_v2.py", "behavior_models.py", "behavior_gnn_numpy.py")
    model = Model(max_wait=300, tee_time_factor=1.1, tee_memory_extra=1,
                  intra_pair_time=0.1, inter_pair_time=1, shared_time_scale=300,
                  static_reserve=0.5, graph_weight=1, behavior_weight=1, cabin_weight=1)
    protocol = dict(limit=a.limit, windows=windows, methods=a.methods, privacy="high", seed=0,
                    machine_fraction=0.005, arrival_scale=0.1, model=asdict(model),
                    workers=a.workers, case_timeout=a.case_timeout,
                    initial_state="empty", labels="synthetic", role="exploratory_development",
                    executable=sys.executable, python=sys.version, input_hashes={x.name: sha(x) for x in files},
                    code_hashes={name: sha(module_path_for(name)) for name in codefiles})
    write_json(out / "protocol.json", protocol)
    cases = [(w, m) for w in windows for m in a.methods
             if not (out / w / m / "complete.json").is_file()]

    def launch(pair):
        w, m = pair
        log = out / (w + "-" + m + ".log")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--inputs", str(root), "--output", str(out),
               "--limit", str(a.limit), "--case", w, m]
        start = time.monotonic()
        with log.open("x") as handle:
            try:
                result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, timeout=a.case_timeout)
                status = "passed" if result.returncode == 0 and (out / w / m / "complete.json").is_file() else "failed"
            except subprocess.TimeoutExpired:
                status = "timeout"
        return dict(window=w, method=m, status=status, elapsed_seconds=time.monotonic() - start, log=log.name)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(launch, pair) for pair in cases]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            write_json(out / "progress.json", dict(finished=len(results), total=len(cases), cases=results))
            print(json.dumps(result), flush=True)
    write_json(out / "summary.json", dict(complete=all(r["status"] == "passed" for r in results), cases=results))
    if not all(r["status"] == "passed" for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
