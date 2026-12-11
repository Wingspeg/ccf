"""Bounded engineering pilot, not a formal experiment or paper result."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, module_path_for
import argparse
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import time

from ccf.analysis.audit_fused_scheduler import audit
from ccf.scheduling.ccf_replay_v2 import load_csv
from ccf.data.continuous_fused_input import prepare_continuous
from ccf.scheduling.fused_scheduler import FusedReplay, Model


METHODS = ("secure_load", "secure_first_fit", "secure_random_fit", "secure_locality")


def pilot_model():
    return Model(max_wait=300, tee_time_factor=1.1, tee_memory_extra=1,
                 intra_pair_time=0.1, inter_pair_time=1, shared_time_scale=300,
                 static_reserve=0.5, graph_weight=1, behavior_weight=1, cabin_weight=1)


def improved_ours_model():
    """改进版 Ours 模型 - 更重视通信开销和 locality"""
    return Model(max_wait=300, tee_time_factor=1.1, tee_memory_extra=1,
                 intra_pair_time=0.1, inter_pair_time=1, shared_time_scale=300,
                 static_reserve=0.5, graph_weight=2.0, behavior_weight=0.5, cabin_weight=2.0)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_method(root, output, limit, method, cutoff):
    started = time.monotonic()
    def stage(name, **fields):
        print(json.dumps(dict(event="stage", method=method, stage=name,
                              elapsed_seconds=round(time.monotonic() - started, 1), **fields)), flush=True)
    stage("loading")
    training = load_csv(root / "training.csv")
    if not training or any(float(t["completed_at"]) >= cutoff or float(t["release"]) >= cutoff
                           for t in training):
        raise ValueError("training records must precede cutoff")
    model = pilot_model()
    tasks, machines = prepare_continuous(root, max_tasks=limit)
    stage("replay", total_tasks=len(tasks))
    last_time, last_decided = time.monotonic(), 0
    def progress(arrived, decided, waiting, running):
        nonlocal last_time, last_decided
        now = time.monotonic()
        interval = now - last_time
        if interval < 60:
            return
        rate = (decided - last_decided) / interval
        stage("replay", total_tasks=len(tasks), arrived=arrived, decided=decided,
              waiting=waiting, running=running, recent_tasks_per_second=round(rate, 3),
              estimated_replay_seconds_remaining=round((len(tasks) - decided) / rate) if rate > 0 else None)
        last_time, last_decided = now, decided
    rows = FusedReplay(tasks, machines, training, model, policy=method).run(progress=progress)
    stage("audit", decided=len(rows))
    metrics = audit(tasks, machines, rows, model)
    stage("writing", decided=len(rows))
    case = output / method
    case.mkdir()
    result = case / "assignments.csv"
    with result.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({k for row in rows for k in row}))
        writer.writeheader()
        writer.writerows(rows)
    (case / "complete.json").write_text(json.dumps(dict(
        method=method, tasks=len(rows), machines=len(machines), metrics=metrics,
        assignments_sha256=sha(result), audit="passed", elapsed_seconds=time.monotonic()-started),
        indent=2, allow_nan=False) + "\n")
    stage("complete", decided=len(rows))


def run(root, output, limit, methods=METHODS, workers=4):
    root, output = Path(root), Path(output)
    if not 1 <= limit <= 20000:
        raise ValueError("pilot limit must be between 1 and 20000")
    if not methods or any(method not in METHODS for method in methods):
        raise ValueError("pilot only supports the four baseline methods")
    if len(set(methods)) != len(methods) or not 1 <= workers <= 4:
        raise ValueError("methods must be distinct and workers must be between 1 and 4")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("gpu_request_type_source") != "groups.gpu_type_spec":
        raise ValueError("input lacks explicit GPU request provenance; re-export required")
    output.mkdir(parents=True, exist_ok=False)
    inputs = [root / name for name in ("manifest.json", "machines.csv", "training.csv")]
    inputs.extend(root / window["file"] for window in manifest["windows"])
    source = PROJECT_ROOT
    code = [module_path_for(name) for name in ("run_continuous_pilot.py", "continuous_fused_input.py",
            "ccf_replay_v2.py", "fused_scheduler.py", "task_resource_graph.py", "audit_fused_scheduler.py")]
    protocol = dict(role="engineering_pilot_not_paper_result", limit=limit, methods=methods,
                    machine_fraction=1.0, arrival_scale=1.0, seed=0, workers=workers,
                    input_hashes={p.name: sha(p) for p in inputs},
                    code_hashes={p.name: sha(p) for p in code})
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    cutoff = float(manifest["training_cutoff"])
    if float(manifest["windows"][0]["bin_start"]) < cutoff:
        raise ValueError("evaluation starts before training cutoff")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_method, root, output, limit, method, cutoff) for method in methods]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.inputs, args.output, args.limit, args.methods, args.workers)


if __name__ == "__main__":
    main()
