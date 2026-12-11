"""Continuous full-range baseline runner; not validated for production scale."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, module_path_for
import argparse
import concurrent.futures
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

from ccf.experiments.run_continuous_pilot import METHODS, _run_method, pilot_model, sha


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def validate_case(output, method, expected, machines):
    complete = json.loads((output / method / "complete.json").read_text())
    if (complete["method"] != method or complete["audit"] != "passed" or
            complete["tasks"] != expected or complete["machines"] != machines):
        raise ValueError("case metadata mismatch")
    if complete["assignments_sha256"] != sha(output / method / "assignments.csv"):
        raise ValueError("assignment hash mismatch")


def run(root, output, workers=4, resume=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    manifest = json.loads((root / "manifest.json").read_text())
    if not manifest.get("full_evaluation") or manifest.get("gpu_request_type_source") != "groups.gpu_type_spec":
        raise ValueError("full evaluation and GPU request provenance are required")
    windows = manifest["windows"]
    if not windows or float(windows[0]["bin_start"]) < float(manifest["training_cutoff"]):
        raise ValueError("invalid evaluation interval")
    expected = sum(int(w["rows"]) for w in windows)
    if expected < 1:
        raise ValueError("empty evaluation")
    inputs = [root / name for name in ("manifest.json", "machines.csv", "training.csv")]
    inputs.extend(root / window["file"] for window in windows)
    code = PROJECT_ROOT
    codefiles = [module_path_for(name) for name in ("run_continuous_full.py", "run_continuous_pilot.py",
        "continuous_fused_input.py", "ccf_replay_v2.py", "fused_scheduler.py",
        "task_resource_graph.py", "audit_fused_scheduler.py", "behavior_models.py",
        "behavior_gnn_numpy.py")]
    protocol = dict(role="continuous_full_baselines", methods=METHODS,
                    expected_tasks=expected, machine_fraction=1.0, arrival_scale=1.0,
                    initial_state="empty_at_evaluation_start", scenario="high", seed=0,
                    model=asdict(pilot_model()), policy_seed=0,
                    workers=workers, executable=sys.executable, python=sys.version,
                    input_hashes={p.name: sha(p) for p in inputs},
                    code_hashes={p.name: sha(p) for p in codefiles})
    if resume:
        existing = json.loads((output / "protocol.json").read_text())
        if existing != json.loads(json.dumps(protocol)):
            raise ValueError("resume protocol, inputs, or code do not match")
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
        else:
            if case.exists():
                preserved = output / "interrupted"
                preserved.mkdir(exist_ok=True)
                case.rename(preserved / f"{method}-{time.time_ns()}")
            pending.append(method)
    cutoff = float(manifest["training_cutoff"])
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_method, root, output, None, method, cutoff): method for method in pending}
        for future in concurrent.futures.as_completed(futures):
            method = futures[future]
            try:
                future.result()
                validate_case(output, method, expected, int(manifest["machines"]))
                result = dict(method=method, status="passed")
            except Exception as exc:
                result = dict(method=method, status="failed", error=repr(exc))
            results.append(result)
            write_json(output / "progress.json", dict(cases=results, total=len(METHODS)))
            print(json.dumps(result), flush=True)
    success = len(results) == len(METHODS) and all(r["status"] == "passed" for r in results)
    write_json(output / "summary.json", dict(complete=success, cases=results))
    if not success:
        raise RuntimeError("one or more baseline cases failed; do not use results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.inputs, args.output, args.workers, args.resume)


if __name__ == "__main__":
    main()
