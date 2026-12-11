#!/usr/bin/env python3
"""Read-only SQLite export: historical training + disjoint temporal test windows."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import hashlib
import json
import math
import sqlite3
from pathlib import Path

from ccf.scheduling.ccf_replay_v2 import atomic_json, write_csv


VALID = """duration_s > 0 AND arrival_time IS NOT NULL
 AND cpu_request IS NOT NULL AND cpu_request >= 0
 AND memory_request_gb IS NOT NULL AND memory_request_gb >= 0
 AND gpu_request IS NOT NULL AND gpu_request >= 0
 AND COALESCE(cpu_request,0)+COALESCE(memory_request_gb,0)+COALESCE(gpu_request,0)>0"""
FIELDS = """worker_name, job_name, task_name, gpu_type, workload,
 arrival_time AS release, duration_s AS duration, cpu_request AS cpu,
 memory_request_gb AS memory, gpu_request AS gpu"""


def build(db, output, windows=5, per_window=5000, training_limit=10000,
          development_manifest=None, full_evaluation=False):
    if windows < 1 or (not full_evaluation and per_window < 1) or training_limit < 0:
        raise ValueError("Invalid export counts")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output/"manifest.json").exists():
        raise FileExistsError("Input manifest already exists; reuse it or choose a new output directory")
    conn = sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        instance_columns = {r[1] for r in conn.execute("PRAGMA table_info(ccf_instances)")}
        has_requests = "groups" in tables and "job_id" in instance_columns
        request_field = (", COALESCE((SELECT gpu_type_spec FROM groups g "
                         "WHERE g.job_id = ccf_instances.job_id), '') AS requested_gpu_type"
                         if has_requests else ", '' AS requested_gpu_type")
        lower, upper = conn.execute(f"SELECT MIN(arrival_time), MAX(arrival_time) FROM ccf_instances WHERE {VALID}").fetchone()
        if lower is None or upper <= lower:
            raise ValueError("No nonempty trace time span")
        training_cutoff = cutoff = lower + (upper-lower)*0.2
        provenance = {}
        if development_manifest is not None:
            manifest_path = Path(development_manifest)
            raw = manifest_path.read_bytes()
            development = json.loads(raw)
            last_release = max(w["trace_origin"]+w["release_span_s"] for w in development["windows"])
            cutoff = math.nextafter(last_release, math.inf)
            training_cutoff = float(development["training_cutoff"])
            if not training_cutoff < cutoff < upper:
                raise ValueError("No chronological holdout remains after the development windows")
            provenance = dict(role="reserved_final_holdout", development_last_release=last_release,
                              development_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                              use_for_tuning=False)
        training_query = (
            f"SELECT {FIELDS}{request_field}, instance_end_time AS completed_at FROM ccf_instances WHERE {VALID} "
            "AND arrival_time < ? AND instance_end_time < ? ORDER BY arrival_time, worker_name"
        )
        training_params = (training_cutoff, training_cutoff)
        if training_limit:
            training_query += " LIMIT ?"
            training_params += (training_limit,)
        training = [dict(r) for r in conn.execute(training_query, training_params)]
        if not training:
            raise ValueError("No completed historical training records")
        machines = [dict(r) for r in conn.execute("""SELECT machine_id, COALESCE(gpu_type,'') AS gpu_type,
            cpu_capacity AS cpu, memory_capacity_gb AS memory, gpu_capacity AS gpu
            FROM machines WHERE cpu_capacity > 0 AND memory_capacity_gb > 0
            AND gpu_capacity >= 0 ORDER BY machine_id""")]
        for m in machines:
            # Derived solely from machine specification, not future placement labels.
            m["cabin"] = f"gpu={m['gpu_type']}|cpu={m['cpu']:g}|mem={m['memory']:g}|gpus={m['gpu']:g}"
        if not machines:
            raise ValueError("No valid machines")
        write_csv(output/"machines.csv", machines)
        write_csv(output/"training.csv", training)
        manifest = dict(version="paper-v2-inputs-1", source=str(Path(db).resolve()),
                        training_cutoff=training_cutoff, training_rows=len(training), machines=len(machines),
                        evaluation_start=cutoff, **provenance,
                        full_evaluation=bool(full_evaluation),
                        gpu_request_type_source=("groups.gpu_type_spec" if has_requests else "unavailable"),
                        temporal_unit="trace seconds", synthetic_fields=["cabin", "security", "trust", "deadline"],
                        task_dependencies="not inferred; instances replay independently", windows=[])
        for index in range(windows):
            start = cutoff + (upper-cutoff)*index/windows
            end = cutoff + (upper-cutoff)*(index+1)/windows
            query = (f"SELECT {FIELDS}{request_field} FROM ccf_instances WHERE {VALID} AND arrival_time >= ? "
                     "AND arrival_time < ? ORDER BY arrival_time, worker_name")
            params = (start, end if index+1 < windows else math.nextafter(end, math.inf))
            if not full_evaluation:
                query += " LIMIT ?"
                params += (per_window,)
            rows = [dict(r) for r in conn.execute(query, params)]
            if not full_evaluation and len(rows) != per_window:
                raise ValueError(f"Window {index} has only {len(rows)} rows; expected {per_window}")
            if any(not math.isfinite(float(r[k])) for r in rows for k in ("release", "duration", "cpu", "memory", "gpu")):
                raise ValueError("Non-finite trace values")
            origin = min(r["release"] for r in rows)
            for r in rows:
                r["trace_release"] = r["release"]
                r["release"] -= origin
            name = f"window_{index:02d}"
            write_csv(output/(name+".csv"), rows)
            manifest["windows"].append(dict(name=name, file=name+".csv", rows=len(rows),
                                            bin_start=start, bin_end=end, trace_origin=origin,
                                            release_span_s=max(r["release"] for r in rows)))
            print(f"EXPORTED {name} rows={len(rows)} span_s={manifest['windows'][-1]['release_span_s']}", flush=True)
        atomic_json(output/"manifest.json", manifest)
        return manifest
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--per-window", type=int, default=5000)
    parser.add_argument("--training-limit", type=int, default=10000,
                        help="0 exports all eligible training records")
    parser.add_argument("--full-evaluation", action="store_true",
                        help="export all valid evaluation rows in every time window")
    parser.add_argument("--holdout-after", help="Development manifest; reserve strictly later task arrivals")
    args = parser.parse_args()
    build(args.db, args.output_dir, args.windows, args.per_window, args.training_limit,
          args.holdout_after, args.full_evaluation)


if __name__ == "__main__":
    main()
