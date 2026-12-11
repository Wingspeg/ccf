"""
alibaba_trace_preprocess.py
===========================

Preprocess the Alibaba cluster trace v2018 into the CCF scheduling
problem instance format.

The trace files (after download from
https://github.com/alibaba/clusterdata) are:

    cluster_traces/   : machine and task events
    container_traces/ : per-container resource usage
    batch_task_traces/: batch DAG structure

This script:

    1. Loads `cluster_traces_v2018/machine_meta.csv` and groups machines
       into cloud / region / edge cabins based on their `machine_type`
       and the number of CPU cores.

    2. Loads `cluster_traces_v2018/batch_task.csv` for batch workloads
       and samples a 24-hour window.

    3. Produces a CCF instance (N tasks, W nodes, K time slots) saved as
       a numpy .npz file that the baselines can consume.

Usage:
  python alibaba_trace_preprocess.py --trace-dir /path/to/cluster-trace-v2018
                                     --out /path/to/instance.npz
                                     --W 50 --N 500 --K 20 --seed 0
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import gzip
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np


def _maybe_gzip_open(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r")


def load_machine_meta(trace_dir: str) -> Dict[int, dict]:
    """Load `machine_meta.csv` and group by machine type.

    Expected columns (Alibaba v2018):
        machine_id, machine_type, cpu_num, memory, gpu_num, status
    """
    path = os.path.join(trace_dir, "cluster_traces_v2018", "machine_meta.csv")
    machines: Dict[int, dict] = {}
    with _maybe_gzip_open(path) as f:
        header = f.readline().strip().split(",")
        idx = {name: i for i, name in enumerate(header)}
        for line in f:
            parts = line.strip().split(",")
            mid = int(parts[idx["machine_id"]])
            machines[mid] = {
                "machine_type": parts[idx["machine_type"]],
                "cpu": float(parts[idx["cpu_num"]]) if "cpu_num" in idx else 1.0,
                "memory": float(parts[idx["memory"]]) if "memory" in idx else 16.0,
                "gpu": float(parts[idx["gpu_num"]]) if "gpu_num" in idx else 0.0,
            }
    return machines


def assign_cabin(machines: Dict[int, dict], W: int, rng: np.random.Generator) -> Dict[int, int]:
    """Assign each machine to a (layer, cabin) and select up to W nodes.

    The layer is determined by machine type and CPU count:
        cloud  : cpu >= 32
        region : 8 <= cpu < 32
        edge   : cpu <  8
    Cabins are formed by clustering regional nodes with their
    neighbouring edge nodes (heuristically, by machine_type prefix).
    """
    layer_of = {}
    for mid, m in machines.items():
        if m["cpu"] >= 32:
            layer_of[mid] = "cloud"
        elif m["cpu"] >= 8:
            layer_of[mid] = "region"
        else:
            layer_of[mid] = "edge"

    by_layer = defaultdict(list)
    for mid, lay in layer_of.items():
        by_layer[lay].append(mid)

    selected: Dict[int, int] = {}
    cab_id = 0
    for lay in ("cloud", "region", "edge"):
        mids = by_layer.get(lay, [])
        rng.shuffle(mids)
        if lay == "cloud":
            for mid in mids[:1]:
                selected[mid] = -1   # cloud is its own singleton cabin
        else:
            for i, mid in enumerate(mids):
                selected[mid] = cab_id
                if (i + 1) % 5 == 0:
                    cab_id += 1
        if len(selected) >= W:
            break
    return selected


def load_batch_tasks(trace_dir: str, max_rows: int) -> List[dict]:
    """Sample batch tasks.

    Expected columns (Alibaba v2018 batch_task.csv):
        task_id, instance_num, cpu_request, memory_request, status,
        start_time, end_time, machine_id, ...
    """
    path = os.path.join(trace_dir, "cluster_traces_v2018", "batch_task.csv")
    rows: List[dict] = []
    with _maybe_gzip_open(path) as f:
        header = f.readline().strip().split(",")
        idx = {name: i for i, name in enumerate(header)}
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < len(header):
                continue
            rows.append({
                "cpu": float(parts[idx["cpu_request"]]) if "cpu_request" in idx else 0.0,
                "mem": float(parts[idx["memory_request"]]) if "memory_request" in idx else 0.0,
                "duration": float(parts[idx.get("end_time", -1)]) - float(parts[idx.get("start_time", -1)])
                              if "start_time" in idx and "end_time" in idx else 1.0,
                "status": parts[idx.get("status", -1)] if "status" in idx else "Completed",
            })
            if len(rows) >= max_rows:
                break
    return rows


def build_instance(trace_dir: str, W: int, N: int, K: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    machines = load_machine_meta(trace_dir)
    cab_assign = assign_cabin(machines, W, rng)
    mids = list(cab_assign.keys())[:W]

    Ccpu = np.array([machines[mid]["cpu"] for mid in mids])
    Cmem = np.array([machines[mid]["memory"] for mid in mids])
    Cgpu = np.array([machines[mid].get("gpu", 0.0) for mid in mids])

    tasks = load_batch_tasks(trace_dir, max_rows=N)
    if len(tasks) < N:
        # Pad with synthetic tasks if the trace does not have enough rows.
        while len(tasks) < N:
            tasks.append({"cpu": 1.0, "mem": 4.0, "duration": 1.0,
                          "status": "Completed"})
    tasks = tasks[:N]

    rcpu = np.array([t["cpu"] for t in tasks])
    rmem = np.array([t["mem"] for t in tasks])
    w = np.array([max(1.0, t["duration"]) for t in tasks])
    pi = rng.choice([1, 2, 3], size=N)

    Phi = (
        np.outer(rcpu, 1.0 / np.maximum(Ccpu, 1.0)) * 1.3
        + np.outer(np.ones(N), 1.0 - np.minimum(Ccpu / 32.0, 1.0)) * 2.0
    )

    return dict(N=N, W=W, K=K, Ccpu=Ccpu, Cmem=Cmem, Cgpu=Cgpu,
                w=w, rcpu=rcpu, rmem=rmem, pi=pi, Phi=Phi,
                cab_assign=cab_assign)


def main() -> int:
    parser = argparse.ArgumentParser(description="Alibaba trace preprocessor")
    parser.add_argument("--trace-dir", type=str, required=True,
                        help="Path to cluster-trace-v2018 directory")
    parser.add_argument("--out", type=str, required=True,
                        help="Output .npz file")
    parser.add_argument("--W", type=int, default=50)
    parser.add_argument("--N", type=int, default=500)
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    inst = build_instance(args.trace_dir, args.W, args.N, args.K, seed=args.seed)
    np.savez(args.out, **inst)
    print(f"Saved {args.out}: N={inst['N']}, W={inst['W']}, "
          f"K={inst['K']}, mean(rcpu)={float(inst['rcpu'].mean()):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
