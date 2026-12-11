"""Run matched fused-scheduler controls on one <=1000-task case.

This is an exploratory comparison driver. It writes no files and never claims
that a component is useful without a paired result showing a difference.
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from ccf.analysis.audit_fused_scheduler import audit
from ccf.scheduling.ccf_replay_v2 import load_csv, prepare
from ccf.scheduling.fused_scheduler import FusedReplay, Model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--window", required=True)
    parser.add_argument("--limit", type=int, default=0, metavar="0 or positive",
                        help="0 replays all tasks in the selected window")
    parser.add_argument("--machine-fraction", type=float, required=True)
    parser.add_argument("--arrival-scale", type=float, required=True)
    parser.add_argument("--privacy", choices=("low", "medium", "high"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--policies", nargs="+", choices=FusedReplay.POLICIES,
                        default=("secure_load", "secure_locality", "secure_static_reserve",
                                 "secure_first_fit", "secure_random_fit"))
    parser.add_argument("--max-wait", type=float, required=True)
    parser.add_argument("--tee-time-factor", type=float, required=True)
    parser.add_argument("--tee-memory-extra", type=float, required=True)
    parser.add_argument("--intra-pair-time", type=float, required=True)
    parser.add_argument("--inter-pair-time", type=float, required=True)
    parser.add_argument("--shared-time-scale", type=float, required=True)
    parser.add_argument("--static-reserve", type=float, required=True)
    parser.add_argument("--graph-weight", type=float, required=True)
    parser.add_argument("--behavior-weight", type=float, required=True)
    parser.add_argument("--cabin-weight", type=float, required=True)
    args = parser.parse_args()
    root = Path(args.inputs)
    manifest = json.loads((root / "manifest.json").read_text())
    window = next((w for w in manifest["windows"] if w["name"] == args.window), None)
    if window is None:
        parser.error("window missing from manifest")
    window_path = root / window["file"]
    tasks, machines = prepare(window_path, root / "machines.csv", args.privacy, args.seed,
                              args.machine_fraction, args.arrival_scale)
    if args.limit < 0:
        parser.error("limit must be zero or positive")
    if args.limit:
        tasks = tasks[:args.limit]
    training = load_csv(root / "training.csv")
    if (args.limit and len(tasks) != args.limit) or not training:
        parser.error("invalid task or training input")
    if any(float(t["completed_at"]) >= float(window["trace_origin"]) for t in training):
        parser.error("training is not strictly complete before evaluation")
    base = dict(max_wait=args.max_wait, tee_time_factor=args.tee_time_factor,
                tee_memory_extra=args.tee_memory_extra, intra_pair_time=args.intra_pair_time,
                inter_pair_time=args.inter_pair_time, shared_time_scale=args.shared_time_scale,
                static_reserve=args.static_reserve, graph_weight=args.graph_weight,
                behavior_weight=args.behavior_weight, cabin_weight=args.cabin_weight)
    results = []
    for policy in args.policies:
        rows = FusedReplay(tasks, machines, training, Model(**base), policy=policy,
                           policy_seed=args.seed).run()
        results.append(dict(policy=policy, metrics=audit(tasks, machines, rows, Model(**base))))
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (root / "manifest.json", window_path, root / "machines.csv", root / "training.csv")}
    print(json.dumps(dict(tasks=args.limit, machine_count=len(machines), config=base,
                          input_sha256=files, scenario=dict(privacy=args.privacy, seed=args.seed,
                          machine_fraction=args.machine_fraction, arrival_scale=args.arrival_scale),
                          policy_seed=args.seed,
                          results=results), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
