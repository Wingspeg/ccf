"""Run one <=1000-task exploratory trace case; print JSON, never write results."""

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
    parser.add_argument("--limit", type=int, required=True, choices=range(1, 1001), metavar="1..1000")
    parser.add_argument("--policy", choices=FusedReplay.POLICIES, required=True)
    parser.add_argument("--machine-fraction", type=float, required=True)
    parser.add_argument("--arrival-scale", type=float, required=True)
    parser.add_argument("--privacy", choices=("low", "medium", "high"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--background", help="JSON list of explicit initial occupancies; finish uses replay time")
    for name in ("max-wait", "tee-time-factor", "tee-memory-extra", "intra-pair-time",
                 "inter-pair-time", "shared-time-scale", "static-reserve"):
        parser.add_argument("--" + name, type=float, required=True)
    parser.add_argument("--graph-weight", type=float, default=0.0)
    parser.add_argument("--behavior-weight", type=float, default=1.0)
    parser.add_argument("--cabin-weight", type=float, default=1.0)
    args = parser.parse_args()
    root = Path(args.inputs)
    manifest = json.loads((root / "manifest.json").read_text())
    window = next((w for w in manifest["windows"] if w["name"] == args.window), None)
    if window is None:
        parser.error("window missing from manifest")
    path = root / window["file"]
    tasks, machines = prepare(path, root / "machines.csv", args.privacy, args.seed,
                              args.machine_fraction, args.arrival_scale)
    tasks = tasks[:args.limit]
    if len(tasks) != args.limit:
        parser.error("window has fewer tasks than requested")
    training = load_csv(root / "training.csv")
    if not training or any(float(t["completed_at"]) >= float(window["trace_origin"]) for t in training):
        parser.error("training is not strictly complete before the evaluation window")
    config = Model(args.max_wait, args.tee_time_factor, args.tee_memory_extra,
                   args.intra_pair_time, args.inter_pair_time, args.shared_time_scale, args.static_reserve,
                   args.graph_weight, args.behavior_weight, args.cabin_weight)
    background_path = Path(args.background) if args.background else None
    background = json.loads(background_path.read_text()) if background_path else []
    if not isinstance(background, list):
        parser.error("background must be a JSON list")
    rows = FusedReplay(tasks, machines, training, config, policy=args.policy, background=background).run()
    report = audit(tasks, machines, rows, config, background=background)
    inputs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (root / "manifest.json", path, root / "machines.csv", root / "training.csv")}
    if background_path:
        inputs["background"] = hashlib.sha256(background_path.read_bytes()).hexdigest()
    print(json.dumps(dict(policy=args.policy, tasks=len(tasks), machine_count=len(machines),
                          input_sha256=inputs, config=asdict(config),
                          scenario=dict(privacy=args.privacy, seed=args.seed,
                                        machine_fraction=args.machine_fraction, arrival_scale=args.arrival_scale,
                                        initial_state="explicit_background" if background_path else "empty",
                                        trust_and_security="synthetic"),
                          metrics=report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
