#!/usr/bin/env python3
"""window_diagnostics.py
=======================

Print the per-window values and the per-window paired differences of a
metric across two blocks or two methods.

Used to check whether a difference reported in the manuscript is carried by
every window or by one window, and to compare the load of two disjoint
periods of the trace.

Usage
-----
    python3 window_diagnostics.py \
        --metric sla_failure_rate --metric mean_wait_time \
        --block dev=../results/replay_v3_main_commguard_m001 \
        --block holdout=../results/replay_v3_holdout_commguard_m001 \
        --method ccf_full --method no_cabin
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import json
from pathlib import Path


def load_block(root):
    root = Path(root)
    rows = {}
    for path in sorted(root.glob("**/metrics.json")):
        data = json.loads(path.read_text())
        parts = path.relative_to(root).parts
        window = data.get("window") or parts[0]
        rows[(window, data["privacy_scenario"], float(data["deadline_factor"]),
               data["method"])] = data
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", action="append", required=True)
    parser.add_argument("--method", action="append", required=True)
    parser.add_argument("--metric", action="append", required=True)
    parser.add_argument("--privacy", default="high")
    parser.add_argument("--factor", type=float, default=1.0)
    args = parser.parse_args()

    blocks = {}
    for item in args.block:
        label, _, path = item.partition("=")
        blocks[label] = load_block(path)

    windows = sorted({key[0] for rows in blocks.values() for key in rows})
    for metric in args.metric:
        print(f"\n### {metric}")
        header = f"{'window':<12}"
        for label in blocks:
            for method in args.method:
                header += f"{label[:6]+'/'+method.replace('no_','-')[:14]:>24}"
        print(header)
        for window in windows:
            line = f"{window:<12}"
            for label, rows in blocks.items():
                for method in args.method:
                    data = rows.get((window, args.privacy, args.factor, method))
                    value = data.get(metric) if data else None
                    line += f"{('%.4f' % value) if value is not None else '--':>24}"
            print(line)
        # paired difference between the first method and the second
        if len(args.method) >= 2:
            print(f"  paired difference ({args.method[0]} - {args.method[1]}):")
            for label, rows in blocks.items():
                deltas = []
                for window in windows:
                    a = rows.get((window, args.privacy, args.factor, args.method[0]))
                    b = rows.get((window, args.privacy, args.factor, args.method[1]))
                    if a and b and a.get(metric) is not None and b.get(metric) is not None:
                        deltas.append(a[metric] - b[metric])
                signs = "".join("+" if d > 0 else ("-" if d < 0 else "0") for d in deltas)
                print(f"    {label:<12} {['%.4f' % d for d in deltas]}  signs={signs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
