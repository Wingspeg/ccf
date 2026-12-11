#!/usr/bin/env python3
"""Dump metrics for the older result trees whose layout is <root>/<method>/<method>/.

extract_metrics.py assumes the revision chain's <base>/<wave>/window_00/<method>
layout; the zero-failure baseline lives under ccf-paper-v2/results in a
different shape, so it needs its own walker.
"""

import json
import sys
from pathlib import Path

METHODS = [
    "ours",
    "secure_load",
    "secure_first_fit",
    "secure_random_fit",
    "secure_locality",
    "rubick",
    "espresso",
]


def main():
    results = Path(sys.argv[1])
    for root in sys.argv[2:]:
        print("###", root)
        for method in METHODS:
            base = results / root / method
            hits = sorted(base.rglob("complete.json")) if base.exists() else []
            if not hits:
                print(f"  {method}\tMISSING")
                continue
            data = json.loads(hits[0].read_text())
            metrics = data.get("metrics") or {}
            allm = metrics.get("all") or {}
            sha = (data.get("assignments_sha256") or "")[:12]
            print(
                "  {m}\t{audit}\ttasks={tasks}\trejected={rej}\t"
                "mean_wait={mw}\tp95={p95}\tsha12={sha}\telapsed={el}".format(
                    m=method,
                    audit=data.get("audit"),
                    tasks=data.get("tasks"),
                    rej=allm.get("rejected"),
                    mw=allm.get("mean_accepted_wait"),
                    p95=allm.get("p95_accepted_wait"),
                    sha=sha,
                    el=data.get("elapsed_formatted"),
                )
            )


if __name__ == "__main__":
    main()
