#!/usr/bin/env python3
"""Print metrics and the identifying protocol fields for explicitly named cases.

Usage: dump_cases.py label=/path/to/case [label=/path/to/case ...]

Used to compare a verification re-run against the run it is meant to reproduce,
so the record can say which cells carry byte-identical evidence.
"""

import json
import sys
from pathlib import Path

PROTOCOL_KEYS = (
    "scenario",
    "seed",
    "machine_fraction",
    "arrival_scale",
    "task_limit",
    "failures",
    "policy_seed",
)


def main():
    for arg in sys.argv[1:]:
        label, _, raw = arg.partition("=")
        case = Path(raw)
        complete = case / "complete.json"
        if not complete.exists():
            print(f"{label}\tMISSING\t{raw}")
            continue
        data = json.loads(complete.read_text())
        allm = (data.get("metrics") or {}).get("all") or {}
        print(
            "{label}\trejected={rej}\tmean_wait={mw}\tp95={p95}\t"
            "audit={audit}\tsha12={sha}\telapsed={el}".format(
                label=label,
                rej=allm.get("rejected"),
                mw=allm.get("mean_accepted_wait"),
                p95=allm.get("p95_accepted_wait"),
                audit=data.get("audit"),
                sha=(data.get("assignments_sha256") or "")[:12],
                el=data.get("elapsed_formatted"),
            )
        )
        proto = case / "protocol.json"
        if proto.exists():
            p = json.loads(proto.read_text())
            fields = [f"{k}={p.get(k)}" for k in PROTOCOL_KEYS if k in p]
            print(f"{label}\tprotocol\t{' '.join(fields)}")


if __name__ == "__main__":
    main()
