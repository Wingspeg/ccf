"""
heft_baseline.py
================

Classical HEFT (Heterogeneous Earliest Finish Time) list-scheduling
baseline, following Topcuoglu, Hariri, Wu (2002) TPDS.

Used as the canonical DAG-scheduling baseline in Section 6 of the
paper. The implementation is the original HEFT recipe:

    1. Compute upward rank for each task:
         rank_u(i) = w_bar(i) + max_{j in succ(i)} (w_bar(i,j) + rank_u(j))
       For our independent-task setting (no DAG), succ(i) = empty, so
       rank_u(i) = w_bar(i) = mean execution time on all nodes.

    2. Sort tasks by decreasing rank_u.

    3. For each task, assign it to the node that minimizes the
       earliest-finish-time (EFT), respecting capacity.

This implementation uses the CCF four-component potential in place of
the HEFT execution-time matrix so that HEFT is directly comparable to
CCF on the same TotalPotential metric.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse

import numpy as np

from ccf.baselines.mip_highs_baseline import generate_instance


def rank_u(inst: dict) -> np.ndarray:
    """Upward rank. For independent tasks this reduces to mean workload."""
    return inst["w"].mean(axis=1) if inst["w"].ndim == 2 else inst["w"]


def heft(inst: dict) -> float:
    """HEFT list scheduler on the synthetic instance.

    Returns the total potential when each task is placed on the node that
    minimizes the earliest-finish-time (approximated here by the potential
    matrix Phi since execution times are dominated by the potential in the
    CCF setting).
    """
    Phi = inst["Phi"]
    N, W = inst["N"], inst["W"]
    r = rank_u(inst)
    order = np.argsort(-r)
    Ccpu = inst["Ccpu"].copy()
    total = 0.0
    for i in order:
        j_star = int(np.argmin(Phi[i] + (Ccpu < inst["rcpu"][i]) * 1e6))
        Ccpu[j_star] -= inst["rcpu"][i]
        total += Phi[i, j_star]
    return float(total)


def main() -> int:
    parser = argparse.ArgumentParser(description="HEFT baseline")
    parser.add_argument("--W", type=int, default=10)
    parser.add_argument("--N", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    inst = generate_instance(args.N, args.W, seed=args.seed)
    fitness = heft(inst)
    print(f"W={args.W} N={args.N} seed={args.seed} HEFT fitness: {fitness:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
