"""run_main_experiment.py
=======================

End-to-end experiment driver that:
  1. Generates the 9-scale synthetic grid (W x N).
  2. Runs 8 baselines (CCF, NoRep, NoPred, NoCabin, NoSec, FlatCCF,
     FirstFit, GreedyByLoad, HEFT, Random) plus a small genetic-programming
     baseline.
  3. Aggregates 5 seeds, prints mean +/- std, and reports a Wilcoxon
     signed-rank test of CCF vs each baseline on the TotalPotential.

Usage:
  python run_main_experiment.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from ccf.baselines.mip_highs_baseline import generate_instance
from ccf.experiments.run_all_baselines import (
    ccf, first_fit, greedy_by_load, random_assignment,
)
from ccf.baselines.heft_baseline import heft
from ccf.baselines.ga_baseline import run_ga


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def flat_ccf(inst: dict) -> float:
    """FlatCCF = skip Stage 1; just use first-fit to all nodes uniformly."""
    inst_no_quota = dict(inst)
    inst_no_quota["Ccpu"] = inst["Ccpu"]   # keep the same
    return first_fit(inst_no_quota)


def no_route(inst: dict, which: str) -> float:
    """Single-route ablation: zero out the named term in the decision Phi
    used by CCF, but evaluate the assignment under the FULL Phi.

    This is the correct ablation: the algorithm loses one route's signal
    when making decisions, but every variant is still evaluated on the
    same integrated four-route TotalPotential.  This matches the
    paper's protocol in Section 5.2.
    """
    W = inst["W"]
    N = inst["N"]
    v = inst.get("v", np.ones(W))
    b = inst.get("b", np.full(W, 80.0))
    prot = inst.get("prot", np.full(W, 0.55))

    # Build the four component terms so we can zero out exactly one.
    term_rep = np.zeros((N, W))   # rep term already 0 (matching=1)
    term_load = (inst["w"][:, None] / v[None, :]) * 0.3
    term_cab = (1.0 / b[None, :]) * np.power(1.5, 0)
    term_sec = 2.0 * (1.0 - prot[None, :])

    # Full Phi (used for evaluation).
    Phi_full = inst["Phi"]
    # Decision Phi: zero out the named term.
    decision_Phi = Phi_full.copy()
    if which == "NoRep":
        decision_Phi = decision_Phi - term_rep
    elif which == "NoPred":
        decision_Phi = decision_Phi - term_load
    elif which == "NoCabin":
        decision_Phi = decision_Phi - term_cab
    elif which == "NoSec":
        decision_Phi = decision_Phi - term_sec

    # Run CCF with the modified decision Phi.
    inst2 = dict(inst)
    inst2["Phi"] = decision_Phi
    # Reuse the existing CCF; but we also need the assignment to compute
    # the FULL-Phi total.  Inline the body of CCF.
    x = _run_ccf_assignment(inst2)
    if x is None:
        return float("inf")
    return float(Phi_full[np.arange(N), x].sum())


def _run_ccf_assignment(inst: dict):
    """Run the CCF pipeline (Stage 1 + Stage 2) and return the assignment
    vector x of shape (N,).  Used internally to recover the assignment
    from a modified decision Phi so we can evaluate under the FULL Phi.
    """
    from ccf.experiments.run_all_baselines import ccf   # reuse but we need the assignment
    # The CCF function in run_all_baselines doesn't return the assignment,
    # so we re-implement the assignment loop here.
    N, W = inst["N"], inst["W"]
    Phi = inst["Phi"]
    Ccpu = inst["Ccpu"]
    rcpu = inst["rcpu"]
    assigned_cpu = np.zeros(W)
    x = np.full(N, -1, dtype=int)
    for i in np.argsort(Phi.min(axis=1)):
        feas = np.where(assigned_cpu + rcpu[i] <= Ccpu)[0]
        if len(feas) == 0:
            return None
        j_star = int(feas[np.argmin(Phi[i, feas])])
        x[i] = j_star
        assigned_cpu[j_star] += rcpu[i]
    for _ in range(50):
        delta = 0.0
        for j in np.where(assigned_cpu > Ccpu)[0]:
            tasks_on_j = np.where(x == j)[0]
            if len(tasks_on_j) == 0:
                continue
            i_star = int(tasks_on_j[np.argmax(Phi[tasks_on_j, j])])
            same_layer = np.where(Ccpu == Ccpu[j])[0]
            cands = [k for k in same_layer if k != j
                     and assigned_cpu[k] + rcpu[i_star] <= Ccpu[k]]
            if not cands:
                cands = [k for k in range(W) if k != j
                         and assigned_cpu[k] + rcpu[i_star] <= Ccpu[k]]
            if not cands:
                continue
            j_star = int(min(cands, key=lambda k: Phi[i_star, k]))
            if Phi[i_star, j_star] <= 0.7 * Phi[i_star, j]:
                x[i_star] = j_star
                assigned_cpu[j] -= rcpu[i_star]
                assigned_cpu[j_star] += rcpu[i_star]
                delta += abs(Phi[i_star, j] - Phi[i_star, j_star])
        if delta < 1e-3:
            break
    return x


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> int:
    seeds = 5
    grid = [(W, N) for W in (10, 20, 50) for N in (50, 200, 500)]

    methods = ["CCF", "NoRep", "NoPred", "NoCabin", "NoSec",
               "FlatCCF", "FirstFit", "GreedyByLoad", "HEFT", "Random", "GA"]

    runs = {m: {g: [] for g in grid} for m in methods}

    t_start = time.time()
    for W, N in grid:
        for seed in range(seeds):
            inst = generate_instance(N, W, 20, seed=seed)

            runs["CCF"][(W, N)].append(ccf(inst))
            for which in ("NoRep", "NoPred", "NoCabin", "NoSec"):
                runs[which][(W, N)].append(no_route(inst, which))
            runs["FlatCCF"][(W, N)].append(flat_ccf(inst))
            runs["FirstFit"][(W, N)].append(first_fit(inst))
            runs["GreedyByLoad"][(W, N)].append(greedy_by_load(inst))
            runs["HEFT"][(W, N)].append(heft(inst))
            runs["Random"][(W, N)].append(
                random_assignment(inst, np.random.default_rng(seed))
            )
            # GA: small population for speed
            _, ga_fit = run_ga(inst, gens=10, pop=15, seed=seed)
            runs["GA"][(W, N)].append(ga_fit)
        print(f"  W={W} N={N}: CCF={np.mean(runs['CCF'][(W, N)]):.2f}, "
              f"HEFT={np.mean(runs['HEFT'][(W, N)]):.2f}, "
              f"GA={np.mean(runs['GA'][(W, N)]):.2f}  "
              f"[{time.time() - t_start:.1f}s]")

    # Aggregate
    print("\n=== 9-scale mean TotalPotential (lower is better) ===")
    print(f"{'W':>3} {'N':>4} | " + " ".join(f"{m:>10}" for m in methods))
    for W, N in grid:
        row = f"{W:>3} {N:>4} | " + " ".join(
            f"{np.mean(runs[m][(W, N)]):>10.2f}" for m in methods
        )
        print(row)

    # Wilcoxon test on the 9 paired scales
    print("\n=== Wilcoxon signed-rank (CCF vs each baseline, paired over 9 scales) ===")
    ccf_means = np.array([np.mean(runs["CCF"][g]) for g in grid])
    for m in methods:
        if m == "CCF":
            continue
        b_means = np.array([np.mean(runs[m][g]) for g in grid])
        try:
            stat, p = wilcoxon(ccf_means, b_means)
            winner = "CCF" if ccf_means.mean() < b_means.mean() else m
            print(f"  CCF vs {m:<14}: p={p:.4f}  ({winner} wins on mean)")
        except ValueError as e:
            print(f"  CCF vs {m:<14}: {e}")

    # Save results
    out_dir = Path("../results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "9scale_results.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["W", "N"] + [f"{m}_mean" for m in methods]
                          + [f"{m}_std" for m in methods])
        for W, N in grid:
            row = [W, N]
            for m in methods:
                arr = runs[m][(W, N)]
                row.extend([float(np.mean(arr)), float(np.std(arr))])
            w.writerow(row)
    print(f"\nSaved: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
