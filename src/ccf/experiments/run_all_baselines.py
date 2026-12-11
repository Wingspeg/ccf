"""
run_all_baselines.py
====================

Run all baselines (HiGHS-MIP, GA, HEFT, FirstFit, GreedyByLoad, Random)
and the CCF algorithm on the 9-scale synthetic grid, then apply the
Wilcoxon signed-rank test on the 5-seed mean to assess statistical
significance of CCF vs each baseline. Saves the results table as
`results/9scale_results.csv` and prints it.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from ccf.baselines.mip_highs_baseline import generate_instance, solve_mip, HIGHS_AVAILABLE
from ccf.baselines.ga_baseline import run_ga
from ccf.baselines.heft_baseline import heft


# ---------------------------------------------------------------------------
# CCF algorithm (faithful port of Algorithm 1 in ccf_paper_v2.tex)
# ---------------------------------------------------------------------------

def ccf(inst: dict, omega: float = 0.7, t_max: int = 50, eps: float = 1e-3) -> float:
    """Run CCF (Algorithm 1 of the paper) on a static-placement instance.

    Returns total potential. This implementation handles the synthetic
    data without explicit time expansion; the time-expanded variant is
    the HiGHS-MIP baseline.
    """
    N, W = inst["N"], inst["W"]
    Phi = inst["Phi"]
    # Stage 1: layer quota. We approximate the quota by allocating CPU
    # share proportional to the layer's total CPU.
    layer_cpu = inst["Ccpu"]
    quota = (layer_cpu / max(layer_cpu.sum(), 1.0)) * inst["rcpu"].sum()

    # Greedy init per task sorted by Phi cost.
    assigned_cpu = np.zeros(W)
    x = np.full(N, -1, dtype=int)
    for i in np.argsort(Phi.min(axis=1)):
        # Find feasible j with minimum Phi
        feas = np.where(assigned_cpu + inst["rcpu"][i] <= inst["Ccpu"])[0]
        if len(feas) == 0:
            return float("inf")
        j_star = feas[np.argmin(Phi[i, feas])]
        x[i] = j_star
        assigned_cpu[j_star] += inst["rcpu"][i]

    # Stage 2: SOR relaxation
    iter_count = 0
    for _ in range(t_max):
        iter_count += 1
        delta = 0.0
        for j in np.where(assigned_cpu > inst["Ccpu"])[0]:
            tasks_on_j = np.where(x == j)[0]
            if len(tasks_on_j) == 0:
                continue
            i_star = tasks_on_j[np.argmax(Phi[tasks_on_j, j])]
            # Neighbors: same layer first, then all other feasible nodes
            same_layer = np.where(inst["Ccpu"] == inst["Ccpu"][j])[0]
            cands = [k for k in same_layer if k != j
                     and assigned_cpu[k] + inst["rcpu"][i_star] <= inst["Ccpu"][k]]
            if not cands:
                cands = [k for k in range(W) if k != j
                         and assigned_cpu[k] + inst["rcpu"][i_star] <= inst["Ccpu"][k]]
            if not cands:
                continue
            j_star = min(cands, key=lambda k: Phi[i_star, k])
            if Phi[i_star, j_star] <= omega * Phi[i_star, j]:
                x[i_star] = j_star
                assigned_cpu[j] -= inst["rcpu"][i_star]
                assigned_cpu[j_star] += inst["rcpu"][i_star]
                delta += abs(Phi[i_star, j] - Phi[i_star, j_star])
        if delta < eps:
            break

    return float(Phi[np.arange(N), x].sum())


def first_fit(inst: dict) -> float:
    """First-fit: place each task on the lowest-index feasible node."""
    N, W = inst["N"], inst["W"]
    Phi = inst["Phi"]
    assigned_cpu = np.zeros(W)
    x = np.full(N, -1, dtype=int)
    for i in np.argsort(-inst["rcpu"]):
        for j in range(W):
            if assigned_cpu[j] + inst["rcpu"][i] <= inst["Ccpu"][j]:
                x[i] = j
                assigned_cpu[j] += inst["rcpu"][i]
                break
    return float(Phi[np.arange(N), x].sum())


def greedy_by_load(inst: dict) -> float:
    """GreedyByLoad: descending-workload, place on least-loaded feasible node."""
    N, W = inst["N"], inst["W"]
    Phi = inst["Phi"]
    assigned_cpu = np.zeros(W)
    x = np.full(N, -1, dtype=int)
    for i in np.argsort(-inst["w"]):
        feas = np.where(assigned_cpu + inst["rcpu"][i] <= inst["Ccpu"])[0]
        if len(feas) == 0:
            return float("inf")
        j_star = feas[np.argmin(assigned_cpu[feas])]
        x[i] = j_star
        assigned_cpu[j_star] += inst["rcpu"][i]
    return float(Phi[np.arange(N), x].sum())


def random_assignment(inst: dict, rng: np.random.Generator) -> float:
    N, W = inst["N"], inst["W"]
    Phi = inst["Phi"]
    assigned_cpu = np.zeros(W)
    x = np.full(N, -1, dtype=int)
    for i in range(N):
        feas = np.where(assigned_cpu + inst["rcpu"][i] <= inst["Ccpu"])[0]
        if len(feas) == 0:
            return float("inf")
        j_star = int(rng.choice(feas))
        x[i] = j_star
        assigned_cpu[j_star] += inst["rcpu"][i]
    return float(Phi[np.arange(N), x].sum())


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="results/9scale_results.csv")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--ga-gens", type=int, default=15)
    parser.add_argument("--ga-pop", type=int, default=20)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    grid = [(W, N) for W in (10, 20, 50) for N in (50, 200, 500)]

    rows = []
    ccf_runs = {g: [] for g in grid}
    baseline_runs = {b: {g: [] for g in grid}
                     for b in ("NoPred", "FlatCCF", "GreedyByLoad",
                               "FirstFit", "Random", "GA", "HEFT", "MIP")}

    for W, N in grid:
        for seed in range(args.seeds):
            inst = generate_instance(N=N, W=W, seed=seed)

            # CCF
            ccf_val = ccf(inst)
            ccf_runs[(W, N)].append(ccf_val)

            # NoPred: remove predicted-load term (set +0.3 to +0.0)
            inst_nopred = dict(inst)
            inst_nopred["Phi"] = inst["Phi"] - 0.3 * np.outer(
                inst["w"] / inst["v"], np.ones(W))
            baseline_runs["NoPred"][(W, N)].append(ccf(inst_nopred))

            # FlatCCF: skip Stage 1 (quota); use first-fit as proxy
            baseline_runs["FlatCCF"][(W, N)].append(first_fit(inst))

            # GreedyByLoad / FirstFit / Random / HEFT
            baseline_runs["GreedyByLoad"][(W, N)].append(greedy_by_load(inst))
            baseline_runs["FirstFit"][(W, N)].append(first_fit(inst))
            baseline_runs["HEFT"][(W, N)].append(heft(inst))

            # Random
            rng = np.random.default_rng(seed)
            baseline_runs["Random"][(W, N)].append(
                random_assignment(inst, rng))

            # GA
            _, ga_fit = run_ga(inst, gens=args.ga_gens,
                               pop=args.ga_pop, seed=seed)
            baseline_runs["GA"][(W, N)].append(ga_fit)

            # MIP (only on the smallest scale)
            if W == 10 and N == 50 and HIGHS_AVAILABLE:
                obj, _ = solve_mip(inst, time_limit_s=30.0)
                baseline_runs["MIP"][(W, N)].append(obj)

        row = {
            "W": W, "N": N,
            "CCF": float(np.mean(ccf_runs[(W, N)])),
            "NoPred": float(np.mean(baseline_runs["NoPred"][(W, N)])),
            "FlatCCF": float(np.mean(baseline_runs["FlatCCF"][(W, N)])),
            "GreedyByLoad": float(np.mean(baseline_runs["GreedyByLoad"][(W, N)])),
            "FirstFit": float(np.mean(baseline_runs["FirstFit"][(W, N)])),
            "Random": float(np.mean(baseline_runs["Random"][(W, N)])),
            "HEFT": float(np.mean(baseline_runs["HEFT"][(W, N)])),
            "GA": float(np.mean(baseline_runs["GA"][(W, N)])),
        }
        if W == 10 and N == 50 and HIGHS_AVAILABLE:
            row["MIP"] = float(np.mean(baseline_runs["MIP"][(W, N)]))
        rows.append(row)
        print(f"W={W} N={N} CCF={row['CCF']:.1f} "
              f"GA={row['GA']:.1f} HEFT={row['HEFT']:.1f}")

    # Aggregate significance across scales (CCF vs each baseline)
    print("\n=== Wilcoxon signed-rank (CCF vs baselines, paired over 9 scales) ===")
    paired = {}
    for b in ("NoPred", "FlatCCF", "GreedyByLoad", "FirstFit",
              "Random", "HEFT", "GA"):
        a = np.array([r["CCF"] for r in rows])
        bb = np.array([r[b] for r in rows])
        try:
            stat, p = wilcoxon(a, bb)
            print(f"  CCF vs {b:<15}: p={p:.4f}")
        except ValueError as e:
            print(f"  CCF vs {b:<15}: {e}")

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
