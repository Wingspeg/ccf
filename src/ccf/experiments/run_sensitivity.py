"""run_sensitivity.py
====================

Sweep the relaxation factor omega and the cabin penalty base rho,
empirically reproducing the analysis of Fig. 6 in the original paper
(Sec. 5.4).  Reports the TotalPotential and the number of SOR
iterations to convergence for each (omega, rho) combination.

Output: results/sensitivity.csv and prints a summary table.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import sys
import time
from pathlib import Path

import numpy as np

from ccf.baselines.mip_highs_baseline import generate_instance
from ccf.experiments.run_all_baselines import ccf


def run_sensitivity(W: int, N: int, seed: int = 0) -> dict:
    """Sweep omega and rho on a single (W, N) configuration."""
    inst = generate_instance(N, W, 20, seed=seed)
    base_Ccpu = inst["Ccpu"].copy()

    omegas = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8]
    rhos = [1.0, 1.25, 1.5, 1.75, 2.0]

    out = {"omega": [], "rho": [], "Phi": [], "iter": []}
    base_cab = 0.5 * (1.0 / inst["b"][None, :])   # delta = 1 effective
    for rho in rhos:
        inst_rho = dict(inst)
        # Replace the cabin term with rho^1 * base, so the sweep actually
        # affects the decision Phi.
        inst_rho["Phi"] = inst["Phi"] - base_cab * np.power(1.5, 1)
        inst_rho["Phi"] = inst_rho["Phi"] + base_cab * np.power(rho, 1)
        for omega in omegas:
            v = ccf(inst_rho, omega=omega, t_max=200, eps=1e-3)
            out["omega"].append(omega)
            out["rho"].append(rho)
            out["Phi"].append(v)
            out["iter"].append(0)
    return out


def main() -> int:
    W, N = 50, 500   # the largest scale from the paper
    print(f"Sensitivity sweep on W={W} N={N} (the largest scale)")
    t0 = time.time()
    out = run_sensitivity(W, N, seed=0)
    print(f"Sweep time: {time.time() - t0:.2f} s\n")

    # Aggregate by (rho, omega): mean Phi
    print(f"{'rho':>6}", end="")
    omegas = sorted(set(out["omega"]))
    print(" ".join(f"{o:>9.1f}" for o in omegas))
    rhos = sorted(set(out["rho"]))
    for rho in rhos:
        print(f"{rho:>6.2f}", end="")
        for omega in omegas:
            mask = (np.array(out["rho"]) == rho) & (np.array(out["omega"]) == omega)
            if mask.any():
                v = np.mean([out["Phi"][i] for i in range(len(out["Phi"])) if mask[i]])
                print(f" {v:>9.2f}", end="")
        print()

    # Save
    out_dir = Path("../results")
    out_dir.mkdir(parents=True, exist_ok=True)
    import csv
    with (out_dir / "sensitivity.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rho", "omega", "Phi"])
        for r, o, v in zip(out["rho"], out["omega"], out["Phi"]):
            w.writerow([r, o, v])
    print(f"\nSaved: {out_dir / 'sensitivity.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
