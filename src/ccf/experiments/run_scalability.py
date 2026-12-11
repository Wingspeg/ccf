"""run_scalability.py
====================

Measure solve time of CCF across the 9-scale grid, reproducing the
analysis of Fig. 7 in the original paper (Sec. 5.2).  Reports mean
solve time over 5 seeds.

Output: results/scalability.csv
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

from ccf.baselines.mip_highs_baseline import generate_instance
from ccf.experiments.run_all_baselines import ccf, first_fit, random_assignment


def main() -> int:
    seeds = 5
    grid = [(W, N) for W in (10, 20, 50) for N in (50, 200, 500)]
    out_dir = Path("../results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "scalability.csv"

    rows = []
    print("Solve time (ms, mean over 5 seeds) across the 9 scales")
    print(f"{'W':>3} {'N':>4} {'Nvars':>8} | {'CCF':>9} {'FirstFit':>9} {'Random':>9}")
    for W, N in grid:
        n_vars = N * W
        ccf_t, ff_t, ra_t = [], [], []
        for seed in range(seeds):
            inst = generate_instance(N, W, 20, seed=seed)
            t0 = time.time(); ccf(inst); ccf_t.append((time.time() - t0) * 1000)
            t0 = time.time(); first_fit(inst); ff_t.append((time.time() - t0) * 1000)
            t0 = time.time()
            random_assignment(inst, np.random.default_rng(seed))
            ra_t.append((time.time() - t0) * 1000)
        row = {
            "W": W, "N": N, "nvars": n_vars,
            "CCF_ms": float(np.mean(ccf_t)),
            "CCF_std": float(np.std(ccf_t)),
            "FirstFit_ms": float(np.mean(ff_t)),
            "Random_ms": float(np.mean(ra_t)),
        }
        rows.append(row)
        print(f"{W:>3} {N:>4} {n_vars:>8} | {row['CCF_ms']:>7.3f}+/-{row['CCF_std']:>5.3f} "
              f"{row['FirstFit_ms']:>7.3f}  {row['Random_ms']:>7.3f}")

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nSaved: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
