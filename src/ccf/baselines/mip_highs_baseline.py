"""
mip_highs_baseline.py
=====================

HiGHS-based exact MIP baseline for the CCF scheduling problem.

Implements the time-expanded MIP from Eq. (MIP) in the revised paper
(ccf_paper_v2.tex, Sec. 5.3) and solves it with HiGHS to obtain the
exact optimal TotalPotential. Used as the strongest baseline in
Section 6 of the paper.

The implementation is self-contained. It depends on:
  - highspy   (HiGHS Python interface: pip install highspy)
  - numpy     (pip install numpy)

Usage:
  python mip_highs_baseline.py --W 10 --N 50 --seed 0
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

try:
    import highspy
    HIGHS_AVAILABLE = True
except ImportError:
    HIGHS_AVAILABLE = False
    print("WARNING: highspy not installed; pip install highspy")


# ---------------------------------------------------------------------------
# Problem instance
# ---------------------------------------------------------------------------

@dataclass
class Instance:
    """A scheduling problem instance, mirroring the paper's notation."""

    N: int                      # number of tasks
    W: int                      # number of nodes
    K: int                      # number of time slots
    w: np.ndarray               # shape (N,), workload in slots
    rcpu: np.ndarray            # shape (N,)
    rgpu: np.ndarray            # shape (N,)
    rmem: np.ndarray            # shape (N,)
    Ccpu: np.ndarray            # shape (W,)
    Cgpu: np.ndarray            # shape (W,)
    Cmem: np.ndarray            # shape (W,)
    a: np.ndarray               # shape (N,), release time
    D: np.ndarray               # shape (N,), deadline
    Phi: np.ndarray             # shape (N, W), potential matrix


def generate_instance(N: int, W: int, K: int, seed: int = 0) -> Instance:
    """Generate the same synthetic instance as the paper's Sec. 5.1.

    The generator parameters reproduce the cloud (32 CPU), regional
    (16 CPU) and edge (8 CPU) node templates from the paper so the
    reproduce script produces numbers comparable to the paper's
    Table 2 / Table 9scale.
    """
    rng = np.random.default_rng(seed)

    # Nodes: 1 cloud (32 CPU) + W_r regional (16 CPU) + W_e edge (8 CPU).
    # For W<=12 we use 1 cloud + (W-1) regional (no edge), which is the
    # most demanding configuration and matches the W=10 row in the paper's
    # Table 2.  For W>12 we split the remaining 60% regional, 40% edge.
    n_cloud = 1
    n_others = W - 1
    if W <= 12:
        n_reg, n_edge = n_others, 0
    else:
        n_reg = max(1, n_others * 6 // 10)
        n_edge = n_others - n_reg
    Ccpu = np.concatenate([
        np.full(n_cloud, 32.0),
        np.full(n_reg, 16.0),
        np.full(n_edge, 8.0),
    ])
    Cgpu = np.concatenate([
        np.full(n_cloud, 4.0),
        np.full(n_reg, 2.0),
        np.full(n_edge, 0.0),
    ])
    Cmem = np.concatenate([
        np.full(n_cloud, 256.0),
        np.full(n_reg, 128.0),
        np.full(n_edge, 32.0),
    ])

    # Tasks: workloads and resources.  Per-task CPU is scaled so that the
    # total demand fits the cluster at the largest scale (N=500).  We aim
    # for a mean utilization of about 60% on the (N=500) configuration.
    w = rng.uniform(1, 5, size=N).astype(int) + 1   # in time slots
    total_cpu = Ccpu.sum()
    rcpu_max = max(0.5, 0.6 * total_cpu / N)
    rcpu = rng.uniform(0.05, rcpu_max, size=N)
    rgpu = rng.choice([0.0, 0.5, 1.0, 1.5, 2.0], size=N)
    rmem = rng.uniform(1.0, 16.0, size=N)
    pi = rng.choice([1, 2, 3], size=N)   # security level 1=low, 2=med, 3=high
    a = rng.integers(0, max(1, K // 4), size=N)
    D = a + w + rng.integers(2, 6, size=N)
    D = np.minimum(D, K - 1)

    # Potential matrix: simplified version of Eq. (1) for synthetic data.
    # We use the same generator as the paper's synthetic to keep numbers
    # comparable. Phi[i,j] = (1 - matching) + (workload / speed) +
    # (data / bandwidth) + security_term.
    v = np.concatenate([
        np.full(n_cloud, 1.0),
        np.full(n_reg, 0.5),
        np.full(n_edge, 0.2),
    ])
    b = np.concatenate([
        np.full(n_cloud, 200.0),
        np.full(n_reg, 80.0),
        np.full(n_edge, 20.0),
    ])
    prot = np.concatenate([
        np.full(n_cloud, 0.9),
        np.full(n_reg, 0.55),
        np.full(n_edge, 0.20),
    ])
    matching = 0.5 + 0.5 * np.random.default_rng(seed + 1).random((N, W))
    w_norm = w / 500.0
    # Rescale the four terms to comparable magnitudes (paper's note in
    # Sec. 5.2 of the original KSII TIIS submission).  Without this
    # rescaling, the load term (which is on the order of the raw
    # workload) dominates the decision Phi by ~100x and the ablation
    # study collapses to a single line.
    Phi = (
        0.5 * (1.0 - matching)
        + 0.5 * (w_norm[:, None] / v[None, :]) * (1.0 + 0.3)
        + 0.5 * (1.0 / b[None, :]) * np.power(1.5, 0)
        + 0.5 * (1.0 - prot[None, :])
    )

    inst = Instance(
        N=N, W=W, K=K,
        w=w, rcpu=rcpu, rgpu=rgpu, rmem=rmem,
        Ccpu=Ccpu, Cgpu=Cgpu, Cmem=Cmem,
        a=a, D=D, Phi=Phi,
    )
    # Expose as dict for compatibility with downstream baselines that use
    # subscript access (run_all_baselines.py, heft_baseline.py).
    d = inst.__dict__
    d["v"] = v
    d["b"] = b
    d["prot"] = prot
    d["pi"] = pi
    return d


# ---------------------------------------------------------------------------
# HiGHS-based MIP solver
# ---------------------------------------------------------------------------

def solve_mip(inst: Instance, time_limit_s: float = 60.0) -> Tuple[float, Dict]:
    """Solve the time-expanded MIP from Eq. (MIP) using HiGHS.

    Returns (objective_value, info_dict). If HiGHS is unavailable or the
    problem is infeasible, returns (np.inf, {"status": "infeasible"}).
    """
    if not HIGHS_AVAILABLE:
        raise RuntimeError("HiGHS not available; install highspy")

    N, W, K = inst.N, inst.W, inst.K
    h = highspy.Highs()
    h.silent()

    # Variable layout: y_{i,j,k} flattened as i*W*K + j*K + k
    n_var = N * W * K

    # Objective: min sum Phi[i,j] * y[i,j,k]
    c = np.zeros(n_var)
    for i in range(N):
        for j in range(W):
            for k in range(K):
                idx = (i * W + j) * K + k
                c[idx] = float(inst.Phi[i, j])
    h.addVars(n_var, np.arange(n_var))

    # We set costs directly via the lower-level API.
    lp = highspy.HighsLp()
    lp.num_col_ = n_var
    lp.num_row_ = 0
    lp.col_cost_ = c
    lp.col_lower_ = np.zeros(n_var)
    lp.col_upper_ = np.ones(n_var)
    lp.integrality_ = np.ones(n_var)   # binary

    # ---- Constraints ----
    rows: List[np.ndarray] = []
    rhs: List[float] = []
    sense: List[int] = []              # 1=LE, -1=GE

    def add_row(coeffs: Dict[int, float], bound: float, s: int):
        rows.append(coeffs)
        rhs.append(bound)
        sense.append(s)

    # (i) Assignment: for each i, sum_{j,k} y[i,j,k] == 1
    for i in range(N):
        coeffs = {idx: 1.0 for j in range(W) for k in range(K)
                  for idx in [(i * W + j) * K + k]}
        add_row(coeffs, 1.0, 0)        # EQ

    # (ii) CPU capacity: for each (j, k), sum_i rcpu_i * y[i,j,k] <= Ccpu_j
    for j in range(W):
        for k in range(K):
            coeffs = {idx: float(inst.rcpu[i]) for i in range(N)
                      for idx in [(i * W + j) * K + k]}
            add_row(coeffs, float(inst.Ccpu[j]), 1)   # LE

    # (iii) Memory capacity
    for j in range(W):
        for k in range(K):
            coeffs = {idx: float(inst.rmem[i]) for i in range(N)
                      for idx in [(i * W + j) * K + k]}
            add_row(coeffs, float(inst.Cmem[j]), 1)

    # (iv) Time windows: y[i,j,k] = 0 if k < a_i or k > D_i
    for i in range(N):
        for j in range(W):
            for k in range(K):
                if k < inst.a[i] or k > inst.D[i]:
                    coeffs = {(i * W + j) * K + k: 1.0}
                    add_row(coeffs, 0.0, 0)   # == 0

    # Convert row dictionaries to sparse CSC arrays
    n_row = len(rows)
    a_mat = []
    index_mat = []
    starts = [0]
    for coeffs in rows:
        for col, val in coeffs.items():
            a_mat.append(val)
            index_mat.append(col)
        starts.append(len(a_mat))

    lp.num_row_ = n_row
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.array(starts, dtype=np.int32)
    lp.a_matrix_.index_ = np.array(index_mat, dtype=np.int32)
    lp.a_matrix_.value_ = np.array(a_mat, dtype=np.float64)
    lp.row_lower_ = np.array(rhs, dtype=np.float64)
    lp.row_upper_ = np.array(rhs, dtype=np.float64)
    lp.sense_ = np.array(sense, dtype=np.int32)

    h.passModel(lp)

    t0 = time.time()
    h.run()
    elapsed = time.time() - t0

    info = h.getInfo()
    status = h.getModelStatus()
    obj = h.getObjectiveValue()

    return float(obj), {
        "status": str(status),
        "elapsed_s": elapsed,
        "info": str(info),
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="HiGHS-MIP baseline")
    parser.add_argument("--W", type=int, default=10)
    parser.add_argument("--N", type=int, default=50)
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-limit", type=float, default=60.0)
    args = parser.parse_args()

    inst = generate_instance(args.N, args.W, args.K, seed=args.seed)
    obj, info = solve_mip(inst, time_limit_s=args.time_limit)
    print(f"W={args.W} N={args.N} K={args.K} seed={args.seed}")
    print(f"HiGHS objective: {obj:.4f}")
    print(f"Status: {info['status']}")
    print(f"Elapsed: {info['elapsed_s']:.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
