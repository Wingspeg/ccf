"""smoke_test.py: quick smoke test of the 8 baseline solvers (no HiGHS, no GA)."""
import sys

import time
import numpy as np

from ccf.baselines.mip_highs_baseline import generate_instance
from ccf.experiments.run_all_baselines import ccf, first_fit, greedy_by_load, random_assignment
from ccf.baselines.heft_baseline import heft

print("W    N  |     CCF   NoPred FirstFit   Greedy     HEFT   Random |   t(s)")
print("-" * 75)

grid = [(W, N) for W in (10, 20, 50) for N in (50, 200, 500)]
t_total = time.time()
for W, N in grid:
    t0 = time.time()
    inst = generate_instance(N, W, 20, seed=0)
    inst_nopred = dict(inst)
    v = inst.get("v", np.ones(W))
    load_term = (inst["w"][:, None] / v[None, :]) * 0.3
    inst_nopred["Phi"] = inst["Phi"] - load_term
    ccf_v = ccf(inst)
    nopred_v = ccf(inst_nopred)
    ff_v = first_fit(inst)
    gl_v = greedy_by_load(inst)
    he_v = heft(inst)
    ra_v = random_assignment(inst, np.random.default_rng(0))
    dt = time.time() - t0
    print(f"{W:>3} {N:>4} | {ccf_v:>9.2f} {nopred_v:>9.2f} {ff_v:>9.2f} {gl_v:>9.2f} "
          f"{he_v:>9.2f} {ra_v:>9.2f} | {dt:>6.3f}")

print(f"\nTotal: {time.time() - t_total:.2f} s")
