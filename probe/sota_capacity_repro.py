"""Reproduce the SOTA capacity violation at a larger prefix."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "ccf-code-project" / "code" / "src"))

from ccf.analysis.audit_fused_scheduler import audit
from ccf.data.continuous_fused_input import prepare_continuous
from ccf.scheduling.failure_model import FailurePlan
from ccf.scheduling.fused_scheduler import Model
from ccf.baselines.sota_baselines import espresso_schedule, rubick_schedule

root = Path.home() / "ccf-paper-v2" / "data" / "window_00_only"
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
spec = {"seed": 1, "fraction": 0.05, "start": 0.3, "end": 0.6}

model = Model(max_wait=300, tee_time_factor=1.1, tee_memory_extra=1,
              intra_pair_time=0.1, inter_pair_time=1, shared_time_scale=300,
              static_reserve=0.5, graph_weight=2.0, behavior_weight=0.5, cabin_weight=2.0)

for name, fn in (("espresso", espresso_schedule), ("rubick", rubick_schedule)):
    tasks, machines = prepare_continuous(root, max_tasks=limit)
    plan = FailurePlan([m["machine_id"] for m in machines],
                       min(t["release"] for t in tasks),
                       max(t["release"] for t in tasks) + model.max_wait, spec)
    started = time.monotonic()
    rows = fn(tasks, machines, model, plan=plan)
    elapsed = time.monotonic() - started
    print(f"{name}: rows={len(rows)} ledger={len(plan.ledger)} elapsed={elapsed:.1f}s")
    try:
        audit(tasks, machines, rows, model,
              failure_ledger=plan.ledger, machine_outages=plan.outages)
        print(f"{name}: audit passed")
    except ValueError as exc:
        print(f"{name}: audit FAILED -> {exc}")
