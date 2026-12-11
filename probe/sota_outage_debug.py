"""Find scheduled rows that span a machine outage in a failure run."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "ccf-code-project" / "code" / "src"))

from ccf.data.continuous_fused_input import prepare_continuous
from ccf.scheduling.failure_model import FailurePlan
from ccf.scheduling.fused_scheduler import Model
from ccf.baselines.sota_baselines import espresso_schedule

root = Path.home() / "ccf-paper-v2" / "data" / "window_00_only"
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
spec = {"seed": 1, "fraction": 0.05, "start": 0.3, "end": 0.6}

tasks, machines = prepare_continuous(root, max_tasks=limit)
model = Model(max_wait=300, tee_time_factor=1.1, tee_memory_extra=1,
              intra_pair_time=0.1, inter_pair_time=1, shared_time_scale=300,
              static_reserve=0.5, graph_weight=2.0, behavior_weight=0.5, cabin_weight=2.0)
plan = FailurePlan([m["machine_id"] for m in machines],
                   min(t["release"] for t in tasks),
                   max(t["release"] for t in tasks) + model.max_wait, spec)
print("outages", len(plan.outages), "window", plan.outages[0][1], plan.outages[0][2])

rows = espresso_schedule(tasks, machines, model, plan=plan)
ledger_ids = {entry["task_id"] for entry in plan.ledger}
print("rows", len(rows), "ledger", len(plan.ledger))

outages = {}
for mid, down, up in plan.outages:
    outages[mid] = (down, up)

bad = []
for row in rows:
    if row["status"] != "scheduled":
        continue
    mid = row["assigned_machine"]
    if mid not in outages:
        continue
    down, up = outages[mid]
    start, finish = float(row["start_time"]), float(row["finish_time"])
    if start < up - 1e-7 and finish > down + 1e-7:
        bad.append((row["worker_name"], mid, start, finish, down, up,
                    row["worker_name"] in ledger_ids))
print("offending rows:", len(bad))
for item in bad[:10]:
    print(item)
