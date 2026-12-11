"""Check the refactored SOTA baselines against the pre-refactor implementation.

Runs the old and the new rubick/espresso on the same prefix with failures
disabled and compares the resulting rows field by field. Any difference is a
behaviour change and must be explained before the numbers are reused.
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "ccf-code-project" / "code" / "src"))

from ccf.scheduling.ccf_replay_v2 import load_csv
from ccf.data.continuous_fused_input import prepare_continuous
from ccf.scheduling.fused_scheduler import Model
from ccf.baselines import sota_baselines as new

OLD_PATH = Path("/tmp/cfi/code/src/ccf/baselines/sota_baselines.py")
spec = importlib.util.spec_from_file_location("sota_old", OLD_PATH)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

root = Path.home() / "ccf-paper-v2" / "data" / "window_00_only"
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20000

training = load_csv(root / "training.csv")
model = Model(max_wait=300, tee_time_factor=1.1, tee_memory_extra=1,
              intra_pair_time=0.1, inter_pair_time=1, shared_time_scale=300,
              static_reserve=0.5, graph_weight=2.0, behavior_weight=0.5, cabin_weight=2.0)

for name in ("rubick", "espresso"):
    for label, module in (("old", old), ("new", new)):
        tasks, machines = prepare_continuous(root, max_tasks=limit)
        rows = getattr(module, f"{name}_schedule")(tasks, machines, model)
        globals()[f"{label}_{name}"] = rows
        print(f"{name}/{label}: rows={len(rows)} "
              f"scheduled={sum(r['status'] == 'scheduled' for r in rows)} "
              f"rejected={sum(r['status'] == 'rejected' for r in rows)}")
    a, b = globals()[f"old_{name}"], globals()[f"new_{name}"]
    if len(a) != len(b):
        print(f"{name}: ROW COUNT MISMATCH {len(a)} vs {len(b)}")
        continue
    bad = 0
    for i, (x, y) in enumerate(zip(a, b)):
        if set(x) != set(y):
            print(f"{name}: field set differs at row {i}: {set(x) ^ set(y)}")
            bad += 1
        elif any(x[k] != y[k] for k in x):
            diff = {k: (x[k], y[k]) for k in x if x[k] != y[k]}
            print(f"{name}: row {i} differs {diff}")
            bad += 1
        if bad > 5:
            break
    print(f"{name}: identical={bad == 0}")
