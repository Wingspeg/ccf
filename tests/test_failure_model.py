"""The shared outage schedule must equal the one FusedReplay builds itself.

`FusedReplay` carries its own copy of the construction so that the verified
reproduction artifacts keep their recorded code hashes. The SOTA baselines use
`ccf.scheduling.failure_model`. This test pins the two to the same output, so
a method compared under failure injection always sees the same machines go
down at the same instants.

Runnable directly (`python3 tests/test_failure_model.py`) or under pytest.
"""

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from ccf.scheduling.failure_model import FailurePlan, build_failure_schedule
from ccf.scheduling.fused_scheduler import FusedReplay, Model


def _fixture():
    machines = [
        {"machine_id": f"m{index:03d}", "cpu": 16.0, "memory": 64.0, "gpu": 0.0,
         "cabin": f"c{index % 5}", "trusted": index % 2 == 0, "gpu_type": ""}
        for index in range(40)
    ]
    tasks = [
        {"worker_name": f"t{index:04d}", "release": float(index), "duration": 3.0,
         "cpu": 1.0, "memory": 1.0, "gpu": 0.0, "high_security": index % 4 == 0,
         "job_name": f"job{index % 7}"}
        for index in range(60)
    ]
    model = Model(max_wait=300, tee_time_factor=1.1, tee_memory_extra=1,
                  intra_pair_time=0.1, inter_pair_time=1, shared_time_scale=300,
                  static_reserve=0.5, graph_weight=2.0, behavior_weight=0.5,
                  cabin_weight=2.0)
    training = [{"workload": "w", "duration": 2.0 + index % 5} for index in range(20)]
    return tasks, machines, model, training


SPECS = [
    {"seed": 1, "fraction": 0.05, "start": 0.3, "end": 0.6},
    {"seed": 7, "fraction": 0.25, "start": 0.0, "end": 1.0},
    {"seed": 12345, "fraction": 1.0, "start": 0.5, "end": 0.55},
]


def test_shared_schedule_matches_fused_replay():
    for spec in SPECS:
        tasks, machines, model, training = _fixture()
        replay = FusedReplay(tasks, machines, training, model, policy="ours", failures=dict(spec))
        horizon_end = max(t["release"] for t in tasks) + model.max_wait
        events, outages = build_failure_schedule(
            [m["machine_id"] for m in machines], min(t["release"] for t in tasks), horizon_end, spec)
        assert replay._failure_events == events, spec
        assert replay.machine_outages == outages, spec


def test_plan_walks_the_same_transitions():
    tasks, machines, model, training = _fixture()
    spec = {"seed": 3, "fraction": 0.2, "start": 0.2, "end": 0.4}
    plan = FailurePlan([m["machine_id"] for m in machines], min(t["release"] for t in tasks),
                       max(t["release"] for t in tasks) + model.max_wait, spec)
    replay = FusedReplay(tasks, machines, training, model, policy="ours", failures=dict(spec))
    for moment in sorted({event[0] for event in replay._failure_events}):
        plan.crash_due(moment)
        replay._apply_failures(moment, [])
        assert sorted(plan.down) == sorted(replay.down), moment
    assert plan.next_time() is None


def test_spec_validation():
    tasks, machines, model, training = _fixture()
    ids = [m["machine_id"] for m in machines]
    for bad in ({"seed": 1, "fraction": 0.05, "start": 0.3},
                {"seed": True, "fraction": 0.05, "start": 0.3, "end": 0.6},
                {"seed": 1, "fraction": 0.0, "start": 0.3, "end": 0.6},
                {"seed": 1, "fraction": 0.05, "start": 0.6, "end": 0.3},
                {"seed": 1, "fraction": 0.05, "start": 0.3, "end": 1.5}):
        try:
            build_failure_schedule(ids, 0.0, 100.0, bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted an invalid spec: {bad}")


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_"):
            function()
            print(f"{name}: ok")
