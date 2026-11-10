"""Independently check a fused replay's allocations and summarize outcomes."""
import math
import statistics
from collections import Counter, defaultdict

from ccf.scheduling.task_resource_graph import RESOURCES, gpu_compatible


def audit(tasks, machines, rows, model, background=()):
    machine_map = {m["machine_id"]: m for m in machines}
    task_map = {t["worker_name"]: t for t in tasks}
    if len(task_map) != len(tasks) or len(rows) != len(tasks):
        raise ValueError("task or result count mismatch")
    seen, events = set(), []
    jobs = defaultdict(Counter)
    for b in background:
        events.append((min(float(t["release"]) for t in tasks), 1, b["machine_id"],
                       [float(b[k]) for k in RESOURCES]))
        events.append((float(b["finish"]), 0, b["machine_id"],
                       [-float(b[k]) for k in RESOURCES]))
    for row in rows:
        tid = row["worker_name"]
        if tid in seen or tid not in task_map:
            raise ValueError("duplicate or unknown result")
        seen.add(tid)
        task = task_map[tid]
        release = float(task["release"])
        if row["status"] == "rejected":
            if abs(float(row["decision_time"]) - release - model.max_wait) > 1e-7:
                raise ValueError("invalid rejection time")
            continue
        if row["status"] != "scheduled":
            raise ValueError("unknown status")
        mid = row["assigned_machine"]
        machine = machine_map[mid]
        if row["assigned_cabin"] != machine["cabin"] or row["trusted"] != machine["trusted"]:
            raise ValueError("invalid machine metadata")
        if task["high_security"] and not machine["trusted"]:
            raise ValueError("security violation")
        if not gpu_compatible(task, machine):
            raise ValueError("GPU type compatibility violation")
        start, finish = float(row["start_time"]), float(row["finish_time"])
        if start < release - 1e-7 or start > release + model.max_wait + 1e-7:
            raise ValueError("invalid start time")
        communication = float(row["communication_time"])
        job = task.get("job_name")
        prior = jobs[job] if job else {}
        same = prior.get(machine["cabin"], 0)
        expected_comm = same * model.intra_pair_time + (sum(prior.values()) - same) * model.inter_pair_time
        if abs(communication - expected_comm) > 1e-7:
            raise ValueError("invalid modeled communication")
        if job:
            jobs[job][machine["cabin"]] += 1
        expected = float(task["duration"]) * (model.tee_time_factor if task["high_security"] else 1.0) + communication
        if not math.isfinite(communication) or communication < 0 or abs(finish - start - expected) > 1e-7:
            raise ValueError("invalid completion time")
        demand = [float(task[k]) + (model.tee_memory_extra if k == "memory" and task["high_security"] else 0)
                  for k in RESOURCES]
        if any(abs(float(row["effective_" + k]) - demand[i]) > 1e-7 for i, k in enumerate(RESOURCES)):
            raise ValueError("invalid effective demand")
        events.extend(((start, 1, mid, demand), (finish, 0, mid, [-v for v in demand])))
    used = {mid: [0.0] * len(RESOURCES) for mid in machine_map}
    total = [sum(float(m[k]) for m in machine_map.values()) for k in RESOURCES]
    trusted_total = [sum(float(m[k]) for m in machine_map.values() if m["trusted"]) for k in RESOURCES]
    integral = [0.0] * len(RESOURCES)
    trusted_integral = [0.0] * len(RESOURCES)
    high_occupancy = [0.0] * len(RESOURCES)
    occupied = [0.0] * len(RESOURCES)
    trusted_occupied = [0.0] * len(RESOURCES)
    start_horizon = min(float(t["release"]) for t in tasks)
    end_horizon = max([start_horizon] + [e[0] for e in events] +
                      [float(r["decision_time"]) for r in rows if r["status"] == "rejected"])
    last = start_horizon
    for timestamp, _, mid, change in sorted(events, key=lambda event: (event[0], event[1])):
        elapsed = timestamp - last
        for i in range(len(RESOURCES)):
            integral[i] += occupied[i] * elapsed
            trusted_integral[i] += trusted_occupied[i] * elapsed
            if total[i] > 0 and occupied[i] / total[i] >= 0.9:
                high_occupancy[i] += elapsed
        last = timestamp
        for i, key in enumerate(RESOURCES):
            used[mid][i] += change[i]
            occupied[i] += change[i]
            if machine_map[mid]["trusted"]:
                trusted_occupied[i] += change[i]
            if used[mid][i] < -1e-7 or used[mid][i] > float(machine_map[mid][key]) + 1e-7:
                raise ValueError("capacity accounting violation")
    if any(abs(x) > 1e-7 for values in used.values() for x in values):
        raise ValueError("resource leak")
    result = {}
    for name, predicate in (("all", lambda t: True), ("sensitive", lambda t: t["high_security"]),
                            ("ordinary", lambda t: not t["high_security"])):
        group = [r for r in rows if predicate(task_map[r["worker_name"]])]
        accepted = [r for r in group if r["status"] == "scheduled"]
        waits = sorted(float(r["start_time"]) - float(task_map[r["worker_name"]]["release"]) for r in accepted)
        result[name] = dict(tasks=len(group), rejected=len(group) - len(accepted),
                            mean_accepted_wait=statistics.mean(waits) if waits else None,
                            p95_accepted_wait=waits[math.ceil(.95 * len(waits)) - 1] if waits else None)
    result["modeled_communication_time"] = sum(float(r["communication_time"]) for r in rows if r["status"] == "scheduled")
    horizon = end_horizon - start_horizon
    result["pressure_observation"] = dict(
        horizon=horizon,
        mean_utilization={k: integral[i] / (horizon * total[i]) if horizon > 0 and total[i] > 0 else None
                          for i, k in enumerate(RESOURCES)},
        mean_trusted_utilization={k: trusted_integral[i] / (horizon * trusted_total[i])
                                  if horizon > 0 and trusted_total[i] > 0 else None
                                  for i, k in enumerate(RESOURCES)},
        fraction_time_at_least_90_percent={k: high_occupancy[i] / horizon if horizon > 0 and total[i] > 0 else None
                                           for i, k in enumerate(RESOURCES)})
    return result
