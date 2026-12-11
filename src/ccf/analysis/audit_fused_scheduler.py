"""Independently check a fused replay's allocations and summarize outcomes."""
import math
import statistics
from collections import Counter, defaultdict

from ccf.scheduling.task_resource_graph import RESOURCES, gpu_compatible


def audit(tasks, machines, rows, model, background=(), failure_ledger=(), machine_outages=()):
    machine_map = {m["machine_id"]: m for m in machines}
    task_map = {t["worker_name"]: t for t in tasks}
    if len(task_map) != len(tasks) or len(rows) != len(tasks):
        raise ValueError("task or result count mismatch")
    # Failure ledger: one entry per placement aborted by a machine crash.
    interrupted = {}
    for entry in failure_ledger:
        tid = entry["task_id"]
        if tid not in task_map or tid in interrupted:
            raise ValueError("invalid failure ledger entry")
        if entry["machine_id"] not in machine_map:
            raise ValueError("failure ledger references unknown machine")
        if float(entry["crash_time"]) < float(entry["start_time"]) - 1e-7:
            raise ValueError("failure ledger interval is negative")
        aborted = task_map[tid]
        expected_demand = [float(aborted[k]) + (model.tee_memory_extra
                                                if k == "memory" and aborted["high_security"] else 0)
                           for k in RESOURCES]
        if any(abs(float(entry["demand"][i]) - expected_demand[i]) > 1e-7
               for i in range(len(RESOURCES))):
            raise ValueError("failure ledger demand does not match the task")
        interrupted[tid] = entry
    outages = defaultdict(list)
    for mid, down_time, up_time in machine_outages:
        if mid not in machine_map or float(up_time) <= float(down_time):
            raise ValueError("invalid machine outage")
        outages[mid].append((float(down_time), float(up_time)))
    for windows in outages.values():
        windows.sort()
        for earlier, later in zip(windows, windows[1:]):
            if later[0] < earlier[1] - 1e-7:
                raise ValueError("overlapping machine outages")

    def unavailable_at(mid, moment):
        return any(down - 1e-7 <= moment <= up + 1e-7 for down, up in outages.get(mid, ()))

    def spans_outage(mid, start, finish):
        return any(start < up - 1e-7 and finish > down + 1e-7 for down, up in outages.get(mid, ()))

    for entry in interrupted.values():
        if not unavailable_at(entry["machine_id"], float(entry["crash_time"])):
            raise ValueError("aborted placement outside a machine outage")
    # A run with failures carries an explicit placement sequence so the cabin
    # history can be rebuilt; a run without them must not carry the column.
    sequenced = any("placement_seq" in row for row in rows)
    if sequenced and not failure_ledger:
        raise ValueError("placement sequence without a failure ledger")
    if failure_ledger and not sequenced:
        raise ValueError("failure ledger without a placement sequence")
    if failure_ledger and machine_outages and len(interrupted) != len(failure_ledger):
        raise ValueError("failure ledger entries are not unique")
    seen, events = set(), []
    jobs = defaultdict(Counter)
    for b in background:
        events.append((min(float(t["release"]) for t in tasks), 1, b["machine_id"],
                       [float(b[k]) for k in RESOURCES]))
        events.append((float(b["finish"]), 0, b["machine_id"],
                       [-float(b[k]) for k in RESOURCES]))
    for entry in interrupted.values():
        demand = [float(x) for x in entry["demand"]]
        events.append((float(entry["start_time"]), 1, entry["machine_id"], demand))
        events.append((float(entry["crash_time"]), 0, entry["machine_id"], [-v for v in demand]))
    for row in rows:
        tid = row["worker_name"]
        if tid in seen or tid not in task_map:
            raise ValueError("duplicate or unknown result")
        seen.add(tid)
        task = task_map[tid]
        release = float(task["release"])
        if row["status"] == "rejected":
            decision = float(row["decision_time"])
            if tid in interrupted:
                # An interrupted task keeps its original deadline but is only
                # examined again after the crash, so it can be rejected late.
                if decision < release + model.max_wait - 1e-7:
                    raise ValueError("invalid rejection time")
            elif abs(decision - release - model.max_wait) > 1e-7:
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
        if tid in interrupted:
            if start < float(interrupted[tid]["crash_time"]) - 1e-7:
                raise ValueError("replacement started before the crash")
        elif start < release - 1e-7 or start > release + model.max_wait + 1e-7:
            raise ValueError("invalid start time")
        if spans_outage(mid, start, finish):
            raise ValueError("placement spans a machine outage")
        communication = float(row["communication_time"])
        job = task.get("job_name")
        if not sequenced:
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
    if sequenced:
        # Rebuild the same-job cabin history across aborted and final
        # placements in the scheduler's own placement order. The scheduler
        # keeps an aborted placement in the job's prior, so every placement,
        # aborted or not, contributes one count at its own sequence number.
        placements = []
        for entry in failure_ledger:
            placements.append((entry["placement_seq"], entry["task_id"],
                               task_map[entry["task_id"]].get("job_name"),
                               machine_map[entry["machine_id"]]["cabin"], None))
        for row in rows:
            if row["status"] == "scheduled":
                placements.append((row["placement_seq"], row["worker_name"],
                                   task_map[row["worker_name"]].get("job_name"),
                                   machine_map[row["assigned_machine"]]["cabin"], row))
        sequences = [item[0] for item in placements]
        if any(not isinstance(s, int) or isinstance(s, bool) for s in sequences) \
                or len(set(sequences)) != len(sequences):
            raise ValueError("invalid placement sequence")
        counts = defaultdict(Counter)
        for _, _, job, cabin, row in sorted(placements, key=lambda item: item[0]):
            if row is not None:
                prior = counts[job] if job else {}
                same = prior.get(cabin, 0)
                expected_comm = (same * model.intra_pair_time
                                 + (sum(prior.values()) - same) * model.inter_pair_time)
                if abs(float(row["communication_time"]) - expected_comm) > 1e-7:
                    raise ValueError("invalid modeled communication")
            if job:
                counts[job][cabin] += 1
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
