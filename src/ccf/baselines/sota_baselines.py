"""
SOTA baseline implementations for CCF scheduling paper.

Implements two recent (2025) state-of-the-art scheduling algorithms:
1. Rubick (MLSys 2025) - Reconfigurability-aware scheduling
2. Espresso (INFOCOM 2025) - GPU heterogeneity-exploiting scheduling

Both are adapted to the CCF confidential computing setting.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from typing import Dict, List, Tuple

from ccf.scheduling.task_resource_graph import RESOURCES, gpu_compatible
from ccf.scheduling.failure_model import FailurePlan


def _failure_plan(tasks, machines, model, failures, plan=None):
    """Build the shared outage schedule, or None when failures are disabled.

    A caller that needs the resulting ledger can build the plan itself and
    pass it in, so that every method is driven by one schedule object.
    """
    if plan is not None:
        if failures:
            raise ValueError("pass either failures or plan, not both")
        return plan
    if not failures:
        return None
    horizon_end = max(t["release"] for t in tasks) + model.max_wait
    return FailurePlan([m["machine_id"] for m in machines],
                       min(t["release"] for t in tasks),
                       horizon_end, failures)


def rubick_schedule(tasks: List[dict], machines: List[dict], model,
                    failures=None, plan=None) -> List[dict]:
    """Rubick-style reconfigurability-aware scheduling (MLSys 2025).

    Core idea: Jobs can be reconfigured at runtime to use different parallelism
    strategies. We sort tasks by their "resource sensitivity slope" - how much
    their performance improves with additional resources. Tasks with steeper
    slopes get priority for resource allocation.

    Adapted for CCF: We treat each task's duration as inversely proportional
    to allocated resources (CPU+GPU), creating a sensitivity curve. High-security
    tasks get priority (security constraint), then we greedily allocate to
    maximize throughput.

    With `failures` the same pre-registered outage schedule that `FusedReplay`
    uses is applied: a crashed machine aborts the tasks running on it, and those
    tasks return to the queue with their original arrival, so they stay bound by
    their original waiting deadline. An aborted placement never becomes a result
    row; every task yields exactly one row, its final outcome.

    Returns list of assignment rows compatible with the audit framework.
    """
    rows = []
    machine_index = {m["machine_id"]: m for m in machines}
    machine_caps = {m["machine_id"]: {
        "cpu": m["cpu"], "gpu": m["gpu"], "memory": m["memory"]
    } for m in machines}
    available = {mid: dict(caps) for mid, caps in machine_caps.items()}
    jobs = defaultdict(lambda: defaultdict(int))  # job_name -> cabin -> count

    sorted_tasks = sorted(tasks, key=lambda t: (t["release"], -int(t["high_security"])))
    plan = _failure_plan(tasks, machines, model, failures, plan)

    pending = []
    running = []  # Min-heap: (finish_time, slot)
    active = {}   # slot -> record of the placement currently in flight
    # The slot is the placement's row index, never the task id: a task whose
    # placement was aborted comes back with a new row index, so the stale
    # completion event of the aborted placement can never release the
    # resources of the placement that replaced it.
    task_idx = 0
    current_time = sorted_tasks[0]["release"] if sorted_tasks else 0

    def sensitivity_slope(task):
        cpu_demand = task["cpu"]
        gpu_demand = task["gpu"]
        total_demand = cpu_demand + gpu_demand * 10
        return 1.0 / max(total_demand, 0.1)

    def failure_bound(moment):
        """Never step over an outage transition that is due earlier."""
        if plan is None or plan.next_time() is None:
            return moment
        return min(moment, plan.next_time())

    while task_idx < len(sorted_tasks) or pending or running:
        while running and running[0][0] <= current_time:
            finish_time, slot = heapq.heappop(running)
            record = active.pop(slot, None)
            if record is None:
                continue  # placement was aborted by a machine crash
            mid = record["machine_id"]
            available[mid]["cpu"] += record["cpu"]
            available[mid]["gpu"] += record["gpu"]
            available[mid]["memory"] += record["memory"]

        if plan is not None:
            for mid in plan.crash_due(current_time):
                for slot in [s for s, r in active.items() if r["machine_id"] == mid]:
                    record = active.pop(slot)
                    available[mid]["cpu"] += record["cpu"]
                    available[mid]["gpu"] += record["gpu"]
                    available[mid]["memory"] += record["memory"]
                    plan.record_abort(record["task"]["worker_name"], mid, record["start"],
                                      current_time, [record[k] for k in RESOURCES],
                                      record["sequence"])
                    rows[record["row_index"]] = None
                    pending.append(record["task"])

        while task_idx < len(sorted_tasks) and sorted_tasks[task_idx]["release"] <= current_time:
            pending.append(sorted_tasks[task_idx])
            task_idx += 1

        if not pending:
            if running:
                current_time = running[0][0]
            elif task_idx < len(sorted_tasks):
                current_time = sorted_tasks[task_idx]["release"]
            else:
                break
            current_time = failure_bound(current_time)
            continue

        pending.sort(key=lambda t: (-int(t["high_security"]), -sensitivity_slope(t)))

        scheduled = False
        for i, task in enumerate(pending):
            if current_time > task["release"] + model.max_wait + 1e-7:
                rows.append({
                    **task,
                    "status": "rejected",
                    "reason": "wait_limit",
                    "decision_time": task["release"] + model.max_wait,
                    "assigned_machine": None,
                    "assigned_cabin": None,
                    "trusted": None,
                })
                pending.pop(i)
                scheduled = True
                break

            best_machine = None
            best_score = float('inf')
            effective_memory = task["memory"] + (model.tee_memory_extra if task["high_security"] else 0)

            for mid, caps in available.items():
                if plan is not None and mid in plan.down:
                    continue
                if (caps["cpu"] >= task["cpu"] and
                    caps["gpu"] >= task["gpu"] and
                    caps["memory"] >= effective_memory):

                    if task["high_security"] and not machine_index[mid]["trusted"]:
                        continue

                    if not gpu_compatible(task, machine_index[mid]):
                        continue

                    cpu_waste = (caps["cpu"] - task["cpu"]) / max(caps["cpu"], 1)
                    gpu_waste = (caps["gpu"] - task["gpu"]) / max(caps["gpu"], 1)
                    mem_waste = (caps["memory"] - task["memory"]) / max(caps["memory"], 1)
                    waste_score = cpu_waste + gpu_waste + mem_waste

                    utilization_score = -(caps["cpu"] / machine_caps[mid]["cpu"] +
                                         caps["gpu"] / machine_caps[mid]["gpu"])

                    score = waste_score + 0.5 * utilization_score

                    if score < best_score:
                        best_score = score
                        best_machine = mid

            if best_machine is not None:
                duration = task["duration"] * (model.tee_time_factor if task["high_security"] else 1.0)
                finish_time = current_time + duration
                effective_memory = task["memory"] + (model.tee_memory_extra if task["high_security"] else 0)

                available[best_machine]["cpu"] -= task["cpu"]
                available[best_machine]["gpu"] -= task["gpu"]
                available[best_machine]["memory"] -= effective_memory

                cabin = machine_index[best_machine]["cabin"]
                job = task.get("job_name")
                if job:
                    same_cabin = jobs[job].get(cabin, 0)
                    other_cabin = sum(jobs[job].values()) - same_cabin
                    communication = same_cabin * model.intra_pair_time + other_cabin * model.inter_pair_time
                    jobs[job][cabin] += 1
                else:
                    communication = 0.0

                finish_time += communication

                row_idx = len(rows)
                row = {
                    **task,
                    "status": "scheduled",
                    "assigned_machine": best_machine,
                    "assigned_cabin": cabin,
                    "trusted": machine_index[best_machine]["trusted"],
                    "start_time": current_time,
                    "finish_time": finish_time,
                    "communication_time": communication,
                    "effective_cpu": task["cpu"],
                    "effective_gpu": task["gpu"],
                    "effective_memory": effective_memory,
                }
                if plan is not None:
                    sequence = plan.next_sequence()
                    row["placement_seq"] = sequence
                else:
                    sequence = None
                rows.append(row)
                active[row_idx] = dict(task=task, machine_id=best_machine, start=current_time,
                                       sequence=sequence, row_index=row_idx,
                                       cpu=task["cpu"], gpu=task["gpu"], memory=effective_memory)
                heapq.heappush(running, (finish_time, row_idx))

                pending.pop(i)
                scheduled = True
                break

        if not scheduled:
            next_arrival = sorted_tasks[task_idx]["release"] if task_idx < len(sorted_tasks) else float('inf')
            next_completion = running[0][0] if running else float('inf')
            next_time = failure_bound(min(next_arrival, next_completion))
            if next_time == float('inf'):
                for task in pending:
                    rows.append({
                        **task,
                        "status": "rejected",
                        "reason": "wait_limit",
                        "decision_time": current_time,
                        "assigned_machine": None,
                        "assigned_cabin": None,
                        "trusted": None,
                    })
                break

            current_time = next_time

    if plan is not None:
        rows = [row for row in rows if row is not None]
    return rows


def espresso_schedule(tasks: List[dict], machines: List[dict], model,
                      failures=None, plan=None) -> List[dict]:
    """Espresso-style GPU heterogeneity-exploiting scheduling (INFOCOM 2025).

    Core idea: Exploit GPU heterogeneity by matching task requirements to the
    most cost-efficient GPU type. Uses a cost-tree search to find optimal
    GPU allocation, then applies a resource-aware stage layout to balance
    computation and communication.

    Adapted for CCF: We compute a "compute-memory ratio" for each task and
    match it to machines with similar ratios. High-security tasks get priority.
    The goal is to minimize resource fragmentation while maximizing utilization.

    With `failures` the same pre-registered outage schedule that `FusedReplay`
    uses is applied, with the same crash-and-requeue semantics as
    `rubick_schedule`.

    Returns list of assignment rows compatible with the audit framework.
    """
    rows = []

    machine_index = []
    for m in machines:
        compute_power = m["cpu"] + m["gpu"] * 8
        mem_ratio = m["memory"] / max(compute_power, 1)
        machine_index.append({
            "machine_id": m["machine_id"],
            "cpu": m["cpu"],
            "gpu": m["gpu"],
            "memory": m["memory"],
            "cabin": m["cabin"],
            "trusted": m["trusted"],
            "gpu_type": m.get("gpu_type", ""),
            "compute_power": compute_power,
            "mem_ratio": mem_ratio,
            "available_cpu": m["cpu"],
            "available_gpu": m["gpu"],
            "available_memory": m["memory"],
        })

    machine_lookup = {m["machine_id"]: m for m in machine_index}
    jobs = defaultdict(lambda: defaultdict(int))  # job_name -> cabin -> count

    sorted_tasks = sorted(tasks, key=lambda t: (t["release"], -int(t["high_security"])))
    plan = _failure_plan(tasks, machines, model, failures, plan)

    pending = []
    running = []  # Min-heap: (finish_time, slot)
    active = {}   # slot -> record of the placement currently in flight
    # The slot is the placement's row index, never the task id: a task whose
    # placement was aborted comes back with a new row index, so the stale
    # completion event of the aborted placement can never release the
    # resources of the placement that replaced it.
    task_idx = 0
    current_time = sorted_tasks[0]["release"] if sorted_tasks else 0

    def task_ratio(task):
        compute = task["cpu"] + task["gpu"] * 8
        return task["memory"] / max(compute, 1)

    def failure_bound(moment):
        """Never step over an outage transition that is due earlier."""
        if plan is None or plan.next_time() is None:
            return moment
        return min(moment, plan.next_time())

    while task_idx < len(sorted_tasks) or pending or running:
        while running and running[0][0] <= current_time:
            finish_time, slot = heapq.heappop(running)
            record = active.pop(slot, None)
            if record is None:
                continue  # placement was aborted by a machine crash
            m = machine_lookup[record["machine_id"]]
            m["available_cpu"] += record["cpu"]
            m["available_gpu"] += record["gpu"]
            m["available_memory"] += record["memory"]

        if plan is not None:
            for mid in plan.crash_due(current_time):
                for slot in [s for s, r in active.items() if r["machine_id"] == mid]:
                    record = active.pop(slot)
                    m = machine_lookup[mid]
                    m["available_cpu"] += record["cpu"]
                    m["available_gpu"] += record["gpu"]
                    m["available_memory"] += record["memory"]
                    plan.record_abort(record["task"]["worker_name"], mid, record["start"],
                                      current_time, [record[k] for k in RESOURCES],
                                      record["sequence"])
                    rows[record["row_index"]] = None
                    pending.append(record["task"])

        while task_idx < len(sorted_tasks) and sorted_tasks[task_idx]["release"] <= current_time:
            pending.append(sorted_tasks[task_idx])
            task_idx += 1

        if not pending:
            if running:
                current_time = running[0][0]
            elif task_idx < len(sorted_tasks):
                current_time = sorted_tasks[task_idx]["release"]
            else:
                break
            current_time = failure_bound(current_time)
            continue

        pending.sort(key=lambda t: (-int(t["high_security"]), -task_ratio(t)))

        scheduled_indices = []
        rejected_indices = []
        for i, task in enumerate(pending):
            if current_time > task["release"] + model.max_wait + 1e-7:
                rejected_indices.append(i)
                rows.append({
                    **task,
                    "status": "rejected",
                    "reason": "wait_limit",
                    "decision_time": task["release"] + model.max_wait,
                    "assigned_machine": None,
                    "assigned_cabin": None,
                    "trusted": None,
                })
                continue

            task_mem_ratio = task_ratio(task)
            effective_memory = task["memory"] + (model.tee_memory_extra if task["high_security"] else 0)

            best_machine = None
            best_mismatch = float('inf')

            for m in machine_index:
                if plan is not None and m["machine_id"] in plan.down:
                    continue
                if (m["available_cpu"] >= task["cpu"] and
                    m["available_gpu"] >= task["gpu"] and
                    m["available_memory"] >= effective_memory):

                    if task["high_security"] and not m["trusted"]:
                        continue

                    if not gpu_compatible(task, m):
                        continue

                    ratio_mismatch = abs(m["mem_ratio"] - task_mem_ratio)
                    utilization = (m["compute_power"] - m["available_cpu"] - m["available_gpu"] * 8) / m["compute_power"]
                    utilization_bonus = -utilization * 0.1

                    score = ratio_mismatch + utilization_bonus

                    if score < best_mismatch:
                        best_mismatch = score
                        best_machine = m

            if best_machine is not None:
                duration = task["duration"] * (model.tee_time_factor if task["high_security"] else 1.0)
                finish_time = current_time + duration
                effective_memory = task["memory"] + (model.tee_memory_extra if task["high_security"] else 0)

                best_machine["available_cpu"] -= task["cpu"]
                best_machine["available_gpu"] -= task["gpu"]
                best_machine["available_memory"] -= effective_memory

                cabin = best_machine["cabin"]
                job = task.get("job_name")
                if job:
                    same_cabin = jobs[job].get(cabin, 0)
                    other_cabin = sum(jobs[job].values()) - same_cabin
                    communication = same_cabin * model.intra_pair_time + other_cabin * model.inter_pair_time
                    jobs[job][cabin] += 1
                else:
                    communication = 0.0

                finish_time += communication

                row_idx = len(rows)
                row = {
                    **task,
                    "status": "scheduled",
                    "assigned_machine": best_machine["machine_id"],
                    "assigned_cabin": cabin,
                    "trusted": best_machine["trusted"],
                    "start_time": current_time,
                    "finish_time": finish_time,
                    "communication_time": communication,
                    "effective_cpu": task["cpu"],
                    "effective_gpu": task["gpu"],
                    "effective_memory": effective_memory,
                }
                if plan is not None:
                    sequence = plan.next_sequence()
                    row["placement_seq"] = sequence
                else:
                    sequence = None
                rows.append(row)
                active[row_idx] = dict(task=task, machine_id=best_machine["machine_id"],
                                       start=current_time, sequence=sequence, row_index=row_idx,
                                       cpu=task["cpu"], gpu=task["gpu"], memory=effective_memory)
                heapq.heappush(running, (finish_time, row_idx))

                scheduled_indices.append(i)

        for i in sorted(scheduled_indices + rejected_indices, reverse=True):
            pending.pop(i)

        if not pending:
            if task_idx < len(sorted_tasks):
                current_time = failure_bound(sorted_tasks[task_idx]["release"])
            elif running:
                current_time = failure_bound(running[0][0])
            else:
                break
        else:
            next_arrival = sorted_tasks[task_idx]["release"] if task_idx < len(sorted_tasks) else float('inf')
            next_completion = running[0][0] if running else float('inf')

            next_time = failure_bound(min(next_arrival, next_completion))
            if next_time == float('inf'):
                for task in pending:
                    rows.append({
                        **task,
                        "status": "rejected",
                        "reason": "wait_limit",
                        "decision_time": current_time,
                        "assigned_machine": None,
                        "assigned_cabin": None,
                        "trusted": None,
                    })
                break

            current_time = next_time

    if plan is not None:
        rows = [row for row in rows if row is not None]
    return rows
