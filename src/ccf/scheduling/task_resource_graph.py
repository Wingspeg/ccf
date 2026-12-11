"""Causal task/resource relations for the proposed scheduler prototype.

The caller supplies current state and past placements. Same-job placement is
an association, not evidence of a dependency or measured communication.
"""

from collections import Counter, defaultdict
from math import isfinite

import numpy as np


RESOURCES = ("cpu", "memory", "gpu")


def gpu_compatible(task, machine):
    """Match an explicit request only; observed host type is not a request."""
    requested = (task.get("requested_gpu_type") or "").strip()
    actual = (machine.get("gpu_type") or "").strip()
    return not requested or requested == actual


def _amount(value):
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError("resource amounts must be finite and nonnegative")
    return value


class TaskResourceGraph:
    """Causal task/job/machine/cabin relations, with no inferred dependencies."""

    def __init__(self, machines):
        self.machines = {}
        for machine in machines:
            mid = machine["machine_id"]
            if mid in self.machines:
                raise ValueError("duplicate machine ID")
            if not isinstance(machine["trusted"], bool):
                raise ValueError("trusted must be an explicit boolean")
            self.machines[mid] = {
                "machine_id": mid,
                "cabin": machine["cabin"],
                "trusted": machine["trusted"],
                "gpu_type": machine.get("gpu_type", ""),
                **{key: _amount(machine[key]) for key in RESOURCES},
            }
        self.job_cabins = defaultdict(Counter)
        self.active_job_cabins = defaultdict(Counter)
        self.tasks = {}
        self.seen_placements = set()
        self._ordered_ids = sorted(self.machines)
        self._index = {mid: index for index, mid in enumerate(self._ordered_ids)}
        self._capacities = np.asarray([[self.machines[mid][key] for key in RESOURCES]
                                       for mid in self._ordered_ids], dtype=float).reshape(-1, 3)
        self._trusted = np.asarray([self.machines[mid]["trusted"] for mid in self._ordered_ids], dtype=bool)
        self._gpu_types = np.asarray([(self.machines[mid]["gpu_type"] or "").strip()
                                      for mid in self._ordered_ids])

    def _unavailable_mask(self, unavailable):
        """Boolean mask over `_ordered_ids` for machines withdrawn from service."""
        mask = np.zeros(len(self._ordered_ids), dtype=bool)
        for mid in unavailable:
            index = self._index.get(mid)
            if index is None:
                raise ValueError("unavailable references unknown machines")
            mask[index] = True
        return mask

    def feasible_edges(self, task, used, unavailable=()):
        """Minimal feasible edges for competition; caller supplies valid state."""
        demand = np.asarray([_amount(task[key]) for key in RESOURCES])
        occupied = np.asarray([used.get(mid, (0.0, 0.0, 0.0))
                               for mid in self._ordered_ids], dtype=float).reshape(-1, 3)
        feasible = np.all(occupied + demand <= self._capacities + 1e-9, axis=1)
        if task["high_security"]:
            feasible &= self._trusted
        requested = (task.get("requested_gpu_type") or "").strip()
        if requested:
            feasible &= self._gpu_types == requested
        if unavailable:
            feasible &= ~self._unavailable_mask(unavailable)
        return [{"machine_id": self._ordered_ids[i]} for i in np.flatnonzero(feasible)]

    def observe_arrival(self, task):
        """Add only submit-time attributes; never store the observed duration."""
        task_id = task["worker_name"]
        if not task_id or task_id in self.tasks:
            raise ValueError("duplicate or empty task ID")
        if not isinstance(task["high_security"], bool):
            raise ValueError("high_security must be an explicit boolean")
        release = _amount(task["release"])
        self.tasks[task_id] = {
            "worker_name": task_id,
            "job_name": task.get("job_name") or None,
            "high_security": task["high_security"],
            "release": release,
            "demand": {key: _amount(task[key]) for key in RESOURCES},
            "status": "waiting",
            "machine_id": None,
            "cabin": None,
        }

    def observe_placement(self, task_id, job_id, machine_id):
        """Record one placement that has already occurred, exactly once."""
        if task_id in self.seen_placements:
            raise ValueError("duplicate task placement")
        task = self.tasks.get(task_id)
        if task is None or task["status"] != "waiting":
            raise ValueError("task must have arrived and be waiting")
        if (job_id or None) != task["job_name"]:
            raise ValueError("job identity changed after arrival")
        machine = self.machines[machine_id]
        if task["high_security"] and not machine["trusted"]:
            raise ValueError("sensitive task requires trusted machine")
        self.seen_placements.add(task_id)
        task.update(status="running", machine_id=machine_id, cabin=machine["cabin"])
        if job_id:
            self.job_cabins[job_id][machine["cabin"]] += 1
            self.active_job_cabins[job_id][machine["cabin"]] += 1

    def observe_interruption(self, task_id):
        """Return a running task to the waiting state after its machine failed.

        The active same-job cabin count is decremented because the co-located
        run is over. The prior same-job cabin count is deliberately kept: the
        placement physically happened, so a later task of the same job still
        sees it as evidence of where the job has run. Keeping the prior makes
        the scheduler's cabin history a monotone function of placement order,
        which is what lets the audit rebuild it from the placement sequence.
        The task keeps its original arrival and is therefore still bound by its
        original waiting deadline.
        """
        task = self.tasks.get(task_id)
        if task is None or task["status"] != "running":
            raise ValueError("only a running task can be interrupted")
        cabin = task["cabin"]
        self.seen_placements.discard(task_id)
        task.update(status="waiting", machine_id=None, cabin=None)
        job = task["job_name"]
        if job:
            active = self.active_job_cabins[job]
            active[cabin] -= 1
            if not active[cabin]:
                del active[cabin]
            if not active:
                del self.active_job_cabins[job]

    def observe_completion(self, task_id):
        task = self.tasks.get(task_id)
        if task is None or task["status"] != "running":
            raise ValueError("only a running task can complete")
        task["status"] = "completed"
        if task["job_name"]:
            counts = self.active_job_cabins[task["job_name"]]
            counts[task["cabin"]] -= 1
            if not counts[task["cabin"]]:
                del counts[task["cabin"]]
            if not counts:
                del self.active_job_cabins[task["job_name"]]

    def observe_rejection(self, task_id):
        task = self.tasks.get(task_id)
        if task is None or task["status"] != "waiting":
            raise ValueError("only a waiting task can be rejected")
        task["status"] = "rejected"

    def snapshot(self):
        """Return detached typed nodes and observed edges, with no future data."""
        cabins = sorted({m["cabin"] for m in self.machines.values()})
        jobs = sorted({t["job_name"] for t in self.tasks.values() if t["job_name"]})
        return {
            "tasks": [dict(t, demand=dict(t["demand"])) for _, t in sorted(self.tasks.items())],
            "jobs": jobs,
            "machines": [dict(m) for _, m in sorted(self.machines.items())],
            "cabins": cabins,
            "task_job": [(tid, t["job_name"]) for tid, t in sorted(self.tasks.items()) if t["job_name"]],
            "machine_cabin": [(mid, m["cabin"]) for mid, m in sorted(self.machines.items())],
            "task_machine": [(tid, t["machine_id"], t["status"]) for tid, t in sorted(self.tasks.items())
                             if t["machine_id"] is not None],
        }

    def candidate_edges(self, task, used, unavailable=()):
        """Return feasible edges using only caller-supplied current state.

        `used` maps machine IDs to CPU/memory/GPU amounts. Unlisted machines
        have zero use. Trusted access is a hard constraint for sensitive tasks.
        `unavailable` lists machines withdrawn from service; they are excluded
        before any cabin aggregation, so a withdrawn machine is invisible to
        the caller rather than merely ranked last.
        """
        if not isinstance(task["high_security"], bool):
            raise ValueError("high_security must be an explicit boolean")
        demand = {key: _amount(task[key]) for key in RESOURCES}
        unknown = set(used) - self.machines.keys()
        if unknown:
            raise ValueError("usage references unknown machines")
        if unavailable:
            if set(unavailable) - self.machines.keys():
                raise ValueError("unavailable references unknown machines")
            unavailable = frozenset(unavailable)
        result = []
        prior = self.job_cabins.get(task.get("job_name"), {})
        prior_total = sum(prior.values())
        active = self.active_job_cabins.get(task.get("job_name"), {})
        active_total = sum(active.values())
        for mid, machine in sorted(self.machines.items()):
            if unavailable and mid in unavailable:
                continue
            occupied = used.get(mid, (0.0, 0.0, 0.0))
            if len(occupied) != len(RESOURCES):
                raise ValueError("usage must contain CPU, memory and GPU")
            occupied = [_amount(value) for value in occupied]
            if any(occupied[i] > machine[key] + 1e-9
                   for i, key in enumerate(RESOURCES)):
                raise ValueError("usage exceeds machine capacity")
            if task["high_security"] and not machine["trusted"]:
                continue
            if not gpu_compatible(task, machine):
                continue
            if any(occupied[i] + demand[key] > machine[key] + 1e-9
                   for i, key in enumerate(RESOURCES)):
                continue
            same = prior.get(machine["cabin"], 0)
            projected = max(((occupied[i] + demand[key]) / machine[key]
                             for i, key in enumerate(RESOURCES) if machine[key] > 0), default=0.0)
            result.append({"machine_id": mid, "cabin": machine["cabin"],
                           "trusted": machine["trusted"],
                           "projected_bottleneck_load": projected,
                           "prior_same_job_in_cabin": same,
                           "prior_same_job_other_cabins": prior_total - same,
                           "active_same_job_in_cabin": active.get(machine["cabin"], 0),
                           "active_same_job_other_cabins": active_total - active.get(machine["cabin"], 0)})
        cabin_state = self.cabin_state(used)
        feasible_by_cabin = Counter(edge["cabin"] for edge in result)
        for edge in result:
            edge["cabin_feasible_machine_count"] = feasible_by_cabin[edge["cabin"]]
            edge.update(cabin_state[edge["cabin"]])
            state = cabin_state[edge["cabin"]]
            edge["cabin_projected_load"] = max(
                (state["_used"][key] + demand[key]) / state["_total"][key]
                if state["_total"][key] else 0.0 for key in RESOURCES)
            if edge["trusted"]:
                edge["cabin_trusted_projected_load"] = max(
                    (state["_trusted_used"][key] + demand[key]) / state["_trusted_total"][key]
                    if state["_trusted_total"][key] else 0.0 for key in RESOURCES)
        return result

    def cabin_state(self, used):
        """Aggregate current multi-resource and trusted capacity by cabin."""
        unknown = set(used) - self.machines.keys()
        if unknown:
            raise ValueError("usage references unknown machines")
        state = {}
        for cabin in sorted({m["cabin"] for m in self.machines.values()}):
            members = [m for m in self.machines.values() if m["cabin"] == cabin]
            total = {key: sum(m[key] for m in members) for key in RESOURCES}
            occupied = {key: 0.0 for key in RESOURCES}
            for member in members:
                values = used.get(member["machine_id"], (0.0, 0.0, 0.0))
                for i, key in enumerate(RESOURCES):
                    occupied[key] += float(values[i])
            trusted = [m for m in members if m["trusted"]]
            trusted_total = {key: sum(m[key] for m in trusted) for key in RESOURCES}
            trusted_used = {key: 0.0 for key in RESOURCES}
            for member in trusted:
                values = used.get(member["machine_id"], (0.0, 0.0, 0.0))
                for i, key in enumerate(RESOURCES):
                    trusted_used[key] += float(values[i])
            state[cabin] = {
                "_used": occupied, "_total": total,
                "_trusted_used": trusted_used, "_trusted_total": trusted_total,
                "cabin_projected_load": max(((occupied[key] / total[key]) if total[key] else 0.0)
                                             for key in RESOURCES),
                "cabin_trusted_projected_load": max(((trusted_used[key] / trusted_total[key])
                                                      if trusted_total[key] else 0.0)
                                                     for key in RESOURCES),
                "cabin_trusted_free_fraction": min(((trusted_total[key] - trusted_used[key]) /
                                                     trusted_total[key]) if trusted_total[key] else 0.0
                                                    for key in RESOURCES),
                "cabin_machine_count": len(members),
                "cabin_trusted_machine_count": len(trusted),
            }
        return state

    def opportunity_loss(self, task, waiting_tasks, used, predicted_durations=None,
                         candidate_edges=None, waiting_candidate_edges=None):
        """Two-hop task-machine-task loss for one hypothetical placement.

        Only currently feasible capacity/security edges are considered. For
        each other waiting task with degree d, destroying its edge to a
        candidate machine costs 1/d. The mean is over waiting tasks with at
        least one feasible edge; it is zero when there are none. This is a
        heuristic, not a prediction of future arrivals or a matching optimum.
        """
        # The scheduler already computes these edges before asking for the
        # graph cost. Reusing them avoids a full machine scan on every choice.
        current_edges = (self.candidate_edges(task, used)
                         if candidate_edges is None else candidate_edges)
        candidate_mids = {edge["machine_id"] for edge in current_edges}
        totals = dict.fromkeys(candidate_mids, 0.0)
        demand = {key: _amount(task[key]) for key in RESOURCES}
        if not candidate_mids:
            return {"loss": totals, "waiting_with_edges": 0,
                    "competing_edges": 0, "affected_tasks": dict(totals)}
        active_count = 0
        predicted_durations = predicted_durations or {}
        weights = [max(0.0, float(predicted_durations.get(t.get("worker_name"), 1.0)))
                   for t in waiting_tasks]
        weight_scale = sum(weights) / len(weights) if weights else 1.0

        if waiting_candidate_edges is not None:
            # The scheduler supplies the already validated edge sets. Batch
            # the exact two-hop predicate to avoid a Python task/edge loop.
            machine_ids = sorted(self.machines)
            machine_index = {mid: index for index, mid in enumerate(machine_ids)}
            waiting_demands = np.asarray(
                [[float(other[key]) for key in RESOURCES] for other in waiting_tasks],
                dtype=float,
            )
            feasible = np.zeros((len(waiting_tasks), len(machine_ids)), dtype=bool)
            for row, other in enumerate(waiting_tasks):
                for edge in waiting_candidate_edges.get(other.get("worker_name"), ()):
                    feasible[row, machine_index[edge["machine_id"]]] = True
            degrees = feasible.sum(axis=1)
            active_mask = degrees > 0
            active_count = int(active_mask.sum())
            if active_count:
                normalized_weights = np.asarray(weights, dtype=float) / max(weight_scale, 1e-9)
                normalized_weights[~active_mask] = 0.0
                task_weight = normalized_weights / np.maximum(degrees, 1)
                occupied = np.asarray(
                    [used.get(mid, (0.0, 0.0, 0.0)) for mid in machine_ids],
                    dtype=float,
                )
                capacities = np.asarray(
                    [[self.machines[mid][key] for key in RESOURCES] for mid in machine_ids],
                    dtype=float,
                )
                current = np.asarray([float(demand[key]) for key in RESOURCES], dtype=float)
                residual = capacities - occupied - current
                affected = np.any(waiting_demands[:, None, :] > residual[None, :, :] + 1e-9, axis=2)
                candidate_order = sorted(candidate_mids)
                candidate_columns = [machine_index[mid] for mid in candidate_order]
                competing = feasible[:, candidate_columns]
                affected_candidates = affected[:, candidate_columns]
                weighted = competing & affected_candidates
                candidate_loss = (task_weight[:, None] * weighted).sum(axis=0) / active_count
                candidate_affected = (competing & affected_candidates).sum(axis=0).astype(int)
                candidate_edges_count = int(competing.sum())
                totals = dict(zip(candidate_order, candidate_loss.tolist()))
                affected_count = dict(zip(candidate_order, candidate_affected.tolist()))
                return {"loss": totals, "waiting_with_edges": active_count,
                        "competing_edges": candidate_edges_count,
                        "affected_tasks": affected_count}

            return {"loss": totals, "waiting_with_edges": 0,
                    "competing_edges": 0, "affected_tasks": dict(totals)}

        edge_count = 0
        affected_count = dict.fromkeys(candidate_mids, 0)
        for other in waiting_tasks:
            edges = (waiting_candidate_edges.get(other.get("worker_name"), [])
                     if waiting_candidate_edges is not None
                     else self.candidate_edges(other, used))
            degree = len(edges)
            if not degree:
                continue
            active_count += 1
            task_weight = max(0.0, float(predicted_durations.get(other.get("worker_name"), 1.0))) / max(weight_scale, 1e-9)
            for edge in edges:
                mid = edge["machine_id"]
                if mid not in candidate_mids:
                    continue
                edge_count += 1
                machine = self.machines[mid]
                occupied = used.get(mid, (0.0, 0.0, 0.0))
                if any(float(occupied[i]) + demand[key] + float(other[key]) > machine[key] + 1e-9
                       for i, key in enumerate(RESOURCES)):
                    totals[mid] += task_weight / degree
                    affected_count[mid] += 1
        if active_count:
            totals = {mid: value / active_count for mid, value in totals.items()}
        return {"loss": totals, "waiting_with_edges": active_count,
                "competing_edges": edge_count, "affected_tasks": affected_count}
