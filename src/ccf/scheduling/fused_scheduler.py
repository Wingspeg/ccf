"""Small causal scheduling prototype, not an implementation of a real TEE.

The caller supplies synthetic trust labels, overheads and communication costs.
All times and resource quantities use the same units as the input trace.
"""
from collections import defaultdict
from dataclasses import dataclass
import heapq
import math
import random
import statistics

from ccf.scheduling.task_resource_graph import RESOURCES, TaskResourceGraph


@dataclass(frozen=True)
class Model:
    max_wait: float
    tee_time_factor: float
    tee_memory_extra: float
    intra_pair_time: float
    inter_pair_time: float
    shared_time_scale: float
    static_reserve: float = 0.5
    graph_weight: float = 0.0
    behavior_weight: float = 1.0
    cabin_weight: float = 1.0
    disable_reservation: bool = False
    disable_share_risk: bool = False
    disable_communication_score: bool = False
    disable_graph_behavior: bool = False

    def __post_init__(self):
        vals = (self.max_wait, self.tee_memory_extra, self.intra_pair_time,
                self.inter_pair_time, self.shared_time_scale, self.static_reserve, self.graph_weight,
                self.behavior_weight, self.cabin_weight)
        if any(not math.isfinite(x) or x < 0 for x in vals):
            raise ValueError("model parameters must be finite and nonnegative")
        if not math.isfinite(self.tee_time_factor) or self.tee_time_factor < 1:
            raise ValueError("tee_time_factor must be at least one")
        if self.shared_time_scale <= 0 or self.static_reserve > 1:
            raise ValueError("invalid sharing parameters")


class FusedReplay:
    """FIFO/backfill replay with dynamic, static, isolated or direct sharing.

    `background` is known initial occupancy, released at `finish`; it is not
    inferred from a trace. Training must be completed before the evaluation
    window; this contract must be checked by the data preparation caller.
    """

    POLICIES = ("dynamic", "static", "isolated", "direct",
                "secure_load", "secure_locality", "secure_static_reserve",
                "secure_isolated", "secure_first_fit", "secure_random_fit", "ours")
    STREAMING_BASELINES = ("secure_load", "secure_first_fit", "secure_random_fit", "secure_locality")

    def __init__(self, tasks, machines, training, model, policy="dynamic", background=(), policy_seed=0):
        if policy not in self.POLICIES:
            raise ValueError("unknown sharing policy")
        self.model, self.policy = model, policy
        self._progress = None
        if not isinstance(policy_seed, int) or isinstance(policy_seed, bool):
            raise ValueError("policy_seed must be an integer")
        self.policy_seed = policy_seed
        self.random = random.Random(policy_seed)
        self.graph = TaskResourceGraph(machines)
        if not self.graph.machines:
            raise ValueError("machines must be nonempty")
        self.used = {mid: [0.0, 0.0, 0.0] for mid in self.graph.machines}
        self.tasks = [dict(t) for t in tasks]
        seen = set()
        for t in self.tasks:
            if t["worker_name"] in seen or not isinstance(t["high_security"], bool):
                raise ValueError("task IDs must be unique and security explicit")
            seen.add(t["worker_name"])
            for key in (*RESOURCES, "release", "duration"):
                t[key] = float(t[key])
                if not math.isfinite(t[key]) or t[key] < 0:
                    raise ValueError("invalid task value")
            if t["duration"] <= 0:
                raise ValueError("duration must be positive")
        self.tasks.sort(key=lambda t: (t["release"], t["worker_name"]))
        if not self.tasks:
            raise ValueError("tasks must be nonempty")
        groups = defaultdict(list)
        for t in training:
            value = float(t["duration"])
            if not math.isfinite(value) or value <= 0:
                raise ValueError("invalid historical duration")
            groups[t.get("workload") or "unknown"].append(value)
        values = [x for group in groups.values() for x in group]
        if not values:
            raise ValueError("historical training is required")
        self.fallback = statistics.median(values)
        self.estimates = {k: statistics.median(v) for k, v in groups.items()}
        def upper(values):
            ordered = sorted(values)
            return ordered[math.ceil(0.9 * len(ordered)) - 1]
        self.upper_fallback = upper(values)
        self.upper_estimates = {k: upper(v) for k, v in groups.items()}
        self.running, self.serial, self.rows = [], 0, []
        self._edge_cache = {}
        self._demand_cache = {}
        self._estimate_cache = {}
        self._trusted_totals = [sum(m[k] for m in self.graph.machines.values() if m["trusted"])
                                for k in RESOURCES]
        self.start_time = self.tasks[0]["release"]
        for item in background:
            mid = item["machine_id"]
            demand = [float(item[k]) for k in RESOURCES]
            finish = float(item["finish"])
            if mid not in self.used or not math.isfinite(finish) or finish <= self.start_time:
                raise ValueError("invalid initial occupation")
            if any(not math.isfinite(x) or x < 0 for x in demand):
                raise ValueError("invalid background demand")
            for i, value in enumerate(demand):
                self.used[mid][i] += value
            self._push(finish, mid, demand, None)
        for mid, m in self.graph.machines.items():
            if any(self.used[mid][i] > m[k] + 1e-9 for i, k in enumerate(RESOURCES)):
                raise ValueError("background exceeds machine capacity")

    def _push(self, finish, mid, demand, task_id):
        self.serial += 1
        heapq.heappush(self.running, (finish, self.serial, mid, demand, task_id))

    def _demand(self, task):
        task_id = task.get("worker_name")
        if task_id is not None:
            cached = self._demand_cache.get(task_id)
            if cached is not None:
                return cached
        result = dict(task)
        if task["high_security"]:
            result["memory"] += self.model.tee_memory_extra
        if task_id is not None:
            self._demand_cache[task_id] = result
        return result

    def _estimate(self, task):
        task_id = task.get("worker_name")
        if task_id is not None:
            cached = self._estimate_cache.get(task_id)
            if cached is not None:
                return cached
        estimate = self.estimates.get(task.get("workload") or "unknown", self.fallback)
        if task_id is not None:
            self._estimate_cache[task_id] = estimate
        return estimate

    def _upper_estimate(self, task):
        """Historical empirical P90, not a calibrated prediction interval."""
        return self.upper_estimates.get(task.get("workload") or "unknown", self.upper_fallback)

    def _candidate_edges(self, task):
        """Cache graph edges while the resource/observation state is stable."""
        task_id = task["worker_name"]
        edges = self._edge_cache.get(task_id)
        if edges is None:
            edges = self.graph.candidate_edges(self._demand(task), self.used)
            self._edge_cache[task_id] = edges
        return edges

    def _invalidate_edge_cache(self):
        self._edge_cache.clear()

    def _trusted_free(self):
        return [sum(max(0.0, m[k] - self.used[mid][i])
                    for mid, m in self.graph.machines.items() if m["trusted"])
                for i, k in enumerate(RESOURCES)]

    def _choose(self, task, pending, now, reserve=None, has_secure_waiting=None):
        demand = self._demand(task)
        edges = self._candidate_edges(task)
        graph_enabled = (edges and self.model.graph_weight
                         and self.policy in ("dynamic", "direct", "static", "isolated", "ours"))
        if graph_enabled:
            predicted = {t["worker_name"]: (1.0 if self.model.disable_graph_behavior
                         else self._estimate(t)) for t in pending}
            edge_groups = {}
            waiting_edges = {}
            for waiting in pending:
                waiting_demand = self._demand(waiting)
                signature = (waiting_demand["high_security"], waiting_demand.get("requested_gpu_type") or "",
                             *(waiting_demand[key] for key in RESOURCES))
                if signature not in edge_groups:
                    edge_groups[signature] = self.graph.feasible_edges(waiting_demand, self.used)
                waiting_edges[waiting["worker_name"]] = edge_groups[signature]
            graph_info = self.graph.opportunity_loss(
                demand, [self._demand(t) for t in pending], self.used,
                predicted_durations=predicted, candidate_edges=edges,
                waiting_candidate_edges=waiting_edges)
        else:
            graph_info = {"loss": {}, "waiting_with_edges": 0,
                          "competing_edges": 0, "affected_tasks": {}}
        graph_costs = graph_info["loss"]
        kind = self.policy
        if reserve is None:
            secure_waiting = [t for t in pending if t["high_security"]]
            reserve = [sum(self._demand(t)[k] for t in secure_waiting)
                       for k in RESOURCES]
            has_secure_waiting = bool(secure_waiting)
        elif has_secure_waiting is None:
            has_secure_waiting = any(t["high_security"] for t in pending)
        free = self._trusted_free()
        totals = self._trusted_totals
        urgency = max((min(1.0, max(0.0, now - t["release"]) /
                           max(self.model.max_wait, 1.0))
                       for t in pending if t["high_security"]), default=0.0)
        candidates = []
        for edge in edges:
            mid = edge["machine_id"]
            if not task["high_security"] and edge["trusted"]:
                if kind in ("secure_isolated", "isolated"):
                    continue
                after = [free[i] - demand[k] for i, k in enumerate(RESOURCES)]
                if not self.model.disable_reservation:
                    if kind in ("secure_static_reserve", "static") and any(
                            after[i] + 1e-9 < totals[i] * self.model.static_reserve
                            for i in range(len(RESOURCES))):
                        continue
                    if kind in ("ours", "dynamic") and has_secure_waiting and any(
                            after[i] + 1e-9 < min(reserve[i], free[i]) for i in range(len(RESOURCES))):
                        continue
            projected = edge["projected_bottleneck_load"]
            communication = (edge["prior_same_job_in_cabin"] * self.model.intra_pair_time +
                             edge["prior_same_job_other_cabins"] * self.model.inter_pair_time)
            predicted_duration = self._estimate(task)
            share_risk = 0.0
            if (kind in ("ours", "dynamic") and edge["trusted"]
                    and not task["high_security"] and not self.model.disable_share_risk):
                conservative = self._upper_estimate(task)
                share_risk = (conservative / (conservative + self.model.shared_time_scale)
                              * (1.0 + urgency))
            graph_loss = graph_costs.get(mid, 0.0)
            cabin_pressure = max(edge["cabin_projected_load"],
                                 edge["cabin_trusted_projected_load"] if edge["trusted"] else 0.0)
            behavior_cost = predicted_duration / (predicted_duration + self.model.shared_time_scale)
            if kind in ("secure_load", "secure_static_reserve", "secure_isolated"):
                score = projected
            elif kind in ("secure_first_fit", "secure_random_fit"):
                score = 0.0
            elif kind == "secure_locality":
                score = (-edge["prior_same_job_in_cabin"], projected)
            else:
                score = (projected + self.model.behavior_weight * (share_risk + behavior_cost) / 2.0
                         + self.model.cabin_weight * cabin_pressure
                         + (0.0 if self.model.disable_communication_score else
                            communication / (communication + self.model.shared_time_scale))
                         + self.model.graph_weight * graph_loss)
            edge["opportunity_loss"] = graph_loss
            edge["behavior_predicted_duration"] = predicted_duration
            edge["behavior_cost"] = behavior_cost
            edge["share_risk"] = share_risk
            edge["cabin_pressure"] = cabin_pressure
            candidates.append((score, mid, edge, communication, graph_info))
        if kind == "secure_random_fit":
            return self.random.choice(candidates) if candidates else None
        return min(candidates, default=None, key=lambda x: (x[0], x[1]))

    def run(self, progress=None):
        if self.rows:
            raise ValueError("replay instances cannot be reused")
        self._progress = progress
        if self.policy in self.STREAMING_BASELINES:
            return self._run_streaming_baseline()
        return self._run_event_replay()

    def _run_streaming_baseline(self):
        """Exact FIFO/backfill replay for baselines with state-independent choices.

        A waiting baseline task that was infeasible remains infeasible while
        resource state is unchanged. Therefore arrivals only need to try the
        newly arrived suffix; a completion rechecks the full waiting queue.
        """
        position, pending, now = 0, [], self.start_time
        while position < len(self.tasks) or pending or self.running:
            resource_changed = False
            while self.running and self.running[0][0] <= now:
                _, _, mid, demand, task_id = heapq.heappop(self.running)
                for i, amount in enumerate(demand):
                    self.used[mid][i] -= amount
                    if abs(self.used[mid][i]) < 1e-9:
                        self.used[mid][i] = 0.0
                if task_id is not None:
                    self.graph.observe_completion(task_id)
                self._invalidate_edge_cache()
                resource_changed = True

            arrivals = []
            while position < len(self.tasks) and self.tasks[position]["release"] <= now:
                task = self.tasks[position]
                self.graph.observe_arrival(task)
                arrivals.append(task)
                position += 1

            if not resource_changed:
                # With unchanged capacity, expired waiting tasks cannot become
                # feasible. Pending order is release order, so expiry is a
                # prefix operation rather than a full queue scan.
                while pending and now >= pending[0]["release"] + self.model.max_wait:
                    task = pending.pop(0)
                    self.graph.observe_rejection(task["worker_name"])
                    self.rows.append(dict(task, status="rejected", decision_time=now,
                                          reason="wait_limit"))
                candidates = arrivals
                waiting = list(pending)
            else:
                candidates = pending + arrivals
                waiting = []

            for task in candidates:
                choice = self._choose(task, (), now, reserve=(0.0, 0.0, 0.0),
                                      has_secure_waiting=False)
                if choice is not None:
                    _, mid, edge, comm, graph_info = choice
                    demand = self._demand(task)
                    amounts = [demand[k] for k in RESOURCES]
                    for i, amount in enumerate(amounts):
                        self.used[mid][i] += amount
                    duration = task["duration"] * (self.model.tee_time_factor if task["high_security"] else 1.0)
                    finish = now + duration + comm
                    self._push(finish, mid, amounts, task["worker_name"])
                    self.graph.observe_placement(task["worker_name"], task.get("job_name"), mid)
                    self._invalidate_edge_cache()
                    self.rows.append(dict(task, status="scheduled", assigned_machine=mid,
                                          assigned_cabin=edge["cabin"], trusted=edge["trusted"],
                                          start_time=now, finish_time=finish, communication_time=comm,
                                          graph_opportunity_loss=edge["opportunity_loss"],
                                          graph_waiting_with_edges=graph_info["waiting_with_edges"],
                                          graph_competing_edges=graph_info["competing_edges"],
                                          graph_affected_tasks=graph_info["affected_tasks"].get(mid, 0),
                                          behavior_predicted_duration=edge["behavior_predicted_duration"],
                                          behavior_cost=edge["behavior_cost"],
                                          cabin_pressure=edge["cabin_pressure"],
                                          effective_cpu=amounts[0], effective_memory=amounts[1],
                                          effective_gpu=amounts[2], predicted_duration=self._estimate(task)))
                elif now >= task["release"] + self.model.max_wait:
                    self.graph.observe_rejection(task["worker_name"])
                    self.rows.append(dict(task, status="rejected", decision_time=now,
                                          reason="wait_limit"))
                else:
                    waiting.append(task)
            pending = waiting
            if self._progress:
                self._progress(position, len(self.rows), len(pending), len(self.running))
            events = ([self.tasks[position]["release"]] if position < len(self.tasks) else [])
            if self.running:
                events.append(self.running[0][0])
            if pending:
                events.append(pending[0]["release"] + self.model.max_wait)
            if not events:
                break
            if min(events) <= now:
                raise AssertionError("event loop did not advance")
            now = min(events)

        return self.rows

    def _run_event_replay(self):
        position, pending, now = 0, [], self.start_time
        while position < len(self.tasks) or pending or self.running:
            while self.running and self.running[0][0] <= now:
                _, _, mid, demand, task_id = heapq.heappop(self.running)
                for i, amount in enumerate(demand):
                    self.used[mid][i] -= amount
                    if abs(self.used[mid][i]) < 1e-9:
                        self.used[mid][i] = 0.0
                if task_id is not None:
                    self.graph.observe_completion(task_id)
                self._invalidate_edge_cache()
            while position < len(self.tasks) and self.tasks[position]["release"] <= now:
                task = self.tasks[position]
                self.graph.observe_arrival(task)
                pending.append(task)
                position += 1
            waiting = []
            suffix_reserve = [[0.0, 0.0, 0.0] for _ in range(len(pending) + 1)]
            suffix_secure_count = [0 for _ in range(len(pending) + 1)]
            for index in range(len(pending) - 1, -1, -1):
                suffix_reserve[index] = list(suffix_reserve[index + 1])
                suffix_secure_count[index] = suffix_secure_count[index + 1]
                if pending[index]["high_security"]:
                    suffix_secure_count[index] += 1
                    demand = self._demand(pending[index])
                    for resource_index, key in enumerate(RESOURCES):
                        suffix_reserve[index][resource_index] += demand[key]
            waiting_reserve = [0.0, 0.0, 0.0]
            waiting_secure_count = 0
            for index, task in enumerate(pending):
                reserve = [waiting_reserve[i] + suffix_reserve[index + 1][i]
                           for i in range(len(RESOURCES))]
                has_secure_waiting = bool(waiting_secure_count + suffix_secure_count[index + 1])
                choice = self._choose(task, waiting + pending[index + 1:], now,
                                      reserve=reserve, has_secure_waiting=has_secure_waiting)
                if choice is not None:
                    _, mid, edge, comm, graph_info = choice
                    demand = self._demand(task)
                    amounts = [demand[k] for k in RESOURCES]
                    for i, amount in enumerate(amounts):
                        self.used[mid][i] += amount
                    duration = task["duration"] * (self.model.tee_time_factor if task["high_security"] else 1.0)
                    finish = now + duration + comm
                    self._push(finish, mid, amounts, task["worker_name"])
                    self.graph.observe_placement(task["worker_name"], task.get("job_name"), mid)
                    self._invalidate_edge_cache()
                    self.rows.append(dict(task, status="scheduled", assigned_machine=mid,
                                          assigned_cabin=edge["cabin"], trusted=edge["trusted"],
                                          start_time=now, finish_time=finish, communication_time=comm,
                                          graph_opportunity_loss=edge["opportunity_loss"],
                                          graph_waiting_with_edges=graph_info["waiting_with_edges"],
                                          graph_competing_edges=graph_info["competing_edges"],
                                          graph_affected_tasks=graph_info["affected_tasks"].get(mid, 0),
                                          behavior_predicted_duration=edge["behavior_predicted_duration"],
                                          behavior_cost=edge["behavior_cost"],
                                          cabin_pressure=edge["cabin_pressure"],
                                          effective_cpu=amounts[0], effective_memory=amounts[1],
                                          effective_gpu=amounts[2], predicted_duration=self._estimate(task)))
                elif now >= task["release"] + self.model.max_wait:
                    self.graph.observe_rejection(task["worker_name"])
                    self.rows.append(dict(task, status="rejected", decision_time=now, reason="wait_limit"))
                else:
                    waiting.append(task)
                    if task["high_security"]:
                        waiting_secure_count += 1
                        demand = self._demand(task)
                        for resource_index, key in enumerate(RESOURCES):
                            waiting_reserve[resource_index] += demand[key]
            pending = waiting
            if self._progress:
                self._progress(position, len(self.rows), len(pending), len(self.running))
            events = ([self.tasks[position]["release"]] if position < len(self.tasks) else [])
            if self.running:
                events.append(self.running[0][0])
            if pending:
                events.append(min(t["release"] + self.model.max_wait for t in pending))
            if not events:
                break
            if min(events) <= now:
                raise AssertionError("event loop did not advance")
            now = min(events)
        return self.rows
