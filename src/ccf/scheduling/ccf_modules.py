#!/usr/bin/env python3
"""Hierarchical CCF scheduler.

CCF decision path: relation-aware task/machine representations -> cabin
aggregation -> privacy filtering -> node placement -> online state update.
"""

import csv
import hashlib
import heapq
import math
from collections import defaultdict, deque


def f(value, default=0.0):
    try:
        return default if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return default


def unit(value, scale):
    return max(0.0, min(1.0, f(value) / max(scale, 1e-9)))


class GraphRepresentation:
    """Relation-aware resource graph with task/machine compatibility scores."""

    def __init__(self, nodes_csv, tasks_csv=None, cabin_map_csv=None):
        self.machines = {}
        self.cabin_machines = defaultdict(set)
        self.type_machines = defaultdict(set)
        with open(nodes_csv, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["node_type"] != "machine":
                    continue
                machine_id = row["source_id"]
                machine = {
                    "machine_id": machine_id, "gpu_type": row.get("gpu_type") or "",
                    "cpu": f(row.get("cpu_capacity")), "memory": f(row.get("memory_capacity_gb")),
                    "gpu": f(row.get("gpu_capacity")), "cabin": "UNKNOWN",
                }
                self.machines[machine_id] = machine
                self.type_machines[machine["gpu_type"]].add(machine_id)
        if tasks_csv:
            with open(tasks_csv, newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    machine_id = row.get("machine_id")
                    if machine_id in self.machines:
                        cabin = row.get("logical_cabin") or "UNKNOWN"
                        self.machines[machine_id]["cabin"] = cabin
                        self.cabin_machines[cabin].add(machine_id)
        if cabin_map_csv:
            with open(cabin_map_csv, newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    machine_id = row["machine_id"]
                    if machine_id in self.machines:
                        self.machines[machine_id]["cabin"] = row["logical_cabin"]
                        self.cabin_machines[row["logical_cabin"]].add(machine_id)
        for machine in self.machines.values():
            self.cabin_machines[machine["cabin"]].add(machine["machine_id"])

    def task_vector(self, task):
        digest = hashlib.md5((task.get("workload") or "unknown").encode()).digest()
        return [unit(task["cpu"], 96), unit(task["memory"], 512), unit(task["gpu"], 8),
                digest[0] / 255.0, digest[1] / 255.0, digest[2] / 255.0]

    def machine_vector(self, machine):
        digest = hashlib.md5(machine["gpu_type"].encode()).digest()
        return [unit(machine["cpu"], 96), unit(machine["memory"], 512), unit(machine["gpu"], 8),
                digest[0] / 255.0, digest[1] / 255.0, digest[2] / 255.0]

    def graph_affinity(self, task, machine):
        """Relation-aware cosine affinity, the graph route output."""
        a, b = self.task_vector(task), self.machine_vector(machine)
        norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
        affinity = sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0
        type_match = 1.0 if not task.get("gpu_type") or task["gpu_type"] in (machine["gpu_type"], "MISC") else 0.0
        return 0.7 * affinity + 0.3 * type_match

    def feasible(self, task, machine, used):
        return (used[0] + task["cpu"] <= machine["cpu"] and
                used[1] + task["memory"] <= machine["memory"] and
                used[2] + task["gpu"] <= machine["gpu"])


class BehaviorPredictor:
    """Workload-conditioned online behavior model using EWMA state."""

    def __init__(self, alpha=0.2):
        self.alpha = alpha
        self.machine_load = defaultdict(float)
        self.workload_duration = defaultdict(float)
        self.arrivals = deque(maxlen=32)
        self.last_release = None
        self.arrival_pressure = 0.0

    def observe(self, task, machine, elapsed_load):
        key = task.get("workload") or "unknown"
        old = self.workload_duration[key]
        self.workload_duration[key] = task["duration"] if old == 0 else self.alpha * task["duration"] + (1 - self.alpha) * old
        mid = machine["machine_id"]
        self.machine_load[mid] = self.alpha * elapsed_load + (1 - self.alpha) * self.machine_load[mid]
        self.arrivals.append(task["release"])
        if self.last_release is not None:
            gap = max(1.0, task["release"] - self.last_release)
            observed_rate = min(1.0, 10.0 / gap)
            self.arrival_pressure = self.alpha * observed_rate + (1 - self.alpha) * self.arrival_pressure
        self.last_release = task["release"]

    def predict(self, task, machine, used):
        machine_fraction = used[0] / max(machine["cpu"], 1.0)
        duration_mean = self.workload_duration.get(task.get("workload") or "unknown", task["duration"])
        duration_risk = min(1.0, duration_mean / max(task["duration"], 1.0))
        return min(1.0, 0.35 * machine_fraction + 0.30 * self.machine_load[machine["machine_id"]] +
                   0.20 * duration_risk + 0.15 * self.arrival_pressure)


class CCFObjective:
    """Unified CCF objective assembled from the four route outputs."""

    def __init__(self, graph, predictor, privacy, disabled=None):
        self.graph, self.predictor, self.privacy = graph, predictor, privacy
        self.disabled = set(disabled or ())

    def components(self, task, machine, used, cabin_penalty):
        affinity = self.graph.graph_affinity(task, machine)
        graph_cost = 1.0 - affinity
        behavior_cost = self.predictor.predict(task, machine, used)
        fragmentation = sum((machine[k] - used[i] - task[k]) / max(machine[k], 1.0)
                            for i, k in enumerate(("cpu", "memory", "gpu"))) / 3.0
        privacy_cost = 0.0 if self.privacy.allow(task, machine) else 1.0
        return {"graph": graph_cost, "behavior": behavior_cost,
                "cabin": cabin_penalty, "privacy": privacy_cost,
                "fragmentation": fragmentation}

    def total(self, parts):
        active = {key: (0.0 if key in self.disabled else value) for key, value in parts.items()}
        return (0.35 * active["graph"] + 0.25 * active["behavior"] +
                0.20 * active["cabin"] + 0.15 * active["privacy"] +
                0.05 * active["fragmentation"])

    @staticmethod
    def canonical_total(parts):
        """Score every assignment with the same full objective for evaluation."""
        return (0.35 * parts["graph"] + 0.25 * parts["behavior"] +
                0.20 * parts["cabin"] + 0.15 * parts["privacy"] +
                0.05 * parts["fragmentation"])


class PrivacyAwarePolicy:
    """Privacy-aware aggregation policy; labels are experimental scenarios."""

    def __init__(self, scenario="uniform_low"):
        self.scenario = scenario

    def level(self, task):
        if self.scenario == "workload_tiered":
            return 3 if task.get("workload") else 1
        if self.scenario == "mixed_random_seeded":
            return 3 if int(hashlib.md5(task["worker_name"].encode()).hexdigest()[:2], 16) % 3 == 0 else 1
        return 1

    def aggregate_machine(self, machine):
        return {"trusted": machine["gpu_type"] not in ("", "CPU") and machine["gpu"] > 0,
                "cabin": machine["cabin"]}

    def allow(self, task, machine):
        return self.level(task) < 3 or self.aggregate_machine(machine)["trusted"]


class CabinOrchestrator:
    """First allocates a cabin-level reservation, then ranks its machines."""

    def __init__(self, graph, privacy, disabled=None):
        self.graph, self.privacy = graph, privacy
        self.disabled = set(disabled or ())
        self.cabin_used = defaultdict(lambda: [0.0, 0.0, 0.0])

    def choose_cabin(self, task, predictor, used):
        choices = []
        for cabin, machine_ids in self.graph.cabin_machines.items():
            machines = [self.graph.machines[m] for m in machine_ids]
            total = [sum(m[k] for m in machines) for k in ("cpu", "memory", "gpu")]
            occupied = self.cabin_used[cabin]
            if any(occupied[i] + task[k] > total[i] for i, k in enumerate(("cpu", "memory", "gpu"))):
                continue
            trusted = sum(self.privacy.aggregate_machine(m)["trusted"] for m in machines) / len(machines)
            fit = 0.5 if "graph" in self.disabled else max(self.graph.graph_affinity(task, m) for m in machines)
            risk = 0.0 if "behavior" in self.disabled else sum(
                predictor.predict(task, m, used[m["machine_id"]]) for m in machines
            ) / len(machines)
            privacy_penalty = 0.4 if self.privacy.level(task) >= 3 and trusted < 0.5 else 0.0
            choices.append((0.45 * (1 - fit) + 0.35 * risk + privacy_penalty - 0.2 * trusted, cabin))
        return min(choices)[1] if choices else None

    def reserve(self, cabin, task):
        used = self.cabin_used[cabin]
        used[0] += task["cpu"]
        used[1] += task["memory"]
        used[2] += task["gpu"]


class CCFScheduler:
    """Rolling online scheduler with hierarchical CCF decision making."""

    def __init__(self, graph, predictor, cabin, privacy, objective=None):
        self.graph, self.predictor, self.cabin, self.privacy = graph, predictor, cabin, privacy
        self.objective = objective or CCFObjective(graph, predictor, privacy)
        self.used = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.running = []
        self.cabin_running = []

    def release(self, now):
        while self.running and self.running[0][0] <= now:
            _, machine_id, cpu, memory, gpu = heapq.heappop(self.running)
            used = self.used[machine_id]
            used[0] -= cpu
            used[1] -= memory
            used[2] -= gpu
        while self.cabin_running and self.cabin_running[0][0] <= now:
            _, cabin, cpu, memory, gpu = heapq.heappop(self.cabin_running)
            used = self.cabin.cabin_used[cabin]
            used[0] -= cpu
            used[1] -= memory
            used[2] -= gpu

    def run(self, tasks):
        assignments = []
        for task in tasks:
            self.release(task["release"])
            cabin = self.cabin.choose_cabin(task, self.predictor, self.used)
            if cabin is None:
                assignments.append({**task, "status": "rejected", "reason": "no_feasible_cabin"})
                continue
            ranked = []
            for machine_id in self.graph.cabin_machines[cabin]:
                machine = self.graph.machines[machine_id]
                used = self.used[machine_id]
                if "privacy" not in self.objective.disabled and not self.privacy.allow(task, machine):
                    continue
                if not self.graph.feasible(task, machine, used):
                    continue
                cabin_penalty = 0.0 if machine["cabin"] == cabin else 1.0
                parts = self.objective.components(task, machine, used, cabin_penalty)
                ranked.append((self.objective.total(parts), machine, parts))
            if not ranked:
                assignments.append({**task, "status": "rejected", "reason": "privacy_or_node_capacity"})
                continue
            _, machine, parts = min(ranked, key=lambda item: item[0])
            mid = machine["machine_id"]
            used = self.used[mid]
            used[0] += task["cpu"]
            used[1] += task["memory"]
            used[2] += task["gpu"]
            finish = task["release"] + task["duration"]
            heapq.heappush(self.running, (finish, mid, task["cpu"], task["memory"], task["gpu"]))
            self.cabin.reserve(cabin, task)
            heapq.heappush(self.cabin_running, (finish, cabin, task["cpu"], task["memory"], task["gpu"]))
            self.predictor.observe(task, machine, used[0] / max(machine["cpu"], 1.0))
            assignments.append({**task, "status": "scheduled", "assigned_machine": mid,
                                "assigned_cabin": cabin, "finish_time": finish,
                                "security_level": self.privacy.level(task),
                                "objective_total": self.objective.total(parts),
                                "canonical_objective_total": self.objective.canonical_total(parts),
                                "graph_cost": parts["graph"], "behavior_cost": parts["behavior"],
                                "cabin_cost": parts["cabin"], "privacy_cost": parts["privacy"]})
        return assignments


def read_tasks(path, split="train", limit=0):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = []
        for row in csv.DictReader(handle):
            if split and row["split"] != split:
                continue
            rows.append({
                "worker_name": row["worker_name"], "job_name": row["job_name"], "task_name": row["task_name"],
                "release": f(row.get("release_time", row.get("arrival_time"))),
                "duration": max(0.001, f(row["duration_s"])),
                "deadline": f(row["deadline_s"]), "cpu": f(row["cpu_request"]),
                "memory": f(row["memory_request_gb"]), "gpu": f(row["gpu_request"]),
                "gpu_type": row.get("gpu_type") or "", "workload": row.get("workload") or "",
            })
            if limit and len(rows) >= limit:
                break
    return rows
