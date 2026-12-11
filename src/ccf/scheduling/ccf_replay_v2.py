#!/usr/bin/env python3
"""Causal, event-driven CCF placement experiment. Standard library only.

This is a fixed-service-time simulation, not a DAG execution simulator or a
cryptographic privacy implementation. Placement scores do not use a pending task's observed duration. The legacy
queue uses service-derived deadlines/expiry (an oracle assumption); the
historical queue uses frozen training medians for priority and expiry.
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
import hashlib
import heapq
import json
import math
import os
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from ccf.models.behavior_models import MODELS, make_model


VERSION = "ccf-replay-v2.4"
CABIN_POLICIES = ("legacy_mean", "load_guard", "behavior_guard", "quality_guard")
RESOURCES = ("cpu", "memory", "gpu")
WEIGHTS = dict(graph=0.35, behavior=0.25, cabin=0.20, privacy=0.15, fragmentation=0.05)
SCENARIOS = {"low": (0.10, 0.75), "medium": (0.30, 0.50), "high": (0.50, 0.25)}
METHODS = ("ccf_full", "no_graph", "no_behavior", "no_cabin", "no_privacy",
           "first_fit", "greedy_load", "random", "no_reservation")


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
    os.replace(temporary, path)


def rank_key(seed, namespace, identity):
    return hashlib.sha256(f"{seed}/{namespace}/{identity}".encode()).digest()


def prepare(tasks_path, machines_path, scenario, seed=0, machine_fraction=1.0,
            arrival_scale=1.0):
    return prepare_rows(load_csv(tasks_path), load_csv(machines_path), scenario,
                        seed, machine_fraction, arrival_scale)


def prepare_rows(tasks, machines, scenario, seed=0, machine_fraction=1.0,
                 arrival_scale=1.0):
    if not 0 < machine_fraction <= 1 or arrival_scale <= 0:
        raise ValueError("machine_fraction must be in (0,1]; arrival_scale must be positive")
    for m in machines:
        for k in RESOURCES:
            m[k] = float(m[k])
        if any(not math.isfinite(m[k]) or m[k] < 0 for k in RESOURCES) or m["cpu"] == 0 or m["memory"] == 0:
            raise ValueError(f"Invalid machine capacity: {m['machine_id']}")
    if not tasks or not machines:
        raise ValueError("Tasks and machines must be nonempty")
    if len({t["worker_name"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task IDs")
    if len({m["machine_id"] for m in machines}) != len(machines):
        raise ValueError("Duplicate machine IDs")
    # Stable, nested machine subsets; privacy tiers use a separate stable rank.
    machines.sort(key=lambda m: rank_key(seed, "machine_subset", m["machine_id"]))
    machines = sorted(machines[:max(1, math.ceil(len(machines) * machine_fraction))],
                      key=lambda m: m["machine_id"])
    high_fraction, trust_fraction = SCENARIOS[scenario]
    for gpu in (False, True):
        group = sorted((m for m in machines if (m["gpu"] > 0) == gpu),
                       key=lambda m: rank_key(seed, "trust", m["machine_id"]))
        for index, m in enumerate(group):
            m["trusted"] = index < math.floor(len(group) * trust_fraction + 0.5)
    for index, task in enumerate(tasks):
        task["index"] = index
        for k in (*RESOURCES, "release", "duration"):
            task[k] = float(task[k])
        task["release"] *= arrival_scale
        if not math.isfinite(task["release"]) or task["duration"] <= 0 or any(
                not math.isfinite(task[k]) or task[k] < 0 for k in (*RESOURCES, "duration")):
            raise ValueError(f"Invalid task: {task['worker_name']}")
    ranked = sorted(tasks, key=lambda t: rank_key(seed, "security", t["worker_name"]))
    for index, task in enumerate(ranked):
        task["high_security"] = index < math.floor(len(tasks) * high_fraction + 0.5)
    tasks.sort(key=lambda t: (t["release"], t["worker_name"]))
    for index, task in enumerate(tasks):
        task["index"] = index
    return tasks, machines


class Replay:
    def __init__(self, tasks, machines, training, method, factor=1.0, max_wait_factor=2.0,
                 seed=0, cabin_policy="legacy_mean", guard_margin=0.05,
                 behavior_model="median", behavior_update=None, queue_policy="oracle",
                 reserve_scarce=False, behavior_signal="legacy", candidate_queue="deadline",
                 reserve_waiting_high=False):
        if method not in METHODS or factor <= 0 or max_wait_factor < 0:
            raise ValueError("Invalid method, deadline factor or max wait factor")
        if cabin_policy not in CABIN_POLICIES or not math.isfinite(guard_margin) or not 0 <= guard_margin <= 1:
            raise ValueError("Invalid cabin policy or guard margin")
        if queue_policy not in ("oracle", "historical"):
            raise ValueError("Invalid queue policy")
        if behavior_signal not in ("legacy", "resource_time"):
            raise ValueError("Invalid behavior signal")
        if candidate_queue not in ("deadline", "shortest", "fresh", "fresh_shared", "response_shared", "resource_response_shared", "resource_aging_shared", "scarcity_shared") or (candidate_queue != "deadline" and queue_policy != "historical"):
            raise ValueError("Candidate queue requires historical estimates")
        self.candidate_queue = candidate_queue
        self.reserve_waiting_high = bool(reserve_waiting_high)
        self.high_backlog = False
        self.behavior_signal = behavior_signal
        self.queue_policy, self.reserve_scarce = queue_policy, bool(reserve_scarce)
        self.tasks, self.machines = tasks, machines
        self.method, self.factor, self.max_wait_factor = method, factor, max_wait_factor
        self.cabin_policy, self.guard_margin = cabin_policy, guard_margin
        if behavior_model not in MODELS:
            raise ValueError("unknown behavior model")
        self.behavior_update = behavior_update or ("online" if behavior_model == "median" else "frozen")
        if self.behavior_update not in ("online", "frozen") or (self.behavior_update == "online" and behavior_model != "median"):
            raise ValueError("online updating is supported only for median; use frozen for model comparisons")
        self.behavior_model = behavior_model
        self.cabin_diagnostics = Counter()
        self.last_decision = {}
        self.disabled = method[3:] if method.startswith("no_") else ""
        self.rng = random.Random(seed)
        self.used = {m["machine_id"]: [0.0] * 3 for m in machines}
        self.running = []
        self.active_predictions = defaultdict(dict)
        self.active_demands = defaultdict(dict)
        self.job_cabins = defaultdict(Counter)
        self.job_machines = defaultdict(Counter)
        self.history = defaultdict(list)
        for task in training:
            self.history[task.get("workload") or "unknown"].append(float(task["duration"]))
        values = [v for group in self.history.values() for v in group]
        self.fallback_duration = statistics.median(values) if values else 300.0
        self.estimate = {k: statistics.median(v) for k, v in self.history.items()}
        self.queue_estimates = dict(self.estimate)  # frozen and shared by every model/method
        if self.candidate_queue in ("response_shared", "resource_response_shared", "resource_aging_shared", "scarcity_shared") and any(
                not math.isfinite(v) or v <= 0 for v in (*self.queue_estimates.values(), self.fallback_duration)):
            raise ValueError("Response queue requires positive finite historical durations")
        self.behavior_predictor = make_model(behavior_model, training) if behavior_model != "median" else None
        self.candidate_cache = {}
        self.feasible_cache = {}
        self.resource_scales = [max(m[k] for m in machines) or 1.0 for k in RESOURCES]
        self.rows = []
        self.attempts = 0
        self.pending_view = {}

    def predict_duration(self, task):
        if self.behavior_predictor is not None:
            return self.behavior_predictor.predict(task)
        return self.estimate.get(task.get("workload") or "unknown", self.fallback_duration)

    def allowed(self, task, machine):
        return not task["high_security"] or machine["trusted"]

    def static_candidates(self, task):
        enforce = self.method != "no_privacy"
        key = tuple(task[k] for k in RESOURCES) + (task["high_security"] and enforce,)
        if key not in self.candidate_cache:
            self.candidate_cache[key] = [m for m in self.machines
                                        if all(task[k] <= m[k] + 1e-9 for k in RESOURCES)
                                        and (not enforce or self.allowed(task, m))]
        return self.candidate_cache[key]

    def parts(self, task, machine, now):
        mid = machine["machine_id"]
        used = self.used[mid]
        # Resource compatibility + observed job/machine relation, no hash embeddings.
        demand = [task[k]/scale for k, scale in zip(RESOURCES, self.resource_scales)]
        capacity = [machine[k]/scale for k, scale in zip(RESOURCES, self.resource_scales)]
        norm = math.sqrt(sum(v*v for v in demand) * sum(v*v for v in capacity))
        cosine = sum(a*b for a, b in zip(demand, capacity)) / norm if norm else 1.0
        job = task["job_name"]
        placements = self.job_machines.get(job, {})
        count = sum(placements.values())
        relation = placements.get(mid, 0) / count if count else 0.0
        # Trace gpu_type describes the original host, not a requested type. Do
        # not use it to steer replay back toward the observed placement.
        graph = 0.8 * max(0.0, 1 - cosine) + 0.2 * (1 - relation if count else 0)
        predicted = self.predict_duration(task)
        load = [used[i] / machine[k] for i, k in enumerate(RESOURCES) if machine[k] > 0]
        remaining = sum(max(0, finish - now) for finish in self.active_predictions[mid].values())
        if self.behavior_signal == "resource_time":
            remaining = max((sum(max(0, finish-now) * self.active_demands[mid][idx][i] / machine[k]
                                 for idx, finish in self.active_predictions[mid].items())
                             for i, k in enumerate(RESOURCES) if machine[k] > 0), default=0.0)
        behavior = 0.5 * (max(load) if load else 0) + 0.5 * remaining / (remaining + predicted)
        cabins = self.job_cabins.get(job, {})
        prior = sum(cabins.values())
        cabin = 1 - cabins.get(machine["cabin"], 0) / prior if prior else 0.0
        # Post-placement free fraction, same evaluator for all methods.
        free = [(machine[k] - used[i] - task[k]) / machine[k]
                for i, k in enumerate(RESOURCES) if machine[k] > 0]
        fragmentation = sum(free)/len(free)
        return dict(graph=graph, behavior=behavior, cabin=cabin,
                    privacy=float(not self.allowed(task, machine)), fragmentation=fragmentation)

    def queue_duration(self, task):
        if self.queue_policy == "oracle":
            return task["duration"]
        return self.queue_estimates.get(task.get("workload") or "unknown", self.fallback_duration)

    def feasible_candidates(self, task):
        key = tuple(task[k] for k in RESOURCES) + (task["high_security"],)
        if key in self.feasible_cache:
            return self.feasible_cache[key]
        candidates = [m for m in self.static_candidates(task)
                      if all(self.used[m["machine_id"]][i] + task[k] <= m[k] + 1e-9
                             for i, k in enumerate(RESOURCES))]
        if self.reserve_waiting_high and self.method == "ccf_full" and self.high_backlog and not task["high_security"]:
            ordinary = [m for m in candidates if not m["trusted"]]
            if ordinary:
                candidates = ordinary
        # Optional work-conserving reservation: avoid consuming specialized
        # capacity when a feasible less-specialized node exists. No future
        # arrivals, measured durations or original placements enter this rule.
        if (self.reserve_scarce and self.disabled != "reservation"
                and self.method not in ("first_fit", "greedy_load", "random", "no_privacy")):
            if not task["high_security"]:
                ordinary = [m for m in candidates if not m["trusted"]]
                if ordinary:
                    candidates = ordinary
            if task["gpu"] == 0:
                cpu_only = [m for m in candidates if m["gpu"] == 0]
                if cpu_only:
                    candidates = cpu_only
        self.feasible_cache[key] = candidates
        return candidates

    def set_high_backlog(self, value):
        if self.high_backlog != value:
            self.high_backlog = value
            self.feasible_cache.clear()

    def choose(self, task, now):
        self.last_decision = {}
        candidates = self.feasible_candidates(task)
        self.attempts += 1
        if not candidates:
            return None
        if self.method == "first_fit":
            machine = candidates[0]
            return machine, self.parts(task, machine, now)
        if self.method == "random":
            machine = self.rng.choice(candidates)
            return machine, self.parts(task, machine, now)
        if self.method == "greedy_load":
            machine = min(candidates, key=lambda m: (
                sum(self.used[m["machine_id"]][i] / m[k]
                    for i, k in enumerate(RESOURCES) if m[k] > 0), m["machine_id"]))
            return machine, self.parts(task, machine, now)
        scored = [(m, self.parts(task, m, now)) for m in candidates]
        if self.disabled != "cabin":
            if self.cabin_policy != "legacy_mean":
                return self.choose_guarded_cabin(task, scored)
            # Hierarchy over actually feasible nodes, avoiding aggregate false feasibility.
            groups = defaultdict(list)
            for m, parts in scored:
                groups[m["cabin"]].append(parts)
            def cabin_score(item):
                cabin, parts = item
                score = sum(sum(WEIGHTS[k]*p[k] for k in WEIGHTS if k != self.disabled)
                            for p in parts)/len(parts)
                return score, cabin
            chosen = min(groups.items(), key=cabin_score)[0]
            scored = [(m, p) for m, p in scored if m["cabin"] == chosen]
        machine, parts = min(scored, key=lambda item: (
            sum(WEIGHTS[k] * item[1][k] for k in WEIGHTS if k != self.disabled),
            item[0]["machine_id"]))
        return machine, parts

    def choose_guarded_cabin(self, task, scored):
        """Locality choice with a bounded current risk or load difference.

        Each cabin exposes its best eligible node. The full objective ranks
        those representatives. Behavior ablation also disables behavior-based
        eligibility. These guards bound their immediate signal, not SLA regret.
        """
        def projected_load(machine):
            used = self.used[machine["machine_id"]]
            return max((used[i]+task[k])/machine[k]
                       for i, k in enumerate(RESOURCES) if machine[k] > 0)

        def primary_quality(parts):
            return sum(WEIGHTS[k]*parts[k] for k in WEIGHTS if k not in ("cabin", self.disabled))

        applied = not (self.cabin_policy == "behavior_guard" and self.disabled == "behavior")
        signal = {"load_guard": "projected_load", "behavior_guard": "behavior_risk",
                  "quality_guard": "primary_quality"}[self.cabin_policy]
        values = {m["machine_id"]: projected_load(m) if signal == "projected_load" else
                  primary_quality(p) if signal == "primary_quality" else p["behavior"]
                  for m, p in scored}
        best_value = min(values.values()) if applied else None
        threshold = best_value+self.guard_margin if applied else None
        eligible = [(m, p) for m, p in scored
                    if not applied or values[m["machine_id"]] <= threshold+1e-12]
        def node_key(item):
            machine, parts = item
            if signal == "primary_quality":
                return parts["cabin"], values[machine["machine_id"]], machine["machine_id"]
            return (sum(WEIGHTS[k]*parts[k] for k in WEIGHTS if k != self.disabled),
                    machine["machine_id"])

        representatives = {}
        for candidate in eligible:
            cabin = candidate[0]["cabin"]
            if cabin not in representatives or node_key(candidate) < node_key(representatives[cabin]):
                representatives[cabin] = candidate
        machine, parts = min(representatives.values(), key=node_key)
        history = self.job_cabins.get(task["job_name"], {})
        preferred = min(history, key=lambda c: (-history[c], c)) if history else None
        reason = "first_job_placement" if preferred is None else "preferred_cabin_selected"
        if preferred is not None and machine["cabin"] != preferred:
            self.cabin_diagnostics["preferred_cabin_fallbacks"] += 1
            if not any(m["cabin"] == preferred for m, _ in scored):
                reason = "preferred_cabin_unavailable"
            elif not any(m["cabin"] == preferred for m, _ in eligible):
                reason = {"projected_load": "preferred_cabin_load_guard",
                          "behavior_risk": "preferred_cabin_risk_guard",
                          "primary_quality": "preferred_cabin_quality_guard"}[signal]
            else:
                reason = "score_prefers_other_cabin"
            self.cabin_diagnostics[reason] += 1
        removed = len(scored)-len(eligible)
        self.cabin_diagnostics["guarded_placements" if applied else "behavior_guard_bypassed"] += 1
        self.cabin_diagnostics["filtered_candidates"] += removed
        self.last_decision = dict(cabin_decision_reason=reason, preferred_cabin=preferred,
                                  guard_signal=signal, guard_applied=applied,
                                  guard_min_value=best_value, guard_threshold=threshold,
                                  guard_selected_value=values[machine["machine_id"]] if applied else None,
                                  guard_candidates_removed=removed)
        if signal == "projected_load":
            self.last_decision.update(guard_min_post_load=best_value,
                                      guard_selected_post_load=values[machine["machine_id"]])
        return machine, parts

    def reject(self, task, reason, now):
        self.rows.append({**task, "status": "rejected", "reason": reason,
                          "decision_time": now, "queue_duration": self.queue_duration(task), "deadline": task["release"] + self.factor * task["duration"]})

    def start(self, task, machine, parts, now):
        self.feasible_cache.clear()
        mid = machine["machine_id"]
        prediction = self.predict_duration(task)
        self.active_predictions[mid][task["index"]] = now + prediction
        self.active_demands[mid][task["index"]] = tuple(task[k] for k in RESOURCES)
        for i, k in enumerate(RESOURCES):
            self.used[mid][i] += task[k]
        finish = now + task["duration"]
        heapq.heappush(self.running, (finish, task["index"], mid, task))
        self.job_machines[task["job_name"]][mid] += 1
        self.job_cabins[task["job_name"]][machine["cabin"]] += 1
        self.rows.append({**task, "status": "scheduled", "assigned_machine": mid,
                          "assigned_cabin": machine["cabin"], "trusted": machine["trusted"],
                          "start_time": now, "finish_time": finish, "predicted_duration": prediction,
                          "queue_duration": self.queue_duration(task),
                          "deadline": task["release"] + self.factor * task["duration"],
                          "behavior_model": self.behavior_model,
                          "behavior_update": self.behavior_update,
                          "canonical_objective_total": sum(WEIGHTS[k] * parts[k] for k in WEIGHTS),
                          **self.last_decision,
                          **{k + "_cost": v for k, v in parts.items()}})

    def run(self):
        if not self.tasks:
            raise ValueError("Empty evaluation window")
        position, pending, now = 0, [], self.tasks[0]["release"]
        while position < len(self.tasks) or pending or self.running:
            # Completion precedes admission at identical timestamps.
            while self.running and self.running[0][0] <= now:
                _, _, mid, task = heapq.heappop(self.running)
                self.feasible_cache.clear()
                for i, k in enumerate(RESOURCES):
                    self.used[mid][i] -= task[k]
                    if self.used[mid][i] < -1e-6:
                        raise AssertionError("Negative resource accounting")
                self.active_predictions[mid].pop(task["index"])
                self.active_demands[mid].pop(task["index"])
                key = task.get("workload") or "unknown"
                if self.behavior_update == "online":
                    self.estimate[key] = 0.2 * task["duration"] + 0.8 * self.estimate.get(key, self.fallback_duration)
            while position < len(self.tasks) and self.tasks[position]["release"] <= now:
                task = self.tasks[position]
                if self.static_candidates(task):
                    pending.append(task)
                else:
                    self.reject(task, "static_capacity_or_privacy", now)
                position += 1
            waiting = []
            # Common queue with backfill. Historical mode uses training-only
            # budgets; oracle mode explicitly uses observed service durations.
            if self.candidate_queue == "shortest" and self.method == "ccf_full":
                pending.sort(key=lambda t: (self.queue_duration(t), t["release"], t["worker_name"]))
            elif self.candidate_queue == "response_shared":
                pending.sort(key=lambda t: (-(now - t["release"]) / self.queue_duration(t),
                                            t["release"], t["worker_name"]))
            elif self.candidate_queue == "scarcity_shared":
                counts = {}
                def scarcity(t):
                    signature = tuple(t[k] for k in RESOURCES) + (t["high_security"],)
                    if signature not in counts:
                        counts[signature] = sum(
                            all(self.used[m["machine_id"]][i] + t[k] <= m[k] + 1e-9
                                for i, k in enumerate(RESOURCES)) for m in self.static_candidates(t))
                    count = counts[signature]
                    return (count == 0, count, -(now - t["release"]) / self.queue_duration(t),
                            t["release"], t["worker_name"])
                pending.sort(key=scarcity)
            elif self.candidate_queue in ("resource_response_shared", "resource_aging_shared"):
                def priority(t):
                    waited = now - t["release"]
                    duration = self.queue_duration(t)
                    age = waited / (self.max_wait_factor * duration) if self.max_wait_factor else math.inf
                    size = max(max(t[k] / scale for k, scale in zip(RESOURCES, self.resource_scales)), 1e-12)
                    if self.candidate_queue == "resource_aging_shared" and age >= 0.5:
                        return (0, -age, t["release"], t["worker_name"])
                    return (1, -waited / (duration * size), t["release"], t["worker_name"])
                pending.sort(key=priority)
            elif self.candidate_queue == "fresh_shared" or (self.candidate_queue == "fresh" and self.method == "ccf_full"):
                pending.sort(key=lambda t: (t["release"] < now, t["release"] + self.factor*self.queue_duration(t),
                                            t["release"], t["worker_name"]))
            else:
                pending.sort(key=lambda t: (t["release"] + self.factor*self.queue_duration(t),
                                            t["release"], t["worker_name"]))
            high_pending = sum(t["high_security"] for t in pending)
            self.pending_view = {t["index"]: t for t in pending}
            for task in pending:
                self.set_high_backlog(high_pending > 0)
                expiry = task["release"] + self.max_wait_factor * self.queue_duration(task)
                choice = self.choose(task, now)
                if choice is not None:
                    self.start(task, *choice, now)
                    self.pending_view.pop(task["index"])
                    high_pending -= task["high_security"]
                elif now >= expiry:
                    self.reject(task, "queue_timeout", now)
                    self.pending_view.pop(task["index"])
                    high_pending -= task["high_security"]
                else:
                    waiting.append(task)
            pending = waiting
            events = []
            if position < len(self.tasks):
                events.append(self.tasks[position]["release"])
            if self.running:
                events.append(self.running[0][0])
            if pending:
                events.append(min(t["release"] + self.max_wait_factor * self.queue_duration(t) for t in pending))
            if not events:
                break
            next_time = min(events)
            if next_time <= now:
                raise AssertionError("Event loop failed to advance")
            now = next_time
        if any(abs(v) > 1e-5 for used in self.used.values() for v in used):
            raise AssertionError("Resources not released")
        return sorted(self.rows, key=lambda r: r["index"])


def evaluate(rows, machines, runtime):
    scheduled = [r for r in rows if r["status"] == "scheduled"]
    n, s = len(rows), len(scheduled)
    late = sum(r["finish_time"] > r["deadline"] + 1e-8 for r in scheduled)
    high = [r for r in scheduled if r["high_security"]]
    privacy = sum(not r["trusted"] for r in high)
    horizon = max(r.get("finish_time", r.get("decision_time", r["release"])) for r in rows) - min(r["release"] for r in rows)
    def mean(values):
        return statistics.mean(values) if values else None
    metrics = dict(requested_tasks=n, scheduled_tasks=s, rejected_tasks=n-s,
                   schedule_success_rate=s/n, deadline_violation_rate=late/s if s else None,
                   sla_failure_rate=(n-s+late)/n, on_time_success_rate=(s-late)/n,
                   high_security_tasks=sum(r["high_security"] for r in rows),
                   scheduled_high_security_tasks=len(high), privacy_violations=privacy,
                   privacy_violation_rate=privacy/s if s else None,
                   high_security_violation_rate=privacy/len(high) if high else None,
                   mean_flow_time=mean([r["finish_time"]-r["release"] for r in scheduled]),
                   mean_wait_time=mean([r["start_time"]-r["release"] for r in scheduled]),
                   mean_canonical_objective=mean([r["canonical_objective_total"] for r in scheduled]),
                   machines_used=len({r["assigned_machine"] for r in scheduled}),
                   elapsed_seconds=runtime, tasks_per_second=n/runtime if runtime else None,
                   replay_horizon_s=horizon, rejection_reasons=dict(Counter(r["reason"] for r in rows if r["status"] != "scheduled")))
    pairs, local = 0, 0
    jobs = defaultdict(Counter)
    for r in scheduled:
        jobs[r["job_name"]][r["assigned_cabin"]] += 1
    for cabins in jobs.values():
        count = sum(cabins.values())
        pairs += count*(count-1)//2
        local += sum(v*(v-1)//2 for v in cabins.values())
    metrics["cabin_locality"] = local/pairs if pairs else None
    metrics["same_job_pairs"] = pairs
    for k in RESOURCES:
        denominator = sum(m[k] for m in machines)*horizon
        value = sum(r[k]*r["duration"] for r in scheduled)/denominator if denominator else None
        if value is not None and not -1e-8 <= value <= 1+1e-8:
            raise AssertionError(f"Invalid {k} utilization: {value}")
        metrics[k+"_utilization"] = value
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--machines", required=True)
    parser.add_argument("--training", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", choices=METHODS, default="ccf_full")
    parser.add_argument("--privacy", choices=SCENARIOS, default="medium")
    parser.add_argument("--deadline-factor", type=float, default=1.0)
    parser.add_argument("--max-wait-factor", type=float, default=2.0)
    parser.add_argument("--machine-fraction", type=float, default=1.0)
    parser.add_argument("--arrival-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cabin-policy", choices=CABIN_POLICIES, default="legacy_mean")
    parser.add_argument("--guard-margin", type=float, default=0.05,
                        help="Absolute margin in the selected guard signal; not an SLA guarantee")
    parser.add_argument("--behavior-model", choices=MODELS, default="median")
    parser.add_argument("--behavior-update", choices=("online", "frozen"), default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    tasks, machines = prepare(args.tasks, args.machines, args.privacy, args.seed,
                              args.machine_fraction, args.arrival_scale)
    training = load_csv(args.training)
    evaluation_start = min(float(r["trace_release"]) for r in tasks)
    if any(float(t["completed_at"]) >= evaluation_start for t in training):
        raise ValueError("Training must complete before the evaluation window begins")
    replay = Replay(tasks, machines, training, args.method, args.deadline_factor,
                    args.max_wait_factor, args.seed, args.cabin_policy, args.guard_margin,
                    behavior_model=args.behavior_model, behavior_update=args.behavior_update)
    rows = replay.run()
    runtime = time.perf_counter()-started
    metrics = evaluate(rows, machines, runtime)
    metrics.update(behavior_model=args.behavior_model, behavior_update=replay.behavior_update,
                   version=VERSION, method=args.method, privacy_scenario=args.privacy,
                   deadline_factor=args.deadline_factor, label_seed=args.seed,
                   max_wait_factor=args.max_wait_factor, machine_fraction=args.machine_fraction,
                   arrival_scale=args.arrival_scale, machine_count=len(machines),
                   trusted_gpu_nodes=sum(m["trusted"] for m in machines if m["gpu"] > 0),
                   gpu_nodes=sum(m["gpu"] > 0 for m in machines),
                   placement_attempts=replay.attempts, objective_weights=WEIGHTS,
                   cabin_policy=args.cabin_policy, guard_margin=args.guard_margin,
                   cabin_diagnostics=dict(replay.cabin_diagnostics),
                   security_labels_are_synthetic_scenarios=True,
                   service_time_model="observed trace duration, invariant across placement",
                   deadline_below_service_time=args.deadline_factor < 1,
                   queue_discipline="earliest deadline first with backfill; expiry admission inclusive",
                   capacity_state="empty at each evaluation window; no original background load")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"assignments.csv", rows)
    atomic_json(output/"metrics.json", metrics)
    print(json.dumps(metrics, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
