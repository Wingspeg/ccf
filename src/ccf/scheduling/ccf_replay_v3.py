#!/usr/bin/env python3
"""CCF replay v3: adds an explicit, labeled communication/aggregation model.

Why this file exists
--------------------
The v2 replay engine establishes a clean, causal, trace-driven pipeline, but the
cabin layer has no benefit side: service time is the observed trace duration and
does not depend on placement, and a cabin is only a resource-spec grouping.
Consequences measured in v2.2-v2.4:

  * every cabin-preferring policy trades timeliness for logical aggregation;
  * No-Cabin matches or beats CCF on SLA failure rate, so the cabin layer
    cannot claim a timeliness benefit;
  * the "cabin locality" metric is a standalone observation, not a modelled cost.

This module adds the missing side as an explicit modelling assumption, never as
a measured Alibaba property:

  interaction structure
      Instances of the same job interact.  The trace exposes job_name, so the
      interaction graph is "same-job instance pairs" -- the same pairs the
      cabin_locality metric already counts.
  data volume
      `--comm-bytes` GB exchanged per interacting pair.  Assumption.
  topology
      `--intra-bps` and `--inter-bps` bytes/s for intra-cabin and inter-cabin
      transfer.  Assumption.  intra >= inter.
  effect on decisions
      A `comm` component enters the placement objective.  Its value is the
      fraction of the job's interactions that would cross cabins, scaled by the
      relative penalty (1 - intra/inter).  With --comm-bytes 0 the component is
      identically zero, which reproduces v2 exactly (regression-tested).
  effect on evaluation
      Physical, assumption-labeled metrics are reported next to the existing
      ones: cross/same-cabin pair counts, modeled communication seconds, and a
      derived job makespan that adds a barrier-style synchronization tail.

Nothing here changes the simulator's causality: service time is still the
observed trace duration, deadlines are still the synthetic SLA, and the
placement score does not read the pending duration. The default oracle queue
uses service-derived budgets; --queue-policy historical uses training-only
budgets shared by all methods. Report this distinction with every table.

Source and environment hashes are recorded by the current v3 protocol.
Historical protocols require their own matching source snapshots.
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import json
import math
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from ccf.scheduling import ccf_replay_v2 as v2


VERSION = "ccf-replay-v3.0"
COMM_WEIGHT_DEFAULT = 0.0
# v3 adds a policy whose second-level objective is the modeled communication
# cost instead of the ad-hoc cabin-affinity heuristic.
CABIN_POLICIES3 = tuple(v2.CABIN_POLICIES) + ("comm_guard",)


def weights_with_comm(comm_weight):
    """Placement weights: v2 weights plus the optional comm component."""
    weights = dict(v2.WEIGHTS)
    weights["comm"] = float(comm_weight)
    return weights


class ReplayV3(v2.Replay):
    """v2 replay with an optional modeled communication cost for cabin placement."""

    def __init__(self, *args, comm_bytes=0.0, intra_bps=1e9, inter_bps=1e8,
                 comm_weight=COMM_WEIGHT_DEFAULT, behavior_model="median",
                 placement_policy="standard", **kwargs):
        if placement_policy not in ("standard", "queue_pressure", "balanced_guard", "adaptive_guard", "forecast_guard"):
            raise ValueError("Invalid placement policy")
        cabin_policy = kwargs.get("cabin_policy", "legacy_mean")
        if cabin_policy not in CABIN_POLICIES3:
            raise ValueError("Invalid cabin policy")
        if cabin_policy == "comm_guard":
            # v2 validates the policy name against its own table only
            kwargs["cabin_policy"] = "legacy_mean"
        super().__init__(*args, behavior_model=behavior_model, **kwargs)
        if placement_policy in ("queue_pressure", "forecast_guard") and self.queue_policy != "historical":
            raise ValueError("Placement policy requires historical information")
        self.placement_policy = placement_policy
        self.cabin_policy = cabin_policy
        if comm_bytes < 0 or intra_bps <= 0 or inter_bps <= 0:
            raise ValueError("comm_bytes must be >= 0 and bandwidths must be > 0")
        if intra_bps < inter_bps:
            raise ValueError("intra-cabin bandwidth must be >= inter-cabin bandwidth")
        if comm_weight < 0:
            raise ValueError("comm_weight must be >= 0")
        self.comm_bytes = float(comm_bytes)
        self.intra_bps = float(intra_bps)
        self.inter_bps = float(inter_bps)
        self.comm_weight = float(comm_weight)
        self.weights = weights_with_comm(self.comm_weight)
        # Relative excess of a cross-cabin transfer, normalized by the
        # cross-cabin transfer time: 1 - inter/intra in [0, 1] for intra >= inter.
        self.cross_penalty = 1.0 - self.inter_bps / self.intra_bps
        self.comm_seconds = 0.0
        self.comm_pairs = 0

    # -- decision metric ---------------------------------------------------
    def comm_cost(self, task, machine):
        """Modeled communication cost of putting this task in this cabin.

        Only the interactions of the *new* instance are counted: it interacts
        with every already-placed instance of the same job.  Same-cabin
        interactions are cheap, cross-cabin interactions are slow.
        """
        if self.comm_bytes <= 0 or self.disabled == "cabin":
            return 0.0
        cabins = self.job_cabins.get(task["job_name"], {})
        prior = sum(cabins.values())
        if not prior:
            return 0.0
        same = cabins.get(machine["cabin"], 0)
        cross = prior - same
        return (cross / prior) * self.cross_penalty

    def parts(self, task, machine, now):
        parts = super().parts(task, machine, now)
        parts["comm"] = self.comm_cost(task, machine)
        return parts

    def choose(self, task, now):
        """v2 selection with the optional comm component in the objective."""
        use_comm_guard = (self.cabin_policy == "comm_guard" and self.disabled != "cabin")
        if self.comm_weight <= 0 and not use_comm_guard and not (self.placement_policy != "standard" and self.method == "ccf_full"):
            return super().choose(task, now)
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
                    for i, k in enumerate(v2.RESOURCES) if m[k] > 0), m["machine_id"]))
            return machine, self.parts(task, machine, now)
        scored = [(m, self.parts(task, m, now)) for m in candidates]
        if self.placement_policy == "queue_pressure" and self.method == "ccf_full":
            return self.choose_queue_pressure(task, scored)
        if self.placement_policy in ("balanced_guard", "adaptive_guard") and self.method == "ccf_full":
            return self.choose_balanced_guard(task, scored)
        if self.placement_policy == "forecast_guard" and self.method == "ccf_full":
            return self.choose_forecast_guard(task, scored)
        if use_comm_guard:
            return self.choose_comm_guard(task, scored)
        if self.disabled != "cabin" and self.cabin_policy != "legacy_mean":
            return self.choose_guarded_cabin(task, scored)
        groups = defaultdict(list)
        for m, parts in scored:
            groups[m["cabin"]].append(parts)
        def cabin_score(item):
            cabin, cabin_parts = item
            score = sum(sum(self.weights[k]*p[k] for k in self.weights if k != self.disabled)
                        for p in cabin_parts)/len(cabin_parts)
            return score, cabin
        chosen = min(groups.items(), key=cabin_score)[0]
        scored = [(m, p) for m, p in scored if m["cabin"] == chosen]
        machine, parts = min(scored, key=lambda item: (
            sum(self.weights[k] * item[1][k] for k in self.weights if k != self.disabled),
            item[0]["machine_id"]))
        return machine, parts

    def choose_queue_pressure(self, task, scored):
        """Price trusted capacity according to currently queued secure demand."""
        demand = [sum(t[k] for t in self.pending_view.values()
                      if t["high_security"] and t["index"] != task["index"])
                  for k in v2.RESOURCES]
        free = [sum(max(0.0, m[k] - self.used[m["machine_id"]][i])
                    for m in self.machines if m["trusted"])
                for i, k in enumerate(v2.RESOURCES)]
        pressure = [d / (d + f) if d + f > 0 else 0.0 for d, f in zip(demand, free)]
        def quality(item):
            machine, parts = item
            base = sum(self.weights[k] * parts[k] for k in self.weights
                       if k not in ("cabin", "comm", self.disabled))
            opportunity = (sum(pressure[i] * task[k] / machine[k]
                               for i, k in enumerate(v2.RESOURCES) if machine[k] > 0)
                           if machine["trusted"] and not task["high_security"] else 0.0)
            return base + 0.25 * opportunity
        values = {m["machine_id"]: quality((m, p)) for m, p in scored}
        best = min(values.values())
        eligible = [(m, p) for m, p in scored if values[m["machine_id"]] <= best + self.guard_margin + 1e-12]
        machine, parts = min(eligible, key=lambda item: (
            self.comm_cost(task, item[0]), values[item[0]["machine_id"]], item[0]["machine_id"]))
        self.last_decision = dict(guard_signal="queue_pressure+comm_model", guard_applied=True,
                                  guard_min_value=best, guard_threshold=best + self.guard_margin,
                                  guard_selected_value=values[machine["machine_id"]],
                                  guard_candidates_removed=len(scored)-len(eligible),
                                  queue_high_pressure=max(pressure, default=0.0))
        return machine, parts

    def choose_balanced_guard(self, task, scored):
        """Bound load degradation before minimizing modeled communication."""
        def load(machine):
            return sum(self.used[machine["machine_id"]][i] / machine[k]
                       for i, k in enumerate(v2.RESOURCES) if machine[k] > 0)
        values = {m["machine_id"]: load(m) for m, _ in scored}
        best = min(values.values())
        margin = self.guard_margin
        if self.placement_policy == "adaptive_guard":
            demand = [sum(t[k] for t in self.pending_view.values()
                          if t["high_security"] and t["index"] != task["index"])
                      for k in v2.RESOURCES]
            free = [sum(max(0.0, m[k] - self.used[m["machine_id"]][i])
                        for m in self.machines if m["trusted"])
                    for i, k in enumerate(v2.RESOURCES)]
            pressure = max((d / (d + f) if d + f > 0 else 0.0
                            for d, f in zip(demand, free)), default=0.0)
            margin *= 1.0 - pressure
        else:
            pressure = 0.0
        eligible = [(m, p) for m, p in scored if values[m["machine_id"]] <= best + margin + 1e-12]
        machine, parts = min(eligible, key=lambda item: (
            self.comm_cost(task, item[0]), values[item[0]["machine_id"]], item[0]["machine_id"]))
        self.last_decision = dict(guard_signal="adaptive_load+comm_model" if self.placement_policy == "adaptive_guard" else "balanced_load+comm_model", guard_applied=True,
                                  guard_min_value=best, guard_threshold=best + margin,
                                  guard_selected_value=values[machine["machine_id"]],
                                  guard_candidates_removed=len(scored)-len(eligible),
                                  queue_high_pressure=pressure)
        return machine, parts

    def choose_forecast_guard(self, task, scored):
        """Protect historical resource-time risk, then minimize communication."""
        best = min(parts["behavior"] for _, parts in scored)
        threshold = best + self.guard_margin
        eligible = [(m, p) for m, p in scored if p["behavior"] <= threshold + 1e-12]
        machine, parts = min(eligible, key=lambda item: (
            self.comm_cost(task, item[0]), item[1]["behavior"], item[0]["machine_id"]))
        self.last_decision = dict(guard_signal="historical_resource_time+comm_model", guard_applied=True,
                                  guard_min_value=best, guard_threshold=threshold,
                                  guard_selected_value=parts["behavior"],
                                  guard_candidates_removed=len(scored)-len(eligible))
        return machine, parts

    def choose_guarded_cabin(self, task, scored):
        """v2 guarded cabin choice, re-expressed with the v3 weight set.

        The v2 implementation reads the module-level weight table; v3 must use
        its own so that the comm component participates in the ranking when a
        comm weight is configured.
        """
        def projected_load(machine):
            used = self.used[machine["machine_id"]]
            return max((used[i]+task[k])/machine[k]
                       for i, k in enumerate(v2.RESOURCES) if machine[k] > 0)

        def primary_quality(parts):
            return sum(self.weights[k]*parts[k] for k in self.weights
                       if k not in ("cabin", self.disabled))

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
            return (sum(self.weights[k]*parts[k] for k in self.weights if k != self.disabled),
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

    def choose_comm_guard(self, task, scored):
        """Primary-cost protection with the modeled communication cost as the
        second-level objective.

        The structure follows quality_guard, but the tie-break is the modeled
        cross-cabin communication cost of the placement rather than the ad-hoc
        cabin-affinity heuristic, so the strength of the aggregation
        preference follows the stated communication assumptions.  With
        comm_bytes = 0 the modeled cost is flat and the policy degenerates to
        pure primary cost.
        """
        def primary_quality(parts):
            return sum(self.weights[k]*parts[k] for k in self.weights
                       if k not in ("cabin", "comm", self.disabled))

        values = {m["machine_id"]: primary_quality(p) for m, p in scored}
        comm = {m["machine_id"]: self.comm_cost(task, m) for m, p in scored}
        best = min(values.values())
        threshold = best + self.guard_margin
        eligible = [(m, p) for m, p in scored if values[m["machine_id"]] <= threshold+1e-12]
        if not eligible:                      # numerical guard, never expected
            eligible = scored
        def node_key(item):
            machine, parts = item
            return (comm[machine["machine_id"]], values[machine["machine_id"]],
                    machine["machine_id"])
        machine, parts = min(eligible, key=node_key)
        history = self.job_cabins.get(task["job_name"], {})
        preferred = min(history, key=lambda c: (-history[c], c)) if history else None
        reason = "first_job_placement" if preferred is None else "preferred_cabin_selected"
        if preferred is not None and machine["cabin"] != preferred:
            self.cabin_diagnostics["preferred_cabin_fallbacks"] += 1
            reason = ("preferred_cabin_unavailable"
                      if not any(m["cabin"] == preferred for m, _ in scored)
                      else "comm_model_prefers_other_cabin")
            self.cabin_diagnostics[reason] += 1
        self.cabin_diagnostics["guarded_placements"] += 1
        self.cabin_diagnostics["filtered_candidates"] += len(scored)-len(eligible)
        self.last_decision = dict(cabin_decision_reason=reason, preferred_cabin=preferred,
                                  guard_signal="primary_quality+comm_model",
                                  guard_applied=True, guard_min_value=best,
                                  guard_threshold=threshold,
                                  guard_selected_value=values[machine["machine_id"]],
                                  guard_candidates_removed=len(scored)-len(eligible),
                                  comm_model_cost=comm[machine["machine_id"]],
                                  comm_model_min=min(comm.values()))
        return machine, parts

    def start(self, task, machine, parts, now):
        # The job histogram must be read before the placement is recorded:
        # the new instance interacts with the instances already placed.
        if self.comm_bytes > 0 and self.disabled != "cabin":
            cabins = dict(self.job_cabins.get(task["job_name"], {}))
            prior = sum(cabins.values())
            if prior:
                same = cabins.get(machine["cabin"], 0)
                cross = prior - same
                seconds = (cross * self.comm_bytes / self.inter_bps
                           + same * self.comm_bytes / self.intra_bps)
                self.comm_seconds += seconds
                self.comm_pairs += prior
        super().start(task, machine, parts, now)


def evaluate_v3(rows, machines, runtime, comm_bytes=0.0, intra_bps=1e9,
                inter_bps=1e8, comm_enabled=True):
    """v2 metrics plus assumption-labeled communication metrics."""
    metrics = v2.evaluate(rows, machines, runtime)
    scheduled = [r for r in rows if r["status"] == "scheduled"]
    jobs = defaultdict(list)
    for r in scheduled:
        jobs[r["job_name"]].append(r)
    same_pairs = cross_pairs = 0
    barrier_total = 0.0
    job_makespans = []
    for instances in jobs.values():
        cabins = Counter(r["assigned_cabin"] for r in instances)
        count = len(instances)
        total_pairs = count*(count-1)//2
        same_pairs += sum(n*(n-1)//2 for n in cabins.values())
        cross_pairs += total_pairs - sum(n*(n-1)//2 for n in cabins.values())
        tail = 0.0
        if count > 1 and comm_enabled and comm_bytes > 0:
            for i in range(count):
                for j in range(i+1, count):
                    if instances[i]["assigned_cabin"] == instances[j]["assigned_cabin"]:
                        tail = max(tail, comm_bytes/intra_bps)
                    else:
                        tail = max(tail, comm_bytes/inter_bps)
        if comm_enabled and comm_bytes > 0:
            barrier_total += tail
        makespan = max(r["finish_time"] for r in instances) - min(r["release"] for r in instances)
        job_makespans.append(makespan + tail)
    # Pairwise communication work implied by the assignment: every same-job
    # pair exchanges the modeled data volume, at intra- or inter-cabin speed.
    pairwise_total = None
    if comm_enabled and comm_bytes > 0:
        pairwise_total = (same_pairs * comm_bytes / intra_bps
                          + cross_pairs * comm_bytes / inter_bps)
    metrics.update(
        cross_cabin_pairs=cross_pairs,
        same_cabin_pairs=same_pairs,
        comm_model=dict(
            enabled=bool(comm_enabled and comm_bytes > 0),
            bytes_per_pair=comm_bytes,
            intra_cabin_bytes_per_s=intra_bps,
            inter_cabin_bytes_per_s=inter_bps,
            cross_penalty=1.0 - inter_bps/intra_bps,
            assumption="same-job instance pairs interact; barrier-style tail; not an Alibaba field",
        ),
        comm_seconds_total=pairwise_total,
        comm_seconds_barrier_total=barrier_total if comm_enabled else None,
        mean_job_makespan_with_comm=(sum(job_makespans)/len(job_makespans)) if job_makespans else None,
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--machines", required=True)
    parser.add_argument("--training", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", choices=v2.METHODS, default="ccf_full")
    parser.add_argument("--privacy", choices=v2.SCENARIOS, default="medium")
    parser.add_argument("--deadline-factor", type=float, default=1.0)
    parser.add_argument("--max-wait-factor", type=float, default=2.0)
    parser.add_argument("--machine-fraction", type=float, default=1.0)
    parser.add_argument("--arrival-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cabin-policy", choices=CABIN_POLICIES3, default="legacy_mean")
    parser.add_argument("--guard-margin", type=float, default=0.05)
    parser.add_argument("--comm-bytes", type=float, default=0.0,
                        help="Modeled bytes exchanged per same-job instance pair; 0 = zero-communication control")
    parser.add_argument("--intra-bps", type=float, default=1e9,
                        help="Modeled intra-cabin bandwidth in bytes/s")
    parser.add_argument("--inter-bps", type=float, default=1e8,
                        help="Modeled inter-cabin bandwidth in bytes/s")
    parser.add_argument("--comm-weight", type=float, default=COMM_WEIGHT_DEFAULT,
                        help="Weight of the comm component in the placement objective; 0 = v2 objective")
    parser.add_argument("--behavior-model", choices=v2.MODELS, default="median",
                        help="Historical median baseline or typed graph predictor")
    parser.add_argument("--behavior-update", choices=("online", "frozen"), default=None)
    parser.add_argument("--queue-policy", choices=("oracle", "historical"), default="oracle")
    parser.add_argument("--candidate-queue", choices=("deadline", "shortest", "fresh", "fresh_shared", "response_shared", "resource_response_shared", "resource_aging_shared", "scarcity_shared"), default="deadline")
    parser.add_argument("--reserve-scarce", action="store_true")
    parser.add_argument("--reserve-waiting-high", action="store_true")
    parser.add_argument("--placement-policy", choices=("standard", "queue_pressure", "balanced_guard", "adaptive_guard", "forecast_guard"), default="standard")
    parser.add_argument("--behavior-signal", choices=("legacy", "resource_time"), default="legacy")
    args = parser.parse_args()
    if args.intra_bps < args.inter_bps:
        parser.error("intra-bps must be >= inter-bps")
    started = time.perf_counter()
    cpu_started = time.process_time()
    tasks, machines = v2.prepare(args.tasks, args.machines, args.privacy, args.seed,
                                 args.machine_fraction, args.arrival_scale)
    training = v2.load_csv(args.training)
    evaluation_start = min(float(r["trace_release"]) for r in tasks)
    if any(float(t["completed_at"]) >= evaluation_start for t in training):
        raise ValueError("Training must complete before the evaluation window begins")
    replay = ReplayV3(tasks, machines, training, args.method, args.deadline_factor,
                       args.max_wait_factor, args.seed,
                       cabin_policy=args.cabin_policy, guard_margin=args.guard_margin,
                       comm_bytes=args.comm_bytes, intra_bps=args.intra_bps,
                       inter_bps=args.inter_bps, comm_weight=args.comm_weight,
                       behavior_model=args.behavior_model, behavior_update=args.behavior_update,
                       queue_policy=args.queue_policy, reserve_scarce=args.reserve_scarce,
                       behavior_signal=args.behavior_signal, candidate_queue=args.candidate_queue,
                       reserve_waiting_high=args.reserve_waiting_high, placement_policy=args.placement_policy)
    rows = replay.run()
    runtime = time.perf_counter()-started
    metrics = evaluate_v3(rows, machines, runtime, comm_bytes=args.comm_bytes,
                          intra_bps=args.intra_bps, inter_bps=args.inter_bps)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    metrics.update(cpu_seconds=time.process_time()-cpu_started,
                   peak_rss_bytes=int(usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)),
                   memory_scope="whole worker process peak RSS including imports; not an incremental allocation",
                   version=VERSION, method=args.method, privacy_scenario=args.privacy,
                   deadline_factor=args.deadline_factor, label_seed=args.seed,
                   max_wait_factor=args.max_wait_factor, machine_fraction=args.machine_fraction,
                   arrival_scale=args.arrival_scale, machine_count=len(machines),
                   trusted_gpu_nodes=sum(m["trusted"] for m in machines if m["gpu"] > 0),
                   gpu_nodes=sum(m["gpu"] > 0 for m in machines),
                   placement_attempts=replay.attempts, objective_weights=dict(replay.weights),
                   comm_weight=args.comm_weight,
                   behavior_model=args.behavior_model, behavior_update=replay.behavior_update,
                   behavior_model_diagnostics=(replay.behavior_predictor.diagnostics()
                                               if replay.behavior_predictor else {"model": "historical_median"}),
                   cabin_policy=args.cabin_policy, guard_margin=args.guard_margin,
                   cabin_diagnostics=dict(replay.cabin_diagnostics),
                   security_labels_are_synthetic_scenarios=True,
                   service_time_model="observed trace duration, invariant across placement",
                   deadline_below_service_time=args.deadline_factor < 1,
                   queue_policy=args.queue_policy, reserve_scarce=args.reserve_scarce,
                   candidate_queue=args.candidate_queue,
                   reserve_waiting_high=args.reserve_waiting_high,
                   placement_policy=args.placement_policy,
                   behavior_signal=args.behavior_signal,
                   queue_discipline=({"shortest": "historical shortest estimated duration",
                                      "fresh": "new arrivals before waiting tasks",
                                      "fresh_shared": "new arrivals before waiting tasks",
                                      "response_shared": "highest historical response ratio first",
                                      "resource_response_shared": "historical resource-time weighted response ratio",
                                      "resource_aging_shared": "historical resource-time response with expiry aging",
                                      "scarcity_shared": "fewest feasible nodes first with historical waiting priority"}.get(args.candidate_queue,
                                      "budget deadline order") + " with backfill; expiry admission inclusive"
                                     if args.method == "ccf_full" or args.candidate_queue in ("fresh_shared", "response_shared", "resource_response_shared", "resource_aging_shared", "scarcity_shared") else
                                     "budget deadline order with backfill; expiry admission inclusive"),
                   sla_deadline_basis="release + factor * observed duration; evaluation oracle only in historical queue mode",
                   capacity_state="empty at each evaluation window; no original background load")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    v2.write_csv(output/"assignments.csv", rows)
    v2.atomic_json(output/"metrics.json", metrics)
    print(json.dumps(metrics, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
