"""Diagnose window-07 rejection gap: avoidable vs capacity-bound rejections.

For each rejected task (reason=wait_limit), reconstruct machine occupancy at
t = release + 300 from the accepted placements of the SAME run, and ask whether
any feasible machine (type + trust + capacity) had room at that instant.
Avoidable = yes: the run declined/failed to use free feasible capacity.
"""
import csv, sys, bisect, math
from collections import defaultdict

sys.path.insert(0, "src")
from ccf.scheduling.ccf_replay_v2 import rank_key

WAIT = 300.0
ROOT = "/home/leosue/ccf-paper-v2"


def full_trust(cap):
    trust = {}
    for gpu in (False, True):
        group = sorted((m for m in cap if (cap[m][2] > 0) == gpu),
                       key=lambda m: rank_key(0, "trust", m))
        for i, m in enumerate(group):
            trust[m] = i < math.floor(len(group) * 0.25 + 0.5)
    return trust


def load_machines(win):
    cap, mtype = {}, {}
    with open(f"{ROOT}/data/window_{win}_only/machines.csv") as f:
        for r in csv.DictReader(f):
            m = r["machine_id"]
            cap[m] = (float(r["cpu"]), float(r["memory"]), float(r["gpu"]))
            mtype[m] = r["gpu_type"]
    return cap, mtype


def analyze(win, method):
    cap, mtype = load_machines(win)
    if win == "00":
        path = f"{ROOT}/results/parallel_window00/{method}/{method}/assignments.csv"
    else:
        path = f"{ROOT}/results/multi_window/window_{win}/{method}/assignments.csv"
    trust = full_trust(cap)
    mismatch = 0
    intervals = defaultdict(list)
    rejected = []
    deltas = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["status"] == "scheduled":
                m = r["assigned_machine"]
                if trust[m] != (r["trusted"] in ("1", "True", "true")):
                    mismatch += 1
                intervals[m].append((float(r["start_time"]), float(r["finish_time"]),
                                     float(r["effective_cpu"]), float(r["effective_memory"]),
                                     float(r["effective_gpu"])))
                if r["high_security"] in ("1", "True", "true"):
                    deltas.append((float(r["effective_cpu"]) - float(r["cpu"]),
                                   float(r["effective_memory"]) - float(r["memory"]),
                                   float(r["effective_gpu"]) - float(r["gpu"])))
            elif r["status"] == "rejected":
                rejected.append(r)
    deltas.sort()
    dmid = deltas[len(deltas) // 2] if deltas else (0.0, 0.0, 0.0)
    # per-machine occupancy timeline: events -> prefix sums per dimension
    timeline = {}
    for m, iv in intervals.items():
        ev = []
        for s, e, c, mem, g in iv:
            ev.append((s, c, mem, g))
            ev.append((e, -c, -mem, -g))
        ev.sort(key=lambda x: x[0])
        ts, pc, pm, pg = [], [], [], []
        c = mem = g = 0.0
        for t, dc, dm, dg in ev:
            c += dc; mem += dm; g += dg
            ts.append(t); pc.append(c); pm.append(mem); pg.append(g)
        timeline[m] = (ts, pc, pm, pg)
    machines_by_type = defaultdict(list)
    for m, t in mtype.items():
        machines_by_type[t].append(m)
    all_machines = list(cap)

    def occ(m, t):
        ts, pc, pm, pg = timeline.get(m, ([], [], [], []))
        i = bisect.bisect_right(ts, t) - 1
        if i < 0:
            return 0.0, 0.0, 0.0
        return pc[i], pm[i], pg[i]

    stats = defaultdict(int)
    for r in rejected:
        stats["rejected"] += 1
        if r["reason"] != "wait_limit":
            stats["other_reason"] += 1
            continue
        t = float(r["release"]) + WAIT
        sens = r["high_security"] in ("1", "True", "true")
        req = r["requested_gpu_type"]
        pinned = bool(req)
        cand = machines_by_type.get(req, []) if pinned else all_machines
        dc, dm, dg = (float(r["cpu"]), float(r["memory"]), float(r["gpu"]))
        if sens:
            dc += dmid[0]; dm += dmid[1]; dg += dmid[2]
        unknown = 0
        avoidable = False
        maxfree = 0.0
        sumfree = 0.0
        for m in cand:
            if sens and not trust[m]:
                continue
            c, mem, g = occ(m, t)
            cc, cm, cg = cap[m]
            if c + dc <= cc and mem + dm <= cm and g + dg <= cg:
                avoidable = True
            if c + dc <= cc and mem + dm <= cm:
                fg = cg - g
                sumfree += fg
                if fg > maxfree:
                    maxfree = fg
        key = "pinned" if pinned else "unpinned"
        stats["avoidable_" + key] += avoidable
        stats["n_" + key] += 1
        if not avoidable:
            if sumfree >= dg > maxfree:
                stats["frag_" + key] += 1
            elif sumfree < dg:
                stats["capbound_" + key] += 1
        if sens:
            stats["avoidable_sens_" + key] += avoidable
            stats["n_sens_" + key] += 1
            if not avoidable:
                if sumfree >= dg > maxfree:
                    stats["frag_sens_" + key] += 1
                elif sumfree < dg:
                    stats["capbound_sens_" + key] += 1
        stats["unknown_trust_skip"] += unknown
    stats["trust_mismatch"] = mismatch
    stats["idle_machines"] = len(cap) - len(intervals)
    stats["idle_trusted"] = sum(1 for m in cap if m not in intervals and trust[m])
    return stats


for win in ("00", "07"):
    for method in ("ours", "secure_first_fit"):
        s = analyze(win, method)
        print(win, method, dict(s))