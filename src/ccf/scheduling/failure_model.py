"""Pre-registered machine-outage schedule shared by every scheduler.

The schedule is a pure function of the machine set, the evaluation horizon and
a four-field specification. Nothing here reads scheduler state, so every method
that is compared under failure injection sees the same machines go down at the
same instants, which is what makes the comparison fair.

`FusedReplay` carries its own copy of this construction for historical reasons;
`tests/test_failure_model.py` pins the two to the same output.
"""

from __future__ import annotations

import hashlib
import math

REQUIRED_KEYS = ("seed", "fraction", "start", "end")


def validate_spec(spec):
    """Return the validated (seed, fraction, start, end) of a failure spec."""
    for key in REQUIRED_KEYS:
        if key not in spec:
            raise ValueError(f"failure spec requires {key}")
    seed, fraction = spec["seed"], spec["fraction"]
    start, end = spec["start"], spec["end"]
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("failure seed must be an integer")
    if not 0 < fraction <= 1 or not 0 <= start < end <= 1:
        raise ValueError("invalid failure fraction or interval")
    return seed, fraction, start, end


def build_failure_schedule(machine_ids, start_time, horizon_end, spec):
    """Return (events, outages) for one specification.

    `events` is a time-ordered list of (time, kind, machine_id) with kind in
    {"down", "up"}; `outages` is the matching list of (machine_id, down, up).
    The failing machines are ranked in a dedicated seed namespace that is
    independent of the security/trust label draws.
    """
    seed, fraction, start, end = validate_spec(spec)
    t_down = start_time + start * (horizon_end - start_time)
    t_up = start_time + end * (horizon_end - start_time)
    ranked = sorted(machine_ids,
                    key=lambda mid: hashlib.sha256(f"{seed}/failure/{mid}".encode()).digest())
    count = max(1, math.floor(len(ranked) * fraction + 0.5))
    events, outages = [], []
    for mid in ranked[:count]:
        events.append((t_down, "down", mid))
        events.append((t_up, "up", mid))
        outages.append((mid, t_down, t_up))
    events.sort(key=lambda event: (event[0], event[1], event[2]))
    return events, outages


class FailurePlan:
    """Mutable cursor over a pre-registered outage schedule.

    The owner drives it: it asks for the next transition time so that the
    event loop never steps over an outage, calls `crash_due` at the top of
    every step, skips machines in `down` when choosing a placement, and
    records every aborted placement with `record_abort`.
    """

    def __init__(self, machine_ids, start_time, horizon_end, spec):
        self.events, self.outages = build_failure_schedule(
            machine_ids, start_time, horizon_end, spec)
        self.cursor = 0
        self.down = set()
        self.ledger = []
        self._sequence = 0

    def next_time(self):
        if self.cursor < len(self.events):
            return self.events[self.cursor][0]
        return None

    def next_sequence(self):
        """Global placement sequence number, one per placement attempt."""
        self._sequence += 1
        return self._sequence

    def crash_due(self, now):
        """Apply every transition due at or before `now`; return crashed ids."""
        crashed = []
        while self.cursor < len(self.events) and self.events[self.cursor][0] <= now:
            _, kind, mid = self.events[self.cursor]
            self.cursor += 1
            if kind == "up":
                self.down.discard(mid)
            else:
                self.down.add(mid)
                crashed.append(mid)
        return crashed

    def record_abort(self, task_id, machine_id, start_time, crash_time, demand, sequence):
        self.ledger.append(dict(task_id=task_id, machine_id=machine_id,
                                start_time=start_time, crash_time=crash_time,
                                placement_seq=sequence,
                                demand=[float(x) for x in demand]))
