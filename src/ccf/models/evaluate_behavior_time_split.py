#!/usr/bin/env python3
"""Chronological training-only validation for the behavior predictor."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, WORKSPACE_ROOT

import argparse
import csv
import json
import math
from pathlib import Path

from ccf.models.behavior_models import MODELS
from ccf.models.behavior_evaluation import evaluate_suite
from ccf.core.experiment_protocol import code_hashes, digest, environment, source_context


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def temporal_split(rows, fraction):
    """Use one absolute cutoff; never split equal timestamps across the boundary."""
    if not 0 < fraction < 1:
        raise ValueError("fractions must lie strictly between 0 and 1")
    if len(rows) < 2:
        raise ValueError("at least two records are required")
    for row in rows:
        try:
            arrival, end = float(row["release"]), float(row["completed_at"])
            duration = float(row["duration"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("release, completed_at and duration must be numeric absolute times/label") from error
        if not all(math.isfinite(v) for v in (arrival, end, duration)) or end < arrival or duration <= 0:
            raise ValueError("non-finite times, completion before arrival, or non-positive duration")
    ordered = sorted(rows, key=lambda r: (float(r["completed_at"]), r.get("worker_name", "")))
    cut = max(1, min(len(rows)-1, int(len(rows)*fraction)))
    cutoff = float(ordered[cut]["completed_at"])
    train = [r for r in ordered if float(r["completed_at"]) < cutoff]
    test = sorted((r for r in ordered if float(r["release"]) > cutoff),
                  key=lambda r: (float(r["release"]), r.get("worker_name", "")))
    if not train or not test:
        raise ValueError("time cutoff leaves an empty train/test partition; choose another fraction or more data")
    metadata = dict(cutoff=cutoff, train_rows=len(train), test_rows=len(test),
                    excluded_rows=len(rows)-len(train)-len(test),
                    train_end=max(float(r["completed_at"]) for r in train),
                    test_start=min(float(r["release"]) for r in test))
    return train, test, metadata


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--training", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.6, 0.7, 0.8])
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = ap.parse_args()
    rows = load(args.training)
    reports = []
    for fraction in args.fractions:
        try:
            train, test, metadata = temporal_split(rows, fraction)
        except ValueError as error:
            ap.error(str(error))
        suite = evaluate_suite(train, [("time_split", test)], args.models)
        reports.append(dict(fraction=fraction, **metadata, **suite))
    payload = {
        "training_file": str(args.training), "total_rows": len(rows),
        "sort_key": "training completed_at; test absolute release; worker_name tie-break",
        "protocol": "strict train completed_at < cutoff < test release; boundary/overlap excluded; test durations are labels only",
        "reports": reports,
        "input_sha256": digest(args.training),
        "code_hashes": code_hashes(PROJECT_ROOT),
        "source": source_context(WORKSPACE_ROOT),
        "environment": environment(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
