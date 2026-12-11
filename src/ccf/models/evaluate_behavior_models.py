#!/usr/bin/env python3
"""Evaluate frozen duration models with identical rows and strict time provenance."""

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
from ccf.models.behavior_evaluation import evaluate_suite, score
from ccf.core.experiment_protocol import code_hashes, digest, environment, source_context


def load(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def validate_windows(training, windows):
    try:
        ends = [float(r['completed_at']) for r in training]
        if not ends or not all(math.isfinite(v) for v in ends):
            raise ValueError('training completed_at must be finite and nonempty')
        seen = {r['worker_name'] for r in training}
        for _, rows in windows:
            if not rows:
                raise ValueError('evaluation window is empty')
            arrivals = [float(r['trace_release']) for r in rows]
            if not all(math.isfinite(v) for v in arrivals) or max(ends) >= min(arrivals):
                raise ValueError('all training must complete strictly before evaluation arrivals')
            for row in rows:
                worker = row['worker_name']
                if worker in seen:
                    raise ValueError('duplicate task identity across training/evaluation windows')
                seen.add(worker)
    except KeyError as error:
        raise ValueError('completed_at, trace_release and worker_name provenance is required') from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    args = parser.parse_args()
    training = load(args.inputs / 'training.csv')
    manifest_file = args.inputs / 'manifest.json'
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else None
    paths = ([args.inputs / w['file'] for w in manifest['windows']] if manifest
             else sorted(args.inputs.glob('window_*.csv')))
    windows = [(p.stem, load(p)) for p in paths]
    try:
        validate_windows(training, windows)
        report = evaluate_suite(training, windows, args.models)
    except ValueError as error:
        parser.error(str(error))
    code = PROJECT_ROOT
    primary = report['models'].get('gnn', next(iter(report['models'].values())))
    payload = dict(training_rows=len(training), model=primary['diagnostics'],
                   windows=primary['windows'], **report,
                   input_hashes={p.name: digest(p) for p in [args.inputs/'training.csv', *paths,
                                                              *([manifest_file] if manifest else [])]},
                   code_hashes=code_hashes(code), source=source_context(WORKSPACE_ROOT),
                   environment=environment(),
                   protocol='training.csv only; frozen models; strict completed_at < absolute trace_release; durations are labels only')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
