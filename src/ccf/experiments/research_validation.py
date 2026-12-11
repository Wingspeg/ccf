#!/usr/bin/env python3
"""Run a frozen development suite or a clearly labeled synthetic acceptance suite.

Never converts a consumed holdout or a synthetic fixture into independent evidence.
All output directories are new. At most two nice workers are used by default.
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, WORKSPACE_ROOT, module_path_for

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from ccf.models.behavior_models import MODELS
from ccf.scheduling.ccf_replay_v2 import atomic_json, write_csv
from ccf.models.evaluate_behavior_models import load, validate_windows
from ccf.core.experiment_protocol import code_hashes, digest, environment, source_context
from ccf.experiments.run_paper_v2_fast import stats

CODE = PROJECT_ROOT
ROOT = WORKSPACE_ROOT
METHODS = ('ccf_full', 'no_behavior', 'no_cabin', 'first_fit', 'greedy_load', 'random')
CONTROLS = {
    'zero': dict(comm_bytes=0, intra_bps=1e9, inter_bps=1e8),
    'modeled': dict(comm_bytes=1073741824, intra_bps=1e9, inter_bps=1e8),
    'equal_bandwidth': dict(comm_bytes=1073741824, intra_bps=1e9, inter_bps=1e9),
}
PAIRED_METRICS = ('sla_failure_rate', 'schedule_success_rate', 'rejected_tasks',
                  'mean_flow_time', 'mean_wait_time', 'comm_seconds_total',
                  'elapsed_seconds', 'cpu_seconds', 'peak_rss_bytes', 'placement_attempts')


def synthetic_inputs(directory, windows=3, tasks=96, machines=8):
    """A deterministic fixture with causal labels and held-out synthetic windows."""
    directory.mkdir(parents=True, exist_ok=False)
    def row(i, prefix, origin):
        workload = i % 3
        release = origin + i * 3 if prefix == 'history' else origin + i // 4 * .2
        duration = (2, 5, 10)[workload] + (i % 5) * .2
        return dict(worker_name=f'{prefix}-{i}', job_name=f'{prefix}-job-{i//3}',
                    task_name=('worker', 'tensorflow')[i % 2], workload=f'w{workload}',
                    gpu_type='original-host-must-be-ignored', cpu=1 + i % 2,
                    memory=2 + i % 3, gpu=.25 * (1 + i % 2), duration=duration,
                    release=release, trace_release=release, completed_at=release+duration)
    history = [row(i, 'history', -1000) for i in range(120)]
    write_csv(directory/'training.csv', history)
    specs = [dict(machine_id=f'm{i:02d}', cpu=4, memory=16, gpu=1,
                  gpu_type='synthetic', cabin=f'c{i % 2}') for i in range(machines)]
    write_csv(directory/'machines.csv', specs)
    manifest = dict(version='synthetic-acceptance-v1', role='synthetic',
                    training_rows=len(history), machines=machines, training_cutoff=0,
                    warning='Software acceptance only; never independent or paper evidence', windows=[])
    for w in range(windows):
        origin = 1000 + w*1000
        rows = [row(i, f'window-{w}', origin) for i in range(tasks)]
        for task in rows:
            task['release'] -= origin
        name = f'window_{w:02d}'
        write_csv(directory/f'{name}.csv', rows)
        manifest['windows'].append(dict(name=name, file=f'{name}.csv', rows=tasks,
                                       trace_origin=origin, release_span_s=max(r['release'] for r in rows)))
    atomic_json(directory/'manifest.json', manifest)
    return directory


def run(command, logfile):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open('w') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
    if result.returncode:
        raise RuntimeError(f'command failed ({result.returncode}); inspect {logfile}')


def matrix_command(inputs, output, model, control, workers, methods, require_clean,
                   machine_fraction=1.0, arrival_scale=1.0):
    setting = CONTROLS[control]
    command = [sys.executable, str(module_path_for('run_paper_v3.py')), '--inputs', str(inputs),
               '--output-dir', str(output), '--workers', str(workers), '--methods', *methods,
               '--behavior-model', model, '--behavior-update', 'frozen',
               '--privacy', 'high', '--factors', '1', '--cabin-policy', 'comm_guard',
               '--machine-fraction', str(machine_fraction), '--arrival-scale', str(arrival_scale),
               '--guard-margin', '.01', '--seed', '0', '--comm-weights', '0']
    for name, value in setting.items():
        command += ['--'+name.replace('_', '-'), str(value)]
    if require_clean:
        command += ['--require-clean']
    return command


def collect_metrics(directory, model, control):
    return [dict(model=model, control=control, window=p.relative_to(directory).parts[0],
                 metrics=json.loads(p.read_text())) for p in sorted(directory.rglob('metrics.json'))]


def pair_models(records):
    index = {(r['control'], r['window'], r['model'], r['metrics']['method']): r['metrics'] for r in records}
    groups = {}
    for row in records:
        if row['metrics']['method'] != 'ccf_full':
            continue
        key = (row['control'], row['model'])
        base = index.get((row['control'], row['window'], 'median', 'ccf_full'))
        if base:
            groups.setdefault(key, []).append((row['metrics'], base))
    return [dict(control=c, model=m,
                 metrics={metric: stats([a[metric]-b[metric] for a, b in pairs
                                        if a.get(metric) is not None and b.get(metric) is not None])
                          for metric in PAIRED_METRICS})
            for (c, m), pairs in sorted(groups.items())]


def check_controls(records, matrices):
    """Equal bandwidth must remove the communication placement preference."""
    failures = []
    index = {(r['control'], r['model'], r['window'], r['metrics']['method']): r for r in records}
    decisions = ('worker_name', 'status', 'assigned_machine', 'start_time', 'finish_time', 'reason')
    for key, zero in index.items():
        control, model, window, method = key
        if control != 'zero':
            continue
        equal = index.get(('equal_bandwidth', model, window, method))
        if not equal:
            continue
        # Locate by method under each immutable matrix, not by historical paths.
        a = next((matrices/('zero_'+model)/window).rglob(f'{method}/assignments.csv'))
        b = next((matrices/('equal_bandwidth_'+model)/window).rglob(f'{method}/assignments.csv'))
        left, right = load(a), load(b)
        if [[r.get(k, '') for k in decisions] for r in left] != [[r.get(k, '') for k in decisions] for r in right]:
            failures.append(f'{model}/{window}/{method}: equal bandwidth changed placement vs zero control')
    return failures


def benchmark(inputs, output, repeats, models, require_clean, machine_fraction=1.0, arrival_scale=1.0):
    manifest = json.loads((inputs/'manifest.json').read_text())
    source_tasks = load(inputs/manifest['windows'][0]['file'])
    source_machines = load(inputs/'machines.csv')
    training = load(inputs/'training.csv')
    task_sizes = sorted({min(n, len(source_tasks)) for n in (24, 48, 96)})
    machine_sizes = sorted({min(n, len(source_machines)) for n in (2, 4, 8)})
    rows = []
    for tasks in task_sizes:
        for machines in machine_sizes:
            subset = output/'inputs'/f't{tasks}_m{machines}'
            subset.mkdir(parents=True)
            write_csv(subset/'training.csv', training)
            write_csv(subset/'machines.csv', source_machines[:machines])
            write_csv(subset/'window_00.csv', source_tasks[:tasks])
            atomic_json(subset/'manifest.json', dict(version='benchmark-subset-v1',
                        role='development_benchmark', source_manifest_sha256=digest(inputs/'manifest.json'),
                        windows=[dict(name='window_00', file='window_00.csv', rows=tasks)]))
            for model in models:
                for repeat in range(repeats):
                    result = output/'runs'/f't{tasks}_m{machines}_{model}_r{repeat}'
                    run(matrix_command(subset, result, model, 'modeled', 1, ['ccf_full'], require_clean,
                                        machine_fraction, arrival_scale),
                        output/'logs'/f't{tasks}_m{machines}_{model}_r{repeat}.log')
                    metrics = next(result.rglob('metrics.json'))
                    row = json.loads(metrics.read_text())
                    rows.append(dict(tasks=tasks, machines=machines, model=model, repeat=repeat,
                                     **{k: row[k] for k in ('elapsed_seconds', 'cpu_seconds', 'peak_rss_bytes', 'placement_attempts')}))
    write_csv(output/'samples.csv', rows)
    summary = []
    for tasks in task_sizes:
        for machines in machine_sizes:
            for model in models:
                samples = [r for r in rows if (r['tasks'], r['machines'], r['model']) == (tasks, machines, model)]
                summary.append(dict(tasks=tasks, machines=machines, model=model,
                               measurements={k: stats([r[k] for r in samples]) for k in
                                             ('elapsed_seconds', 'cpu_seconds', 'peak_rss_bytes', 'placement_attempts')}))
    atomic_json(output/'summary.json', dict(repeats=repeats, samples=len(rows), summary=summary,
                scope='current replay subprocess; wall/cpu include input and fit; RSS includes imports; repeated timings are not independent outcome samples'))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--inputs', type=Path)
    source.add_argument('--synthetic', action='store_true')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--models', choices=MODELS, nargs='+', default=list(MODELS))
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--benchmark-repeats', type=int, default=3)
    parser.add_argument('--time-fractions', type=float, nargs='+', default=[0.6, 0.7, 0.8],
                        help='chronological behavior split fractions')
    parser.add_argument('--machine-fraction', type=float, default=1.0,
                        help='fraction of the stable machine subset available to each replay')
    parser.add_argument('--arrival-scale', type=float, default=1.0,
                        help='multiply task release offsets to create controlled arrival pressure')
    parser.add_argument('--skip-benchmark', action='store_true')
    parser.add_argument('--allow-dirty', action='store_true', help='diagnostics only; default requires frozen clean source')
    args = parser.parse_args()
    if args.workers < 1 or args.benchmark_repeats < 1:
        parser.error('workers and benchmark repeats must be positive')
    if not 0 < args.machine_fraction <= 1 or args.arrival_scale <= 0:
        parser.error('machine-fraction must be in (0,1] and arrival-scale must be positive')
    if 'median' not in args.models or 'gnn' not in args.models or len(set(args.models)) != len(args.models):
        parser.error('select unique models including median and gnn for paired comparison')
    source_before, hashes_before = source_context(ROOT), code_hashes(CODE)
    if not args.allow_dirty and not source_before['clean']:
        parser.error('freeze source in a commit and use a clean worktree before running')
    output = args.output_dir.resolve()
    if output.exists():
        parser.error('output directory must not exist')
    if args.inputs:
        inputs = args.inputs.resolve()
        manifest = json.loads((inputs/'manifest.json').read_text())
        if manifest.get('role') in ('reserved_final_holdout', 'consumed_holdout', 'independent_final'):
            parser.error('this is a development suite; this runner does not consume reserved/consumed/independent holdouts')
        windows = [(w['name'], load(inputs/w['file'])) for w in manifest['windows']]
        validate_windows(load(inputs/'training.csv'), windows)
    output.mkdir(parents=True)
    inputs = synthetic_inputs(output/'inputs') if args.synthetic else inputs
    manifest = json.loads((inputs/'manifest.json').read_text())
    input_files = ['manifest.json', 'machines.csv', 'training.csv'] + [w['file'] for w in manifest['windows']]
    input_hashes = {name: digest(inputs/name) for name in input_files}
    protocol = dict(version='development-validation-v1', source=source_before, code_hashes=hashes_before,
                    environment=environment(), input_hashes=input_hashes,
                    kind='synthetic_acceptance_only' if args.synthetic else 'real_development_only',
                    controls=CONTROLS, models=args.models, methods=METHODS, workers=args.workers,
                    behavior_update='frozen', seed=0, deadline_factor=1, privacy='high',
                    cabin_policy='comm_guard', guard_margin=.01, comm_weight=0,
                    benchmark_repeats=args.benchmark_repeats, time_fractions=args.time_fractions,
                    machine_fraction=args.machine_fraction, arrival_scale=args.arrival_scale,
                    skip_benchmark=args.skip_benchmark,
                    command=[sys.executable, *sys.argv], cwd=os.getcwd())
    atomic_json(output/'frozen_protocol.json', protocol)
    (output/'requirements-frozen.txt').write_text(''.join(
        f'{name}=={version}\n' for name, version in sorted(protocol['environment']['packages'].items())))
    print(f'FROZEN {protocol["kind"]}; source={source_before["commit"]}; clean={source_before["clean"]}', flush=True)
    run([sys.executable, str(module_path_for('evaluate_behavior_time_split.py')), '--training', str(inputs/'training.csv'),
         '--output', str(output/'time_split.json'), '--models', *args.models,
         '--fractions', *[str(f) for f in args.time_fractions]], output/'logs/time_split.log')
    run([sys.executable, str(module_path_for('evaluate_behavior_models.py')), '--inputs', str(inputs),
         '--output', str(output/'behavior_models.json'), '--models', *args.models], output/'logs/behavior_models.log')
    records = []
    matrices = output/'matrices'
    for control in CONTROLS:
        for model in args.models:
            directory = matrices/f'{control}_{model}'
            run(matrix_command(inputs, directory, model, control, args.workers, METHODS,
                                not args.allow_dirty, args.machine_fraction, args.arrival_scale),
                output/'logs'/f'{control}_{model}.log')
            records.extend(collect_metrics(directory, model, control))
            print(f'VERIFIED {control}/{model}: {len(records)} cumulative cases', flush=True)
    failures = check_controls(records, matrices)
    if failures:
        atomic_json(output/'control_failures.json', failures)
        raise RuntimeError('zero/equal bandwidth regression failed')
    atomic_json(output/'paired_model_deltas.json', dict(delta_direction='model minus frozen median, paired by window',
                comparisons=pair_models(records), note='descriptive intervals; synthetic results are software evidence only'))
    atomic_json(output/'case_metrics.json', records)
    benchmark_cases = 0 if args.skip_benchmark else benchmark(inputs, output/'benchmark', args.benchmark_repeats,
                                                             ('median', 'gnn'), not args.allow_dirty,
                                                             args.machine_fraction, args.arrival_scale)
    if source_context(ROOT) != source_before or code_hashes(CODE) != hashes_before:
        raise RuntimeError('source changed during suite; no acceptance marker written')
    if any(digest(inputs/name) != expected for name, expected in input_hashes.items()):
        raise RuntimeError('inputs changed during suite; no acceptance marker written')
    report = dict(status='passed', kind=protocol['kind'], matrix_cases=len(records), benchmark_cases=benchmark_cases,
                  control_failures=failures, source=source_before,
                  independent_final_confirmation='not_performed',
                  reason='requires restored real assets, complete consumed-interval registry and genuinely unused data',
                  paper_conclusion='none; synthetic acceptance or development diagnostics cannot establish final superiority')
    atomic_json(output/'acceptance.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
