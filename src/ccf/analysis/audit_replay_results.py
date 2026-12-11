#!/usr/bin/env python3
"""Independently audit assignments, resource intervals and reported outcome metrics.

Reads immutable results and writes a new audit directory. Does not call the
replay evaluator or change completion stamps, protocols or historical outputs.
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from ccf.scheduling.ccf_replay_v2 import prepare
from ccf.core.experiment_protocol import digest, valid_completion

RESOURCES = ('cpu', 'memory', 'gpu')


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def audit_case(rows, tasks, machines, metrics, queue_estimates=None):
    errors = []
    def check(condition, message):
        if not condition:
            errors.append(message)
    def close(a, b):
        return math.isfinite(float(a)) and math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-7)
    expected = {t['worker_name']: t for t in tasks}
    specs = {m['machine_id']: m for m in machines}
    check(len(rows) == len(tasks) and len({r['worker_name'] for r in rows}) == len(tasks), 'task count/identity uniqueness')
    check({r['worker_name'] for r in rows} == set(expected), 'input/output identity set')
    events = defaultdict(list)
    scheduled, rejected = [], []
    for row in rows:
        worker = row['worker_name']
        task = expected.get(worker)
        if task is None:
            continue
        for field in (*RESOURCES, 'duration', 'release', 'trace_release'):
            if field in task:
                check(close(row[field], task[field]), f'{worker}: input {field} changed')
        for field in ('job_name', 'workload', 'task_name'):
            check(row[field] == task[field], f'{worker}: input {field} changed')
        high = row['high_security'] == 'True'
        check(high == task['high_security'], f'{worker}: security label changed')
        release, duration = float(row['release']), float(row['duration'])
        deadline = release + metrics['deadline_factor'] * duration
        queue_duration = duration
        if metrics.get('queue_policy') == 'historical':
            if queue_estimates is None:
                raise ValueError('historical queue auditing requires training medians')
            queue_duration = queue_estimates.get(task.get('workload') or 'unknown', queue_estimates[None])
            check(close(row['queue_duration'], queue_duration), f'{worker}: queue budget differs from training')
        expiry = release + metrics['max_wait_factor'] * queue_duration
        check(close(row['deadline'], deadline), f'{worker}: deadline mismatch')
        if row['status'] == 'scheduled':
            scheduled.append(row)
            machine = specs.get(row['assigned_machine'])
            if machine is None:
                errors.append(f'{worker}: unknown machine')
                continue
            check(row['assigned_cabin'] == machine['cabin'], f'{worker}: cabin mismatch')
            check((row['trusted'] == 'True') == machine['trusted'], f'{worker}: trust label mismatch')
            check(not high or machine['trusted'] or metrics['method'] == 'no_privacy', f'{worker}: privacy violation')
            start, finish = float(row['start_time']), float(row['finish_time'])
            check(start >= release-1e-7 and start <= expiry+1e-7, f'{worker}: admission outside allowed interval')
            check(close(finish-start, duration), f'{worker}: service duration mismatch')
            demand = [float(row[k]) for k in RESOURCES]
            events[row['assigned_machine']].append((start, 1, demand))
            events[row['assigned_machine']].append((finish, 0, [-v for v in demand]))
        elif row['status'] == 'rejected':
            rejected.append(row)
            decision = float(row['decision_time'])
            if row['reason'] == 'queue_timeout':
                check(close(decision, expiry), f'{worker}: timeout boundary mismatch')
            else:
                check(close(decision, release), f'{worker}: static rejection delayed')
        else:
            errors.append(f'{worker}: invalid status')
    for mid, history in events.items():
        used = [0., 0., 0.]
        for timestamp, _, delta in sorted(history, key=lambda e: (e[0], e[1])):
            used = [a+b for a, b in zip(used, delta)]
            check(all(-1e-7 <= value <= specs[mid][key]+1e-7 for key, value in zip(RESOURCES, used)),
                  f'{mid}@{timestamp}: interval capacity violated')
        check(all(abs(v) < 1e-7 for v in used), f'{mid}: resources not released')
    n, s = len(rows), len(scheduled)
    mean = lambda values: statistics.mean(values) if values else None
    late = sum(float(r['finish_time']) > float(r['deadline'])+1e-8 for r in scheduled)
    high = [r for r in scheduled if r['high_security'] == 'True']
    violations = sum(r['trusted'] != 'True' for r in high)
    calculated = dict(requested_tasks=n, scheduled_tasks=s, rejected_tasks=len(rejected),
                      schedule_success_rate=s/n, sla_failure_rate=(len(rejected)+late)/n,
                      deadline_violation_rate=late/s if s else None,
                      on_time_success_rate=(s-late)/n, privacy_violations=violations,
                      privacy_violation_rate=violations/s if s else None,
                      high_security_violation_rate=violations/len(high) if high else None,
                      mean_flow_time=mean([float(r['finish_time'])-float(r['release']) for r in scheduled]),
                      mean_wait_time=mean([float(r['start_time'])-float(r['release']) for r in scheduled]),
                      mean_canonical_objective=mean([float(r['canonical_objective_total']) for r in scheduled]))
    horizon = max(float(r['finish_time'] if r['status']=='scheduled' else r['decision_time']) for r in rows) - min(float(r['release']) for r in rows)
    for resource in RESOURCES:
        denominator = sum(m[resource] for m in machines) * horizon
        calculated[resource+'_utilization'] = sum(float(r[resource])*float(r['duration']) for r in scheduled)/denominator if denominator else None
    jobs = defaultdict(list)
    for row in scheduled:
        jobs[row['job_name']].append(row)
    same, cross, comm, barrier = 0, 0, 0., 0.
    makespans = []
    config = metrics['comm_model']
    for instances in jobs.values():
        costs = []
        for a, b in itertools.combinations(instances, 2):
            local = a['assigned_cabin'] == b['assigned_cabin']
            same += local
            cross += not local
            if config['enabled']:
                costs.append(config['bytes_per_pair']/config['intra_cabin_bytes_per_s' if local else 'inter_cabin_bytes_per_s'])
        tail = max(costs, default=0.)
        comm += sum(costs)
        barrier += tail
        makespans.append(max(float(r['finish_time']) for r in instances)-min(float(r['release']) for r in instances)+tail)
    calculated.update(same_job_pairs=same+cross, same_cabin_pairs=same, cross_cabin_pairs=cross,
                      cabin_locality=same/(same+cross) if same+cross else None,
                      comm_seconds_total=comm if config['enabled'] else None,
                      comm_seconds_barrier_total=barrier,
                      mean_job_makespan_with_comm=mean(makespans))
    for name, value in calculated.items():
        actual = metrics.get(name)
        check(actual is None if value is None else actual is not None and close(actual, value), f'metric mismatch: {name}')
    check(metrics['rejection_reasons'] == dict(Counter(r['reason'] for r in rejected)), 'rejection reason counts')
    return errors


def audit_suite(suite, inputs=None):
    suite = Path(suite)
    frozen = json.loads((suite/'frozen_protocol.json').read_text())
    inputs = Path(inputs) if inputs else (suite/'inputs' if frozen['kind'] == 'synthetic_acceptance_only' else None)
    if inputs is None:
        raise ValueError('real suite auditing requires --inputs with the original input directory')
    manifest = json.loads((inputs/'manifest.json').read_text())
    windows = {w['name']: w for w in manifest['windows']}
    failures, cases, assignment_rows, expected_cases = [], 0, 0, 0
    expected_matrices = (set(frozen['matrices']) if 'matrices' in frozen else
                         {f'{control}_{model}' for control in frozen['controls'] for model in frozen['models']})
    training = read_csv(inputs/'training.csv')
    histories = defaultdict(list)
    for row in training:
        histories[row.get('workload') or 'unknown'].append(float(row['duration']))
    queue_estimates = {k: statistics.median(v) for k, v in histories.items()}
    queue_estimates[None] = statistics.median([float(r['duration']) for r in training]) if training else 300.0
    actual_matrices = {p.name for p in (suite/'matrices').iterdir() if p.is_dir()}
    if expected_matrices != actual_matrices:
        failures.append('matrix set differs from frozen protocol')
    artifact_manifest = suite/'artifact_manifest.json'
    if artifact_manifest.exists():
        for name, metadata in json.loads(artifact_manifest.read_text())['files'].items():
            if not (suite/name).is_file() or digest(suite/name) != metadata['sha256']:
                failures.append('artifact manifest mismatch: '+name)
    for matrix in sorted((suite/'matrices').iterdir()):
        if not matrix.is_dir():
            continue
        protocol = json.loads((matrix/'protocol.json').read_text())
        if protocol['source'] != frozen['source'] or protocol['code_hashes'] != frozen['code_hashes']:
            failures.append(f'{matrix.name}: source differs from frozen suite')
        expected_cases += (len(protocol['windows'])*len(protocol['methods'])*len(protocol['privacy'])*len(protocol['factors'])*len(protocol['comm_bytes'])*len(protocol['comm_weights']))
        matrix_rows = []
        fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        for name, expected in protocol['input_hashes'].items():
            if digest(inputs/name) != expected:
                failures.append(f'{matrix.name}: input hash changed {name}')
        for path in sorted(matrix.rglob('metrics.json')):
            cases += 1
            label = str(path.parent.relative_to(suite))
            if not valid_completion(path.parent, fingerprint):
                failures.append(label+': output hashes/completion invalid')
                continue
            metrics = json.loads(path.read_text())
            for field, default in [('queue_policy', 'oracle'), ('reserve_scarce', False),
                                   ('machine_fraction', 1.), ('arrival_scale', 1.),
                                   ('behavior_model', 'median'), ('behavior_update', 'frozen'),
                                   ('behavior_signal', 'legacy')]:
                if metrics.get(field, default) != protocol.get(field, default):
                    failures.append(label+': metric/protocol mismatch '+field)
            window = path.relative_to(matrix).parts[0]
            tasks, machines = prepare(inputs/windows[window]['file'], inputs/'machines.csv',
                                      metrics['privacy_scenario'], metrics['label_seed'],
                                      metrics['machine_fraction'], metrics['arrival_scale'])
            assignments = read_csv(path.parent/'assignments.csv')
            assignment_rows += len(assignments)
            errors = audit_case(assignments, tasks, machines, metrics, queue_estimates)
            if metrics['method'] != path.parent.name:
                errors.append('method differs from case directory')
            matrix_rows.append((window, metrics))
            failures.extend(label+': '+e for e in errors)
        for summary in read_csv(matrix/'summary_mean_std_ci95.csv'):
            candidates = [m for _, m in matrix_rows if m['method'] == summary['method']
                          and m['privacy_scenario'] == summary['privacy']
                          and math.isclose(m['deadline_factor'], float(summary['deadline_factor']))]
            if not candidates:
                failures.append(f'{matrix.name}: summary has no matching cases')
                continue
            for column, value in summary.items():
                for suffix in ('_mean', '_std', '_n'):
                    if not column.endswith(suffix):
                        continue
                    metric = column[:-len(suffix)]
                    if metric not in candidates[0]:
                        continue
                    values = [r[metric] for r in candidates if r.get(metric) is not None]
                    expected = (len(values) if suffix == '_n' else
                                statistics.mean(values) if suffix == '_mean' and values else
                                statistics.stdev(values) if suffix == '_std' and len(values)>1 else None)
                    if (value == '') != (expected is None) or (value != '' and not math.isclose(float(value), expected, rel_tol=1e-8, abs_tol=1e-7)):
                        failures.append(f'{matrix.name}: summary mismatch {summary["method"]}/{column}')
        baseline = {(w, m['privacy_scenario'], m['deadline_factor']): m for w, m in matrix_rows if m['method']=='ccf_full'}
        for paired in read_csv(matrix/'paired_deltas.csv'):
            candidates = [(w, m) for w, m in matrix_rows if m['method']==paired['method']
                          and m['privacy_scenario']==paired['privacy']
                          and math.isclose(m['deadline_factor'],float(paired['deadline_factor']))]
            for column, value in paired.items():
                for suffix in ('_delta_mean', '_delta_std', '_delta_n'):
                    if not column.endswith(suffix):
                        continue
                    metric = column[:-len(suffix)]
                    values = []
                    for window, m in candidates:
                        full = baseline.get((window, m['privacy_scenario'], m['deadline_factor']))
                        if full and m.get(metric) is not None and full.get(metric) is not None:
                            values.append(m[metric]-full[metric])
                    expected = (len(values) if suffix=='_delta_n' else
                                statistics.mean(values) if suffix=='_delta_mean' and values else
                                statistics.stdev(values) if suffix=='_delta_std' and len(values)>1 else None)
                    if (value=='') != (expected is None) or (value!='' and not math.isclose(float(value),expected,rel_tol=1e-8,abs_tol=1e-7)):
                        failures.append(f'{matrix.name}: paired delta mismatch {paired["method"]}/{column}')
    if cases != expected_cases:
        failures.append(f'incomplete case set: {cases}/{expected_cases}')
    profiles = defaultdict(list)
    for name, window in windows.items():
        rows = read_csv(inputs/window['file'])
        fields = ('task_name','workload','cpu','memory','gpu','duration','release')
        data = [[round(float(r[k]), 6) if k in (*RESOURCES,'duration','release') else r[k] for k in fields] for r in rows]
        profiles[hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()].append(name)
    repeated = [names for names in profiles.values() if len(names)>1]
    report = dict(status='passed' if not failures else 'failed', kind=frozen['kind'], cases_audited=cases,
                  assignment_rows_audited=assignment_rows, expected_cases=expected_cases,
                  failures=failures, repeated_workload_profiles=repeated,
                  interpretation=('synthetic software audit only; repeated profiles are not independent performance evidence'
                                  if frozen['kind']=='synthetic_acceptance_only' else
                                  'real development audit only; independent confirmation is separate'),
                  communication_caveat='communication totals cover admitted tasks only; compare rejection and SLA alongside them')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--inputs', type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('output directory must not exist')
    report = audit_suite(args.suite, args.inputs)
    args.output_dir.mkdir(parents=True)
    (args.output_dir/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if report['failures']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
