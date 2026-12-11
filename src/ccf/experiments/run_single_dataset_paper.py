#!/usr/bin/env python3
"""Frozen single-dataset development experiments. Never overwrites a run.

Uses only pre-exported chronological windows of the Alibaba trace. All viewed
windows remain development data; repetitions and perturbations are not datasets.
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

from ccf.scheduling.ccf_replay_v2 import atomic_json
from ccf.core.experiment_protocol import code_hashes, digest, environment, source_context
from ccf.analysis.audit_replay_results import audit_suite
from ccf.models.evaluate_behavior_models import load, validate_windows

CODE = PROJECT_ROOT
ROOT = WORKSPACE_ROOT
BASELINES = ['ccf_full', 'first_fit', 'greedy_load', 'random']
ABLATIONS = ['ccf_full', 'no_graph', 'no_behavior', 'no_cabin', 'first_fit', 'greedy_load', 'random']


def configurations(stage):
    def config(name, **kw):
        return {**dict(
                        name=name, model='median', queue='historical', reserve=False, signal='resource_time',
                        fraction=.1, arrival=.1, privacy='high', factor=1., control='modeled',
                        methods=BASELINES), **kw}
    if stage == 'refinement':
        return ([config('reference_original',signal='legacy',methods=['ccf_full'])] +
                [config(f'resource_margin_{margin:g}',margin=margin,methods=['ccf_full'])
                 for margin in [0., .005, .01, .02]] +
                [config('flat_resource',methods=['no_cabin'])])
    result = [config('original_historical', signal='legacy'),
              config('candidate_historical', methods=ABLATIONS),
              config('reservation_diagnostic', reserve=True, signal='legacy', methods=['ccf_full'])]
    if stage == 'pilot':
        return result
    result += [config('original_oracle', signal='legacy', queue='oracle'),
               config('candidate_oracle', queue='oracle', methods=ABLATIONS)]
    result += [config(f'predictor_{m}', model=m, methods=['ccf_full'])
               for m in ['global_median', 'numeric_ridge', 'ridge', 'graph_zero', 'gnn']]
    result += [config(f'capacity_{f:g}', fraction=f) for f in [.05, .2, 1.]]
    result += [config(f'arrival_{a:g}', arrival=a) for a in [.05, .2, 1.]]
    result += [config(f'privacy_{p}', privacy=p) for p in ['low', 'medium']]
    result += [config(f'deadline_{f:g}', factor=f) for f in [1.5, 2.]]
    result += [config(f'control_{c}', control=c, methods=['ccf_full', 'no_cabin'])
               for c in ['zero', 'equal_bandwidth']]
    result += [config('privacy_relaxed_diagnostic', methods=['no_privacy'])]
    return result


def command(inputs, output, cfg, workers, window_limit):
    cmd = [sys.executable, str(module_path_for('run_paper_v3.py')), '--inputs', str(inputs),
           '--output-dir', str(output), '--workers', str(workers), '--require-clean',
           '--methods', *cfg['methods'], '--factors', str(cfg['factor']),
           '--privacy', cfg['privacy'], '--machine-fraction', str(cfg['fraction']),
           '--arrival-scale', str(cfg['arrival']), '--queue-policy', cfg['queue'],
           '--behavior-signal', cfg['signal'], '--behavior-model', cfg['model'], '--behavior-update', 'frozen',
           '--cabin-policy', 'comm_guard', '--guard-margin', str(cfg.get('margin',.01)), '--comm-weights', '0',
           '--comm-bytes', '0' if cfg['control']=='zero' else '1073741824',
           '--intra-bps', '1e9', '--inter-bps', '1e9' if cfg['control']=='equal_bandwidth' else '1e8',
           '--window-limit', str(window_limit)]
    if cfg['reserve']:
        cmd.append('--reserve-scarce')
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--stage', choices=['pilot', 'full', 'refinement'], default='pilot')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--candidate-margin',type=float,default=.01)
    args = p.parse_args()
    if not 0 <= args.candidate_margin <= 1:
        p.error('candidate-margin must be in [0,1]')
    if args.workers < 1:
        p.error('workers must be positive')
    inputs, out = args.inputs.resolve(), args.output_dir.resolve()
    if out.exists():
        p.error('output must be a new directory')
    source, hashes = source_context(ROOT), code_hashes(CODE)
    if not source['clean']:
        p.error('commit source before running')
    manifest = json.loads((inputs/'manifest.json').read_text())
    if manifest.get('role') in ('reserved_final_holdout','consumed_holdout','independent_final'):
        p.error('this runner only uses development windows')
    validate_windows(load(inputs/'training.csv'), [(w['name'],load(inputs/w['file'])) for w in manifest['windows']])
    files = ['manifest.json', 'training.csv', 'machines.csv']+[w['file'] for w in manifest['windows']]
    input_hashes = {name:digest(inputs/name) for name in files}
    configs = configurations(args.stage)
    for cfg in configs:
        cfg.setdefault('margin',args.candidate_margin if cfg['signal']=='resource_time' else .01)
    limit = 1 if args.stage=='pilot' else 0
    windows = manifest['windows'][:limit or None]
    expected = sum(len(c['methods'])*len(windows) for c in configs)
    out.mkdir(parents=True)
    (out/'logs').mkdir()
    protocol = dict(version='single-dataset-paper-development-v1', kind='real_development_only',
                    source=source, code_hashes=hashes, input_hashes=input_hashes,
                    environment=environment(), matrices={c['name']:c for c in configs},
                    windows=[w['name'] for w in windows], expected_cases=expected,
                    stage=args.stage, workers=args.workers,candidate_margin=args.candidate_margin,
                    statistical_unit='paired chronological window; temporal dependence possible',
                    confirmation='none; these windows have already been inspected',
                    primary='on-time successes / all requested tasks; rejections count as failures',
                    command=[sys.executable, *sys.argv])
    atomic_json(out/'frozen_protocol.json', protocol)
    records=[]
    for cfg in configs:
        directory = out/'matrices'/cfg['name']
        print('RUN '+cfg['name'], flush=True)
        with (out/'logs'/f"{cfg['name']}.log").open('w') as log:
            subprocess.run(command(inputs,directory,cfg,args.workers,limit),check=True,
                           stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        for path in sorted(directory.rglob('metrics.json')):
            records.append(dict(matrix=cfg['name'], model=cfg['model'], control=cfg['control'],
                                window=path.relative_to(directory).parts[0], metrics=json.loads(path.read_text())))
        atomic_json(out/'case_metrics.json', records)
        print(f'COMPLETE {cfg["name"]}: {len(records)}/{expected}',flush=True)
    if len(records)!=expected:
        raise RuntimeError('case count mismatch')
    for script, dest in [('evaluate_behavior_models.py','behavior_models.json'),
                         ('evaluate_behavior_time_split.py','time_split.json')]:
        cmd=[sys.executable,str(module_path_for(script)),'--output',str(out/dest)]
        cmd += ['--inputs',str(inputs)] if script=='evaluate_behavior_models.py' else ['--training',str(inputs/'training.csv'),'--fractions','.2','.4','.6']
        with (out/'logs'/f'{script}.log').open('w') as log:
            subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
    report = audit_suite(out,inputs)
    atomic_json(out/'audit.json',report)
    if report['status']!='passed':
        raise RuntimeError('independent replay audit failed')
    if source_context(ROOT)!=source or code_hashes(CODE)!=hashes:
        raise RuntimeError('source changed during run')
    if any(digest(inputs/name)!=h for name,h in input_hashes.items()):
        raise RuntimeError('input changed during run')
    atomic_json(out/'acceptance.json',dict(status='passed',cases=len(records),source=source,
                evidence='single-dataset development only',independent_audit=report['status']))
    print(json.dumps(dict(status='passed',cases=len(records),audit=report['status'])),flush=True)


if __name__=='__main__':
    main()
