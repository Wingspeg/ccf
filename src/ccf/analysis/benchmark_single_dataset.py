#!/usr/bin/env python3
"""Repeated process timing on deterministic subsets of the same Alibaba trace."""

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
import time
from pathlib import Path
from ccf.scheduling.ccf_replay_v2 import atomic_json, load_csv, write_csv
from ccf.core.experiment_protocol import source_context, code_hashes, digest, environment
from ccf.analysis.audit_replay_results import audit_suite

CODE = PROJECT_ROOT
ROOT = WORKSPACE_ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--candidate-margin',type=float,default=.01)
    a=p.parse_args();inputs=a.inputs.resolve();out=a.output_dir.resolve()
    if out.exists() or a.repeats<2 or not 0<=a.candidate_margin<=1:
        p.error('new output directory and >=2 repeats required')
    src=source_context(ROOT);hashes=code_hashes(CODE)
    if not src['clean']:
        p.error('commit source before measuring')
    manifest=json.loads((inputs/'manifest.json').read_text())
    files=['manifest.json','training.csv','machines.csv',manifest['windows'][0]['file']]
    original_hashes={f:digest(inputs/f) for f in files}
    out.mkdir(parents=True);rows=[]
    settings=[(250,190),(1000,190),(5000,190),(1000,50),(1000,500)]
    settings=[(n,min(m,manifest['machines'])) for n,m in settings]
    protocol=dict(version='single-trace-process-benchmark-v1',source=src,code_hashes=hashes,
                  environment=environment(),input_hashes=original_hashes,settings=settings,
                  repeats=a.repeats,workers=1,candidate_margin=a.candidate_margin,started=time.time(),
                  scope='serial worker subprocesses; same trace subsets; repeated timings are not workload replications')
    atomic_json(out/'frozen_protocol.json',protocol)
    tasks=load_csv(inputs/manifest['windows'][0]['file'])
    machines=load_csv(inputs/'machines.csv')
    # A stable hash order, shared with prepare, gives nested machine subsets.
    from ccf.scheduling.ccf_replay_v2 import rank_key
    machines.sort(key=lambda m:rank_key(0,'machine_subset',m['machine_id']))
    for n,m in settings:
        subset=out/'inputs'/f't{n}_m{m}';subset.mkdir(parents=True)
        write_csv(subset/'window_00.csv',tasks[:n]);write_csv(subset/'machines.csv',machines[:m])
        (subset/'training.csv').write_bytes((inputs/'training.csv').read_bytes())
        atomic_json(subset/'manifest.json',dict(version='benchmark-subset-v1',role='development_benchmark',
                    source_manifest_sha256=digest(inputs/'manifest.json'),windows=[dict(name='window_00',file='window_00.csv',rows=n)]))
        variants=[('original','ccf_full','legacy'),('candidate','ccf_full','resource_time'),('greedy','greedy_load','legacy')]
        # Rotate order to reduce systematic warm-cache/order effects.
        for repeat in range(a.repeats):
            order=variants[repeat%3:]+variants[:repeat%3]
            for label,method,signal in order:
                run=out/'runs'/f't{n}_m{m}_{label}_r{repeat}'
                cmd=[sys.executable,str(module_path_for('run_paper_v3.py')),'--inputs',str(subset),
                     '--output-dir',str(run),'--workers','1','--require-clean','--methods',method,
                     '--privacy','high','--factors','1','--queue-policy','historical',
                     '--behavior-update','frozen','--behavior-signal',signal,
                     '--cabin-policy','comm_guard','--guard-margin',str(a.candidate_margin if label=='candidate' else .01),'--arrival-scale','.1',
                     '--comm-bytes','1073741824','--intra-bps','1e9','--inter-bps','1e8']
                with (out/'run.log').open('a') as log:
                    subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT,
                                   env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
                metrics=json.loads(next(run.rglob('metrics.json')).read_text())
                rows.append(dict(tasks=n,machines=m,variant=label,repeat=repeat,
                    **{k:metrics[k] for k in ['elapsed_seconds','cpu_seconds','peak_rss_bytes','placement_attempts']}))
                write_csv(out/'samples.csv',rows)
                print(f'TIMED {n}/{m}/{label}/{repeat}: {len(rows)}/{len(settings)*3*a.repeats}',flush=True)
    if source_context(ROOT)!=src or code_hashes(CODE)!=hashes or any(digest(inputs/f)!=h for f,h in original_hashes.items()):
        raise RuntimeError('source/inputs changed')
    # Verify output completion/hash records independently, not performance superiority.
    from ccf.core.experiment_protocol import valid_completion
    import hashlib
    for run in sorted((out/'runs').iterdir()):
        proto=json.loads((run/'protocol.json').read_text())
        fp=hashlib.sha256(json.dumps(proto,sort_keys=True).encode()).hexdigest()
        if not all(valid_completion(p.parent,fp) for p in run.rglob('metrics.json')):
            raise RuntimeError('benchmark completion integrity failed')
    atomic_json(out/'acceptance.json',dict(status='passed',samples=len(rows),source=src,
                evidence='timing measurements only; output hashes verified; not a workload outcome audit',finished=time.time()))


if __name__=='__main__':
    main()
