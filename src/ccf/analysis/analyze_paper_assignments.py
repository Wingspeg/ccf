#!/usr/bin/env python3
"""Read-only task-paired and security-stratified review of a completed suite."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from ccf.core import experiment_protocol
from ccf.tables import make_single_dataset_tables
from pathlib import Path
from ccf.core.experiment_protocol import digest, valid_completion
from ccf.tables.make_single_dataset_tables import validated, write_csv
import hashlib


def rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def ontime(r):
    return r['status']=='scheduled' and float(r['finish_time'])<=float(r['deadline'])+1e-8


def common_communication(data, model):
    """Compare identical admitted task sets without changing the pair denominator."""
    jobs=defaultdict(Counter)
    for row in data:
        jobs[row['job_name']][row['assigned_cabin']]+=1
    pairs=same=0
    for cabins in jobs.values():
        n=sum(cabins.values());pairs+=n*(n-1)//2
        same+=sum(n*(n-1)//2 for n in cabins.values())
    if not model['enabled']:
        return pairs,None
    cost=model['bytes_per_pair']*(same/model['intra_cabin_bytes_per_s']+
                                 (pairs-same)/model['inter_cabin_bytes_per_s'])
    return pairs,cost


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();suite=a.suite.resolve();out=a.output_dir.resolve()
    protocol,case_records=validated(suite)
    metrics={(r['matrix'],r['window'],r['metrics']['method']):r['metrics'] for r in case_records}
    if out.exists():p.error('new output directory required')
    out.mkdir(parents=True)
    groups=[];paired=[];failures=[];files={};index={}
    selected={'original_historical','candidate_historical','reservation_diagnostic',
              'control_zero','control_equal_bandwidth'}
    fields=['worker_name','status','assigned_machine','assigned_cabin','start_time','finish_time','reason','decision_time']
    for name in selected.intersection(protocol['matrices']):
        matrix=suite/'matrices'/name;proto=json.loads((matrix/'protocol.json').read_text())
        fp=hashlib.sha256(json.dumps(proto,sort_keys=True).encode()).hexdigest()
        for path in sorted(matrix.rglob('assignments.csv')):
            if not valid_completion(path.parent,fp):raise ValueError('completion hash invalid '+str(path))
            files[str(path.relative_to(suite))]=digest(path)
            window=path.relative_to(matrix).parts[0];method=path.parent.name
            data=rows(path);index[(name,window,method)]={r['worker_name']:r for r in data}
            for security in ['all','high','ordinary']:
                group=[r for r in data if security=='all' or (r['high_security']=='True')==(security=='high')]
                admitted=[r for r in group if r['status']=='scheduled']
                groups.append(dict(matrix=name,window=window,method=method,security=security,
                    requested=len(group),admitted=len(admitted),on_time=sum(ontime(r) for r in group),
                    rejected=sum(r['status']=='rejected' for r in group),
                    wait_mean=statistics.mean(float(r['start_time'])-float(r['release']) for r in admitted) if admitted else None,
                    flow_mean=statistics.mean(float(r['finish_time'])-float(r['release']) for r in admitted) if admitted else None))
    for w in protocol['windows']:
        c=index[('candidate_historical',w,'ccf_full')]
        comparisons=[('original_historical','ccf_full'),('candidate_historical','greedy_load'),
                     ('candidate_historical','no_graph'),('candidate_historical','no_behavior'),('candidate_historical','no_cabin')]
        for name,method in comparisons:
            if (name,w,method) not in index:continue
            b=index[(name,w,method)]
            if set(c)!=set(b):raise ValueError('unpaired identities')
            for security in ['all','high','ordinary']:
                keys=[k for k in c if security=='all' or (c[k]['high_security']=='True')==(security=='high')]
                common=[k for k in keys if c[k]['status']==b[k]['status']=='scheduled']
                pair_count,cc=common_communication([c[k] for k in common],metrics[('candidate_historical',w,'ccf_full')]['comm_model'])
                other_count,bc=common_communication([b[k] for k in common],metrics[(name,w,method)]['comm_model'])
                if pair_count!=other_count:raise ValueError('common task pair denominator changed')
                paired.append(dict(common_admitted_pairs=pair_count,candidate_common_comm_seconds=cc,
                    comparator_common_comm_seconds=bc,window=w,comparison=name+'/'+method,security=security,tasks=len(keys),
                    candidate_only_on_time=sum(ontime(c[k]) and not ontime(b[k]) for k in keys),
                    comparator_only_on_time=sum(ontime(b[k]) and not ontime(c[k]) for k in keys),
                    both_on_time=sum(ontime(c[k]) and ontime(b[k]) for k in keys),
                    neither_on_time=sum(not ontime(c[k]) and not ontime(b[k]) for k in keys),
                    candidate_only_admitted=sum(c[k]['status']=='scheduled' and b[k]['status']!='scheduled' for k in keys),
                    comparator_only_admitted=sum(b[k]['status']=='scheduled' and c[k]['status']!='scheduled' for k in keys),
                    common_admitted=len(common),
                    common_wait_delta=statistics.mean(float(c[k]['start_time'])-float(b[k]['start_time']) for k in common) if common else None))
        for name in ['control_zero','control_equal_bandwidth']:
            full=index.get((name,w,'ccf_full'));flat=index.get((name,w,'no_cabin'))
            if full is None:continue
            if set(full)!=set(flat) or any(tuple(full[k].get(f,'') for f in fields)!=tuple(flat[k].get(f,'') for f in fields) for k in full):
                failures.append(name+'/'+w+': full/no_cabin decisions differ under flat communication')
    write_csv(out/'task_strata.csv',groups);write_csv(out/'task_paired.csv',paired)
    report=dict(status='passed' if not failures else 'failed',failures=failures,
        cases=len(index),assignments=sum(len(r) for r in index.values()),source_files=files,
        source_commit=protocol['source']['commit'],analysis_sha256=digest(Path(__file__)),
        dependency_hashes={Path(m.__file__).name:digest(Path(m.__file__)) for m in [experiment_protocol,make_single_dataset_tables]},
        interpretation='paired task descriptions within each window, not independent task-level significance tests')
    (out/'review.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['status','cases','assignments','failures']}))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
