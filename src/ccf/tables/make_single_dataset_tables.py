#!/usr/bin/env python3
"""Audited, complete single-trace development tables (CSV, LaTeX, Markdown)."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path

from ccf.core.experiment_protocol import digest


def _code_hash(mapping, name):
    """Look up a module hash by flat file name or by package-relative path."""
    if name in mapping:
        return mapping[name]
    for key, value in mapping.items():
        if key.endswith('/' + name):
            return value
    raise KeyError(name)

METRICS = ['schedule_success_rate', 'on_time_success_rate', 'sla_failure_rate',
           'rejected_tasks', 'mean_wait_time', 'mean_flow_time', 'comm_seconds_total',
           'privacy_violations', 'elapsed_seconds', 'cpu_seconds', 'peak_rss_bytes', 'placement_attempts']
DISPLAY = [('on_time_success_rate', 100, 'On-time (pct)'),
           ('schedule_success_rate', 100, 'Accept (pct)'), ('rejected_tasks', 1, 'Reject'),
           ('mean_wait_time', 1, 'Wait (s)'), ('mean_flow_time', 1, 'Flow (s)'),
           ('comm_seconds_total', 1e-4, 'Comm (1e4 s)')]


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def stats(values):
    a = [float(v) for v in values if v is not None]
    if any(not math.isfinite(v) for v in a):
        raise ValueError('nonfinite measurement')
    return dict(mean=statistics.mean(a) if a else None,
                std=statistics.stdev(a) if len(a)>1 else 0. if a else None, n=len(a))


def write_csv(path, rows):
    if not rows:
        return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def escape(s):
    return str(s).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')


def table(out, name, rows, caption, compact=None):
    write_csv(out/(name+'.csv'),rows)
    display = compact or [('Row',lambda r:r['label'])]+[(label,lambda r,k=k,f=f: (
        '--' if r[k+'_mean'] is None else f"{r[k+'_mean']*f:.2f} ({r[k+'_std']*f:.2f})"))
        for k,f,label in DISPLAY]
    headings=[h for h,_ in display]
    cells=[[str(fn(r)) for _,fn in display] for r in rows]
    tex=[r'\begin{table*}[t]',r'\centering',r'\scriptsize',r'\caption{'+escape(caption)+'}',
         r'\begin{tabular}{'+'l'+'r'*(len(display)-1)+'}',r'\toprule',
         ' & '.join(map(escape,headings))+r' \\',r'\midrule']
    tex += [' & '.join(map(escape,row))+r' \\' for row in cells]
    tex += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    (out/(name+'.tex')).write_text('\n'.join(tex)+'\n')
    md=[caption,'','| '+' | '.join(headings)+' |','| '+' | '.join(['---']*len(headings))+' |']
    md += ['| '+' | '.join(row)+' |' for row in cells]
    (out/(name+'.md')).write_text('\n'.join(md)+'\n')


def validated(suite):
    protocol, acceptance, audit = [read(suite/f) for f in ['frozen_protocol.json','acceptance.json','audit.json']]
    if acceptance['status']!='passed' or audit['status']!='passed' or audit['failures']:
        raise ValueError('suite is not complete and independently audited')
    if acceptance['source']!=protocol['source']:
        raise ValueError('acceptance/source mismatch')
    rows=read(suite/'case_metrics.json')
    actual=[(r['matrix'],r['window'],r['metrics']['method']) for r in rows]
    expected={(name,w,m) for name,c in protocol['matrices'].items()
              for w,m in itertools.product(protocol['windows'],c['methods'])}
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise ValueError('duplicate, missing, or unexpected cases')
    if len(rows)!=protocol['expected_cases'] or len(rows)!=acceptance['cases'] or len(rows)!=audit['cases_audited']:
        raise ValueError('case count differs from audit/protocol')
    for r in rows:
        c=protocol['matrices'][r['matrix']];m=r['metrics']
        values={'queue_policy':c['queue'],'reserve_scarce':c['reserve'],
                'behavior_signal':c['signal'],'machine_fraction':c['fraction'],
                'arrival_scale':c['arrival'],'privacy_scenario':c['privacy'],
                'deadline_factor':c['factor'],'behavior_model':c['model'],
                'guard_margin':c.get('margin',.01)}
        if any(m[k]!=v for k,v in values.items()):
            raise ValueError('case configuration mismatch '+str(r))
    return protocol,rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--suite',type=Path,required=True)
    ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--benchmark',type=Path)
    args=ap.parse_args();suite=args.suite.resolve();out=args.output_dir.resolve()
    protocol,records=validated(suite)
    for name,h in protocol['input_hashes'].items():
        if digest(args.inputs/name)!=h:
            raise ValueError('input hash differs '+name)
    out.mkdir(parents=True,exist_ok=False)
    summaries=[]
    for name,c in protocol['matrices'].items():
        for method in c['methods']:
            group=[r['metrics'] for r in records if r['matrix']==name and r['metrics']['method']==method]
            row=dict(matrix=name,method=method,model=c['model'],queue=c['queue'],signal=c['signal'],
                     fraction=c['fraction'],arrival=c['arrival'],privacy=c['privacy'],factor=c['factor'],
                     control=c['control'],reserve=c['reserve'],guard_margin=c.get('margin',.01),windows=len(group),label=name+'/'+method)
            for k in METRICS:
                row.update({k+'_'+key:value for key,value in stats([m.get(k) for m in group]).items()})
            summaries.append(row)
    write_csv(out/'all_results.csv',summaries)
    write_csv(out/'per_window.csv',[dict(matrix=r['matrix'],window=r['window'],**r['metrics'])
                                  for r in records])
    note=f"Single Alibaba trace, {len(protocol['windows'])} chronological development windows; means (sample SD); not independent datasets."
    select=lambda names:[r for r in summaries if r['matrix'] in names]
    main_rows=select(['original_historical','candidate_historical'])
    main_rows=[r for r in main_rows if r['method']=='ccf_full' or (r['matrix']=='original_historical')]
    table(out,'T2_main',main_rows,note+f" Historical training budgets; machine/arrival fractions 0.1/0.1; high privacy; deadline factor 1; resource-time guard margin {protocol['matrices']['candidate_historical'].get('margin',.01):g}.")
    table(out,'T3_ablation',[r for r in select(['candidate_historical']) if r['method'] in ('ccf_full','no_graph','no_behavior','no_cabin')],note+' Resource-time candidate; same feasibility constraints.')
    table(out,'T4_pressure',select(['candidate_historical']+[c for c in protocol['matrices'] if c.startswith(('capacity_','arrival_'))]),note+' Capacity and arrival interval varied separately; central configuration reused.')
    table(out,'T6_controls',select(['candidate_historical','original_oracle','candidate_oracle','reservation_diagnostic','control_zero','control_equal_bandwidth']),note+' Oracle queue and resource reservation are explicit diagnostic variants; communication is modeled post hoc.')
    table(out,'T7_constraints',select(['candidate_historical','privacy_low','privacy_medium','deadline_1.5','deadline_2','privacy_relaxed_diagnostic']),note+' no_privacy is an unsafe relaxed-constraint diagnostic.')
    timing=[r for r in summaries if r['matrix'] in ('candidate_historical','original_historical') or r['matrix'].startswith('predictor_')]
    timing_display=[('Row',lambda r:r['label'])]+[(h,lambda r,k=k,f=f:f"{r[k+'_mean']*f:.2f} ({r[k+'_std']*f:.2f})") for k,f,h in [('elapsed_seconds',1,'Wall (s)'),('cpu_seconds',1,'CPU (s)'),('peak_rss_bytes',1/1048576,'RSS (MiB)'),('placement_attempts',1,'Attempts')]]
    table(out,'T8_overhead',timing,note+' These are parallel replay process measurements including imports/input/model fit; window variation is not timing repetition.',timing_display)
    # Workload statistics remain in the original trace time scale.
    manifest=read(args.inputs/'manifest.json');dataset=[]
    for w in manifest['windows']:
        rows=csv_rows(args.inputs/w['file']);d=[float(t['duration']) for t in rows]
        row=dict(window=w['name'],tasks=len(rows),gpu_tasks=sum(float(t['gpu'])>0 for t in rows),
                 machines=manifest['machines'],training_rows=manifest['training_rows'],
                 trace_start=min(float(t['trace_release']) for t in rows),trace_end=max(float(t['trace_release']) for t in rows),
                 duration_median=statistics.median(d),duration_p95=sorted(d)[math.ceil(.95*len(d))-1],
                 gpu_median=statistics.median(float(t['gpu']) for t in rows),
                 cpu_median=statistics.median(float(t['cpu']) for t in rows),memory_median=statistics.median(float(t['memory']) for t in rows))
        dataset.append(row)
    table(out,'T1_workload',dataset,'Alibaba GPU trace v2020. Unscaled exported workload; capacities are fractions of the same 1,897-machine fleet.',[(k,lambda r,k=k:r[k]) for k in dataset[0]])
    behavior=read(suite/'behavior_models.json');pred=[]
    for model,report in behavior['models'].items():
        row=dict(model=model)
        for k in ['mae','log_mae','rmse','median_ae']:
            row.update({k+'_'+a:v for a,v in stats([w[k] for w in report['windows']]).items()})
        schedule=next((r for r in summaries if r['method']=='ccf_full' and r['matrix']==('candidate_historical' if model=='median' else 'predictor_'+model)),None)
        if schedule:
            row['on_time_mean']=100*schedule['on_time_success_rate_mean']
        pred.append(row)
    table(out,'T5_prediction',pred,note+' Frozen prediction errors over the same windows; graph propagation is fixed, not end-to-end training.', [('Model',lambda r:r['model'])]+[(k,lambda r,k=k:f"{r[k+'_mean']:.3f} ({r[k+'_std']:.3f})") for k in ['mae','log_mae','rmse','median_ae']]+[('On-time (pct)',lambda r:f"{r['on_time_mean']:.3f}" if 'on_time_mean' in r else '--')])
    splits=[]
    for rep in read(suite/'time_split.json')['reports']:
        for model,values in rep['models'].items():
            for w in values['windows']:
                splits.append(dict(fraction=rep['fraction'],model=model,cutoff=rep['cutoff'],
                    **{k:rep[k] for k in ('train_rows','test_rows','excluded_rows') if k in rep},
                    **{k:w[k] for k in ('mae','log_mae','rmse','rows')}))
    write_csv(out/'T5_time_splits.csv',splits)
    # Every comparison keeps the same windows, with no intersection-only fallback.
    index={(r['matrix'],r['window'],r['metrics']['method']):r['metrics'] for r in records}
    comparisons=[('candidate_historical','ccf_full','original_historical','ccf_full')]
    for name,c in protocol['matrices'].items():
        if 'ccf_full' in c['methods']:
            comparisons += [(name,'ccf_full',name,m) for m in c['methods'] if m!='ccf_full']
    paired=[];individual=[]
    for a,am,b,bm in comparisons:
        for k in METRICS:
            vals=[]
            for w in protocol['windows']:
                x,y=index[(a,w,am)].get(k),index[(b,w,bm)].get(k)
                if x is None or y is None:
                    continue
                vals.append(x-y);individual.append(dict(a=a,a_method=am,b=b,b_method=bm,window=w,metric=k,delta=x-y))
            paired.append(dict(a=a,a_method=am,b=b,b_method=bm,metric=k,**stats(vals),
                               positive=sum(v>0 for v in vals),negative=sum(v<0 for v in vals),ties=sum(v==0 for v in vals)))
    write_csv(out/'paired_deltas.csv',paired);write_csv(out/'paired_windows.csv',individual)
    benchmark_sources = None
    if args.benchmark:
        bp=read(args.benchmark/'frozen_protocol.json');ba=read(args.benchmark/'acceptance.json')
        if ba['status']!='passed' or ba['source']!=bp['source']:
            raise ValueError('benchmark did not finish under frozen source')
        for code in ['ccf_replay_v2.py','ccf_replay_v3.py','behavior_models.py','behavior_gnn_numpy.py']:
            if _code_hash(bp['code_hashes'], code)!=_code_hash(protocol['code_hashes'], code):
                raise ValueError('benchmark replay implementation differs from suite '+code)
        if bp.get('candidate_margin',.01)!=protocol['matrices']['candidate_historical'].get('margin',.01):
            raise ValueError('benchmark candidate margin differs from main suite')
        samples=csv_rows(args.benchmark/'samples.csv')
        keys=[(int(r['tasks']),int(r['machines']),r['variant'],int(r['repeat'])) for r in samples]
        expected={(n,m,v,i) for n,m in bp['settings'] for v in ['original','candidate','greedy'] for i in range(bp['repeats'])}
        if len(keys)!=len(set(keys)) or set(keys)!=expected or len(keys)!=ba['samples']:
            raise ValueError('incomplete or duplicate benchmark measurements')
        timing=[]
        for n,m in bp['settings']:
            for variant in ['original','candidate','greedy']:
                group=[r for r in samples if (int(r['tasks']),int(r['machines']),r['variant'])==(n,m,variant)]
                row=dict(label=f't{n}/m{m}/{variant}',tasks=n,machines=m,variant=variant,repeats=len(group))
                for k in ['elapsed_seconds','cpu_seconds','peak_rss_bytes','placement_attempts']:
                    row.update({k+'_'+a:v for a,v in stats([r[k] for r in group]).items()})
                timing.append(row)
        table(out,'T8_repeated',timing,'Serial process timings, three repeats per fixed trace subset and variant; mean (sample SD). Wall/CPU include loading and fit; RSS is whole-process peak. Rotation reduces order effects. Hardware shared with the concurrent main suite.',timing_display)
        benchmark_sources={f:digest(args.benchmark/f) for f in ['frozen_protocol.json','acceptance.json','samples.csv']}
    report=dict(status='generated',suite=str(suite),source=protocol['source'],cases=len(records),
                analysis_sha256=digest(Path(__file__)),benchmark_sources=benchmark_sources,evidence='development only; all observed iterations must be reported',
                source_files={f:digest(suite/f) for f in ['frozen_protocol.json','acceptance.json','audit.json','case_metrics.json','behavior_models.json','time_split.json']},
                tables=sorted(p.name for p in out.iterdir()),limitations=[
                    'service time fixed across placements; empty initial cluster',
                    'SLA deadlines synthetic and based on observed service duration',
                    'historical queue uses fixed training medians; oracle queue sees service-derived budgets',
                    'communication modeled and does not delay task execution',
                    'all windows previously inspected; no fresh independent confirmation',
                    'runtime variation across windows is not repeated timing'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'README.md').write_text('# 单数据集开发实验表\n\n'+note+'\n\n'+
        '\n'.join(f'- [{p.stem}]({p.name})' for p in sorted(out.glob('T*.md')))+'\n\n'+
        '\n'.join('- '+s for s in report['limitations'])+'\n')
    print(json.dumps(dict(status='generated',cases=len(records),output=str(out))))


if __name__=='__main__':
    main()
