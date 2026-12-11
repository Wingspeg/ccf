#!/usr/bin/env python3
"""Show every predeclared cabin-guard setting, without test-set selection."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import argparse
import itertools
import json
from pathlib import Path
from ccf.tables.make_single_dataset_tables import validated,stats,table,write_csv,METRICS
from ccf.core.experiment_protocol import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args();proto,records=validated(a.suite)
    a.output_dir.mkdir(parents=True,exist_ok=False)
    summary=[]
    for name,cfg in proto['matrices'].items():
        group=[r['metrics'] for r in records if r['matrix']==name]
        row=dict(label=name,matrix=name,guard_margin=cfg.get('margin',.01),windows=len(group))
        for k in METRICS:
            row.update({k+'_'+v:x for v,x in stats([r.get(k) for r in group]).items()})
        summary.append(row)
    table(a.output_dir,'T3_guard_refinement',summary,'Development refinement on the same five Alibaba windows: all four predeclared margins reported; historical training budgets, resource-time signal except reference_original; no independent confirmation.')
    index={(r['matrix'],r['window']):r['metrics'] for r in records}
    paired=[]
    for name in proto['matrices']:
        for base in ['reference_original','resource_margin_0.01','flat_resource']:
            if name==base:continue
            for k in METRICS:
                vals=[index[(name,w)][k]-index[(base,w)][k] for w in proto['windows']
                      if index[(name,w)].get(k) is not None and index[(base,w)].get(k) is not None]
                paired.append(dict(matrix=name,baseline=base,metric=k,**stats(vals),
                    positive=sum(x>0 for x in vals),negative=sum(x<0 for x in vals),ties=sum(x==0 for x in vals)))
    write_csv(a.output_dir/'paired_deltas.csv',paired)
    report=dict(status='generated',cases=len(records),source=proto['source'],
        metrics_sha256=digest(a.suite/'case_metrics.json'),analysis_sha256=digest(Path(__file__)),
        interpretation='exploratory development comparison; retaining all margins and the earlier iterations')
    (a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
