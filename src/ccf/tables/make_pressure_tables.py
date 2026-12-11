#!/usr/bin/env python3
"""Generate paper tables from a pressure validation suite.

The suite is one Alibaba trace. Rows are paired by chronological window; the
script reports descriptive means and standard deviations and never treats
windows as independent datasets.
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
import statistics
from pathlib import Path

METHODS = ["ccf_full", "no_behavior", "no_cabin", "greedy_load", "first_fit", "random"]
LABELS = {
    "ccf_full": "CCF",
    "no_behavior": "w/o behavior",
    "no_cabin": "w/o cabin",
    "greedy_load": "GreedyLoad",
    "first_fit": "FirstFit",
    "random": "Random",
}
METRICS = [
    ("schedule_success_rate", 100.0, "accept (\\%)"),
    ("on_time_success_rate", 100.0, "on-time (\\%)"),
    ("sla_failure_rate", 100.0, "SLA fail (\\%)"),
    ("rejected_tasks", 1.0, "reject"),
    ("mean_wait_time", 1.0, "wait (s)"),
    ("mean_flow_time", 1.0, "flow (s)"),
    ("comm_seconds_total", 1e-4, "comm ($10^4$ s)"),
]

def load(path):
    return json.loads(Path(path).read_text())

def mean_std(items, key):
    vals = [float(x[key]) for x in items if x.get(key) is not None]
    if not vals:
        return None, None, 0
    return statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0, len(vals)

def group(rows, model, control, method):
    return [r["metrics"] for r in rows if r["model"] == model and r["control"] == control
            and r["metrics"]["method"] == method]

def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

def fmt(v, digits=2):
    return "--" if v is None else f"{v:.{digits}f}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    args = ap.parse_args()
    rows = load(args.suite / "case_metrics.json")
    protocol = load(args.suite / "frozen_protocol.json")
    keys = [(r["model"], r["control"], r["window"], r["metrics"]["method"]) for r in rows]
    expected = set(itertools.product(protocol["models"], protocol["controls"],
                                   sorted({r["window"] for r in rows}), protocol["methods"]))
    if not rows or len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("duplicate, missing or unexpected cases; refusing unpaired table")
    expected_windows = len(protocol["input_hashes"])-3
    if len({r["window"] for r in rows}) != expected_windows:
        raise ValueError("window set differs from frozen input hashes")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    models = sorted({r["model"] for r in rows})
    controls = sorted({r["control"] for r in rows})
    windows = sorted({r["window"] for r in rows})

    summary = []
    for model in models:
        for control in controls:
            for method in METHODS:
                items = group(rows, model, control, method)
                if not items: continue
                record = {"model": model, "control": control, "method": method,
                          "label": LABELS[method], "windows": len(items)}
                for metric, _, _ in METRICS:
                    m, s, n = mean_std(items, metric)
                    record[metric] = m; record[metric + "_std"] = s; record[metric + "_n"] = n
                summary.append(record)
    fields = ["model", "control", "method", "label", "windows"] + [x for m,_,_ in METRICS for x in (m, m+"_std", m+"_n")]
    write_csv(out / "summary.csv", summary, fields)

    # Main table: modeled communication, both behavior predictors.
    main = [r for r in summary if r["control"] == "modeled"]
    write_csv(out / "table_main_modeled.csv", main, fields)
    tex = []
    tex += ["\\begin{table}[t]", "\\centering", "\\small",
            f"\\caption{{Pressure replay on the Alibaba GPU trace; {len(windows)} chronological windows, machine fraction {protocol['machine_fraction']:g}, arrival scale {protocol['arrival_scale']:g}. Means with sample standard deviations; communication is modeled.}}",
            "\\label{tab:pressure-main}", "\\begin{tabular}{llrrrrrr}", "\\toprule",
            'Model & Method & Accept & On-time & SLA fail & Reject & Wait (s) & Comm ($10^4$s) \\\\', "\\midrule"]
    for model in models:
        for r in [x for x in main if x["model"] == model]:
            def cell(metric, scale, digits=2):
                m, s = r[metric], r[metric+"_std"]
                if m is None: return "--"
                return f"{m*scale:.{digits}f} ({s*scale:.{digits}f})"
            tex.append(f"{model} & {r['label']} & {cell('schedule_success_rate',100)} & {cell('on_time_success_rate',100)} & {cell('sla_failure_rate',100)} & {cell('rejected_tasks',1,1)} & {cell('mean_wait_time',1,0)} & {cell('comm_seconds_total',1e-4,2)} " + '\\\\')
        tex.append("\\midrule")
    tex[-1] = "\\bottomrule"
    tex += ["\\end{tabular}", "\\end{table}"]
    (out / "table_main_modeled.tex").write_text("\n".join(tex)+"\n")

    # Paired deltas: CCF minus each baseline, by window, for modeled control.
    delta_rows = []
    for model in models:
        for method in METHODS[1:]:
            c = {(r["window"]): r["metrics"] for r in rows if r["model"] == model and r["control"] == "modeled" and r["metrics"]["method"] == "ccf_full"}
            b = {(r["window"]): r["metrics"] for r in rows if r["model"] == model and r["control"] == "modeled" and r["metrics"]["method"] == method}
            if not c or not b: continue
            record = {"model": model, "comparison": f"CCF - {LABELS[method]}", "method": method, "windows": len(c)}
            for metric, _, _ in METRICS:
                vals = [c[w][metric] - b[w][metric] for w in windows if w in c and w in b and c[w].get(metric) is not None and b[w].get(metric) is not None]
                record[metric] = statistics.mean(vals) if vals else None
                record[metric+"_positive_windows"] = sum(v > 0 for v in vals)
                record[metric+"_negative_windows"] = sum(v < 0 for v in vals)
            delta_rows.append(record)
    delta_fields = ["model", "comparison", "method", "windows"] + [x for m,_,_ in METRICS for x in (m, m+"_positive_windows", m+"_negative_windows")]
    write_csv(out / "table_paired_deltas.csv", delta_rows, delta_fields)

    # Pressure/control comparison for the primary model.
    control_rows = []
    for model in models:
        for control in controls:
            r = next((x for x in summary if x["model"] == model and x["control"] == control and x["method"] == "ccf_full"), None)
            if r: control_rows.append(r)
    write_csv(out / "table_controls.csv", control_rows, fields)

    report = {"suite": str(args.suite), "source": protocol["source"],
              "input_metrics_sha256": hashlib.sha256((args.suite/"case_metrics.json").read_bytes()).hexdigest(),
              "evidence": "development only; acceptance and recovery history must be read separately", "models": models, "controls": controls,
              "windows": windows, "rows": len(rows), "statistical_unit": "chronological window within one Alibaba trace",
              "tables": [p.name for p in sorted(out.iterdir())]}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
