#!/usr/bin/env python3
"""zero_comm_control.py
======================

Exact zero-communication control.

The replay stores `assignments.csv` for every case, so a placement can be
scored under a different communication assumption without re-running the
simulation.  That turns the zero-communication control from an approximate
comparison into an exact one:

  A  placement chosen with the stated assumption (1 GiB per interacting pair)
     scored with the stated assumption            -> what the method buys
  B  placement chosen with communication free (0 B per pair) scored with the
     stated assumption                            -> what that placement would
                                                      have cost under the
                                                      stated assumption
  C  placement chosen with communication free (0 B per pair) scored with
     communication free                           -> the control itself
  D  no-cabin placement scored with the stated assumption

A and B differ only in the decision rule; B and C differ only in the scoring
assumption; C and D are identical placements, which is what makes the cabin
route's measured benefit conditional on the stated assumption rather than an
artefact of the simulator.

Outputs
-------
  results/zero_comm_control.csv           per (window, privacy, factor) rows
  tex/tables/tab_zero_comm_control.tex   the manuscript table
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
import json
import statistics
from pathlib import Path

from ccf.scheduling import ccf_replay_v3 as v3
from ccf.analysis import reevaluate_comm as rc


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def std(values):
    values = [v for v in values if v is not None]
    return statistics.stdev(values) if len(values) > 1 else 0.0


def reevaluate(case_dir, machines, comm_bytes, intra_bps, inter_bps):
    rows = rc.load_rows(Path(case_dir)/"assignments.csv")
    metrics = v3.evaluate_v3(rows, machines, 0.0, comm_bytes=comm_bytes,
                              intra_bps=intra_bps, inter_bps=inter_bps)
    return metrics


def collect(main_dir, zero_dir, machines, factors, intra_bps, inter_bps):
    records = []
    for window in sorted({p.name for p in Path(main_dir).glob("window_*")}):
        for privacy in ("low", "medium", "high"):
            for factor in factors:
                label = f"df{factor:g}"
                main_case = Path(main_dir)/window/privacy/label
                zero_case = Path(zero_dir)/window/privacy/label
                if not main_case.exists() or not zero_case.exists():
                    continue
                comm_dir = next((p for p in main_case.iterdir() if p.is_dir()), None)
                zero_comm_dir = next((p for p in zero_case.iterdir() if p.is_dir()), None)
                if comm_dir is None or zero_comm_dir is None:
                    continue
                variants = {
                    "A": ("chosen_at_1GiB", comm_dir/"ccf_full", 1073741824),
                    "B": ("chosen_free_scored_at_1GiB", zero_comm_dir/"ccf_full", 1073741824),
                    "C": ("chosen_free_scored_free", zero_comm_dir/"ccf_full", 0),
                    "D": ("no_cabin_scored_at_1GiB", comm_dir/"no_cabin", 1073741824),
                }
                for key, (name, case_dir, bytes_) in variants.items():
                    if not (Path(case_dir)/"assignments.csv").exists():
                        continue
                    metrics = reevaluate(case_dir, machines, bytes_, intra_bps, inter_bps)
                    records.append(dict(
                        variant=key, name=name, window=window, privacy=privacy,
                        deadline_factor=factor,
                        sla_failure_rate=metrics["sla_failure_rate"],
                        mean_wait_time=metrics["mean_wait_time"],
                        cabin_locality=metrics["cabin_locality"],
                        cross_cabin_pairs=metrics["cross_cabin_pairs"],
                        comm_seconds_total=metrics["comm_seconds_total"],
                        mean_job_makespan_with_comm=metrics["mean_job_makespan_with_comm"]))
    return records


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_table(records, out_path, privacy, factor):
    rows = [r for r in records if r["privacy"] == privacy and r["deadline_factor"] == factor]
    if not rows:
        return None
    groups = {}
    for row in rows:
        groups.setdefault((row["variant"], row["name"]), []).append(row)
    order = ["A", "B", "C", "D"]
    labels = {
        "A": "chosen with 1 GiB per pair, scored at 1 GiB",
        "B": "chosen with communication free, scored at 1 GiB",
        "C": "chosen with communication free, scored free",
        "D": "cabin route off, scored at 1 GiB",
    }
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{Zero-communication control, {privacy} privacy scenario, deadline "
             f"factor {factor:g}, 25\\% of the machines. Each row re-scores a stored "
             f"placement, so the decision rule and the scoring assumption are separated. "
             f"Mean over five windows; standard deviation in parentheses.}}",
             "\\label{tab:zero-comm-" + privacy + "}",
             "\\renewcommand{\\arraystretch}{1.05}", "\\small",
             "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{llccccc}", "\\toprule",
             " & & \\textbf{SLA} & \\textbf{wait} & \\textbf{locality} & "
             "\\textbf{cross-cabin} & \\textbf{comm.} & \\textbf{makespan} \\\\",
             "\\cmidrule(lr){3-8}"]
    for variant in order:
        key = next((k for k in groups if k[0] == variant), None)
        if key is None:
            continue
        items = groups[key]
        cells = []
        for metric, multiplier, digits in (
                ("sla_failure_rate", 100.0, 3), ("mean_wait_time", 1.0, 2),
                ("cabin_locality", 1.0, 3), ("cross_cabin_pairs", 1.0, 0),
                ("comm_seconds_total", 1e-4, 1),
                ("mean_job_makespan_with_comm", 1.0, 1)):
            values = [i[metric] for i in items]
            m, s = mean(values), std(values)
            if m is None:
                cells.append("--")
                continue
            text = f"{m*multiplier:,.{digits}f}"
            if s:
                text += f" ({s*multiplier:,.{digits}f})"
            cells.append(text)
        lines.append(f" & {labels[variant]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\midrule",
              "\\multicolumn{8}{l}{\\footnotesize Rows B and C use the same placement, so the "
              "difference between them is the scoring assumption alone; rows C and D are the "
              "same placement again. A differs from B only in the decision rule. Row C is "
              "scored without any communication tail and is therefore not comparable with "
              "the makespan column of the other rows.}\\\\",
              "\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    Path(out_path).write_text("\n".join(lines) + "\n")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-dir", required=True,
                        help="block with the stated communication assumption")
    parser.add_argument("--zero-dir", required=True, help="block with comm_bytes = 0")
    parser.add_argument("--machines", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tables-dir", default="")
    parser.add_argument("--factors", nargs="+", type=float, default=[1.0])
    parser.add_argument("--intra-bps", type=float, default=1e9)
    parser.add_argument("--inter-bps", type=float, default=1e8)
    args = parser.parse_args()

    machines = rc.load_machines(args.machines)
    records = collect(args.main_dir, args.zero_dir, machines, args.factors,
                      args.intra_bps, args.inter_bps)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"zero_comm_control.csv", records)
    print(f"wrote {output}/zero_comm_control.csv ({len(records)} rows)")
    if args.tables_dir:
        for privacy in ("low", "medium", "high"):
            path = make_table(records, Path(args.tables_dir)/f"tab_zero_comm_{privacy}.tex",
                              privacy, args.factors[0])
            if path:
                print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
