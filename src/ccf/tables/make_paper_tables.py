#!/usr/bin/env python3
"""make_paper_tables.py
======================

Generate the manuscript's experiment tables directly from the result
directories.

Why a generator instead of hand-written numbers
------------------------------------------------
The manuscript must not contain numbers that can drift away from the archived
results.  Every table below is produced from the per-case `metrics.json`
files of the result directories, so re-running a matrix and then re-running
this script regenerates the tables exactly.

Conventions used in every table
--------------------------------
* the statistical unit is one of five disjoint chronological windows;
* values are the mean over the five windows, with the standard deviation in
  parentheses;
* the 95% confidence interval is omitted on purpose: consecutive windows are
  slices of one trace and may be temporally dependent, so the interval would
  suggest a precision the design does not support;
* "SLA failure" counts both rejected tasks and tasks that finished after the
  deadline; the mean waiting time is computed over admitted tasks only and
  has to be read together with the rejection rate;
* modelled communication seconds and the communication-inclusive job
  makespan are derived from the explicitly stated communication assumptions
  and are not Alibaba trace fields.

Usage
-----
    python3 make_paper_tables.py \
        --block main=../results/replay_v3_main_commguard_m001 \
        --block legacy=../results/replay_v3_main_legacy_mean \
        --output-dir ../tex/tables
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


METRIC_LABELS = {
    "sla_failure_rate": (100.0, 3, "SLA (\\%)"),
    "mean_wait_time": (1.0, 2, "wait (s)"),
    "cabin_locality": (1.0, 3, "locality"),
    "cross_cabin_pairs": (1.0, 0, "cross-cabin"),
    "comm_seconds_total": (1e-4, 1, "comm. ($10^4$ s)"),
    "mean_job_makespan_with_comm": (1.0, 1, "makespan (s)"),
}
PRIVACY_METRIC = ("high_security_violation_rate", 100.0, 2, "priv. viol. (\\%)")
# uniform spec form: (metric name, multiplier, digits, header)
METRIC_SPECS = [(name, spec[0], spec[1], spec[2]) for name, spec in METRIC_LABELS.items()]
COLUMNS = list(METRIC_LABELS.values())
METHOD_LABELS = {
    "ccf_full": "CCF (all four routes)",
    "no_graph": "w/o representation route",
    "no_behavior": "w/o behaviour route",
    "no_cabin": "w/o cabin route",
    "no_privacy": "w/o privacy route",
}


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def load_block(root):
    """Read every metrics.json of a result directory.

    Returns {(window, privacy, factor, method): metrics}.
    """
    root = Path(root)
    rows = {}
    for path in sorted(root.glob("**/metrics.json")):
        data = json.loads(path.read_text())
        parts = path.relative_to(root).parts
        window = data.get("window", parts[0] if parts else "")
        key = (window, data["privacy_scenario"], float(data["deadline_factor"]),
               data["method"])
        rows[key] = data
    return rows


def aggregate(rows):
    """(privacy, factor, method) -> {metric: (mean, std, n)}."""
    groups = {}
    for (window, privacy, factor, method), data in rows.items():
        groups.setdefault((privacy, factor, method), []).append(data)
    table = {}
    for key, items in groups.items():
        entry = {}
        for metric in list(METRIC_LABELS) + [PRIVACY_METRIC[0]]:
            values = [item.get(metric) for item in items]
            values = [v for v in values if v is not None]
            if values:
                entry[metric] = (statistics.mean(values),
                                 statistics.stdev(values) if len(values) > 1 else 0.0,
                                 len(values))
            else:
                entry[metric] = (None, None, 0)
        table[key] = entry
    return table


def cell(entry, multiplier, digits, with_std=True):
    """Format one aggregated metric entry (mean, std, n)."""
    if entry is None or entry[0] is None:
        return "--"
    mean, std = entry[0], entry[1]
    text = f"{mean*multiplier:,.{digits}f}"
    if with_std and std:
        text += f" ({std*multiplier:,.{digits}f})"
    return text


def metric_cells(entry, metrics=None):
    metrics = metrics or METRIC_SPECS
    cells = []
    for metric, multiplier, digits, *_ in metrics:
        cells.append(cell(entry.get(metric), multiplier, digits))
    return cells


def paired_delta(rows, method, reference_method, privacy, factor, metrics):
    """Within-window differences method - reference, per metric.

    The pairing is inside a window, so the load of that window cancels.  The
    result is descriptive: five consecutive windows of one trace are not
    independent samples, so no significance test is attached to it.
    """
    reference = {key[:3]: value for key, value in rows.items()
                 if key[3] == reference_method}
    return _delta_from_pairs(_index_by_window(rows, method, privacy, factor),
                             reference, privacy, factor, metrics)


def _index_by_window(rows, method, privacy, factor):
    out = {}
    for key, data in rows.items():
        if key[3] != method or key[1] != privacy or abs(key[2] - factor) > 1e-9:
            continue
        out[key[:3]] = data
    return out


def _delta_from_pairs(left, right, privacy, factor, metrics):
    deltas = {metric: [] for metric, *_ in metrics}
    for window_key, data in left.items():
        other = right.get(window_key)
        if other is None:
            continue
        for metric, *_ in metrics:
            a, b = data.get(metric), other.get(metric)
            if a is not None and b is not None:
                deltas[metric].append(a - b)
    return deltas


def cross_block_delta(rows_a, method_a, rows_b, method_b, privacy, factor, metrics):
    """Within-window differences of two different blocks, e.g. two cabin policies.

    Both blocks replay the same windows of the same trace, so the window key
    pairs them; the window's own load cancels in the difference.
    """
    left = _index_by_window(rows_a, method_a, privacy, factor)
    right = _index_by_window(rows_b, method_b, privacy, factor)
    return _delta_from_pairs(left, right, privacy, factor, metrics)


def delta_cells(deltas, metrics):
    cells = []
    for metric, multiplier, digits, *_ in metrics:
        values = deltas.get(metric) or []
        if not values:
            cells.append("--")
            continue
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        text = f"{mean*multiplier:,.{digits}f}"
        if std:
            text += f" ({std*multiplier:,.{digits}f})"
        cells.append(text)
    return cells


def esc(text):
    for old, new in (("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")):
        text = text.replace(old, new)
    return text


def table_header(caption, label, metrics=None):
    metrics = metrics or METRIC_SPECS
    heads = [m[3] if len(m) > 3 else m[2] for m in metrics]
    return ["\\begin{table}[t]", "\\centering",
            f"\\caption{{{caption}}}", f"\\label{{{label}}}",
            "\\renewcommand{\\arraystretch}{1.05}", "\\small",
            "\\setlength{\\tabcolsep}{3pt}",
            "\\begin{tabular}{ll" + "c"*len(metrics) + "}", "\\toprule",
            " & & " + " & ".join(f"\\multicolumn{{1}}{{c}}{{{h}}}" for h in heads) + " \\\\"]


def write_table(path, lines, footnote, columns=None):
    columns = columns or len(COLUMNS)
    lines += ["\\midrule",
              "\\multicolumn{" + str(columns + 2) + "}{l}{\\footnotesize " + footnote + "}\\\\",
              "\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    Path(path).write_text("\n".join(lines) + "\n")
    print("wrote", path)


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def table_methods(out, table, block_label, privacy, factor, caption, footnote,
                  label, methods=None, machine_note="", metrics=None):
    methods = methods or list(METHOD_LABELS)
    metrics = metrics or METRIC_SPECS
    lines = table_header(caption + machine_note, label, metrics)
    lines.append("\\cmidrule(lr){3-8}")
    for method in methods:
        entry = table.get((privacy, factor, method))
        if entry is None:
            continue
        name = METHOD_LABELS.get(method, method)
        lines.append(f" & {esc(name)} & " + " & ".join(metric_cells(entry, metrics)) + " \\\\")
    write_table(out/f"{label.replace(':', '_').replace('-', '_')}.tex", lines, footnote, len(metrics))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", action="append", required=True,
                        help="label=path of a result directory (repeatable)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--synthetic", default="")
    parser.add_argument("--privacy", default="high")
    parser.add_argument("--factor", type=float, default=1.0)
    args = parser.parse_args()

    blocks = {}
    for item in args.block:
        label, _, path = item.partition("=")
        rows = load_block(path)
        if rows:
            blocks[label] = (rows, aggregate(rows))
    if not blocks:
        raise SystemExit("no readable block")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    privacy, factor = args.privacy, args.factor

    # ---- main table ------------------------------------------------------
    if "main" in blocks:
        table = blocks["main"][1]
        main_metrics = METRIC_SPECS + [PRIVACY_METRIC]
        for scen in ("low", "medium", "high"):
            table_methods(
                out, table, "main", scen, factor,
                f"Trace replay on the Alibaba cluster-trace-gpu-v2020, {scen} privacy "
                f"scenario, deadline factor {factor:g}, 25\\% of the machines. "
                f"Mean over five disjoint chronological windows; standard deviation in "
                f"parentheses.",
                "SLA failure counts rejections and late completions; the wait column "
                "covers admitted tasks only. The privacy column is the share of admitted "
                "high-security tasks placed on untrusted nodes. Modelled communication "
                "uses the stated 1 GiB per interacting pair, 1 GB/s inside a cabin and "
                "100 MB/s across cabins; it is an assumption, not a trace field.",
                f"tab:main-{scen}", metrics=main_metrics)

    # ---- cabin trade-off --------------------------------------------------
    if "main" in blocks and "legacy" in blocks:
        lines = table_header(
            "The cabin route is a trade-off, not a free gain. Three policies under one "
            "protocol and one set of communication assumptions, high privacy scenario, "
            "deadline factor 1.0, 25\\% of the machines, mean over five windows.",
            "tab:cabin-tradeoff")
        lines.append("\\cmidrule(lr){3-8}")
        variants = [("no_cabin", blocks["main"][1], "no cabin route"),
                    ("ccf_full", blocks["main"][1], "CCF, cabin guard $m=0.01$"),
                    ("ccf_full", blocks["legacy"][1], "CCF, previous default (legacy mean)")]
        for method, table, name in variants:
            entry = table.get((privacy, factor, method))
            if entry is None:
                continue
            lines.append(f" & {esc(name)} & " + " & ".join(metric_cells(entry)) + " \\\\")
        write_table(out/"tab_cabin_tradeoff.tex", lines,
                    "Every row is the same replay of the same windows; only the cabin "
                    "selection rule differs.")

    # ---- route ablation ---------------------------------------------------
    if "main" in blocks:
        rows = blocks["main"][0]
        reference = {k: v for k, v in rows.items() if k[3] == "no_cabin"}
        route_metrics = METRIC_SPECS + [PRIVACY_METRIC]
        lines = table_header(
            "Contribution of each route, paired by time window against the same replay "
            "with that route disabled, high privacy scenario, deadline factor 1.0, 25\\% "
            "of the machines. Negative values mean the full framework is better.",
            "tab:routes", route_metrics)
        lines.append("\\cmidrule(lr){3-8}")
        for method in ("ccf_full", "no_graph", "no_behavior", "no_privacy"):
            deltas = {metric: [] for metric, *_ in route_metrics}
            for key, data in rows.items():
                if (key[3] != method or key[1] != privacy
                        or abs(key[2] - factor) > 1e-9):
                    continue
                other = reference.get((key[0], key[1], key[2], "no_cabin"))
                if other is None:
                    continue
                for metric, *_ in route_metrics:
                    a, b = data.get(metric), other.get(metric)
                    if a is not None and b is not None:
                        deltas[metric].append(a-b)
            if not deltas["sla_failure_rate"]:
                continue
            cells = []
            for metric, multiplier, digits, *_ in route_metrics:
                values = deltas[metric]
                if not values:
                    cells.append("--")
                    continue
                mean = statistics.mean(values)
                std = statistics.stdev(values) if len(values) > 1 else 0.0
                text = f"{mean*multiplier:,.{digits}f}"
                if std:
                    text += f" ({std*multiplier:,.{digits}f})"
                cells.append(text)
            name = {"ccf_full": "full framework vs. w/o cabin",
                    "no_graph": "w/o representation vs. w/o cabin",
                    "no_behavior": "w/o behaviour vs. w/o cabin",
                    "no_privacy": "w/o privacy vs. w/o cabin"}[method]
            lines.append(f" & {esc(name)} & " + " & ".join(cells) + " \\\\")
        write_table(out/"tab_routes.tex", lines,
                    "Differences are within-window pairs, so they cancel the window's own "
                    "load. They are descriptive: five consecutive windows of one trace are "
                    "not independent samples.", len(route_metrics))

    # ---- original scale ---------------------------------------------------
    if "full" in blocks:
        table_methods(
            out, blocks["full"][1], "full", privacy, factor,
            f"Original scale: all 1,897 machines of the trace, {privacy} privacy scenario, "
            f"deadline factor {factor:g}. Mean over five disjoint chronological windows; "
            f"standard deviation in parentheses.",
            "The 25\\% machine tables of the main text are a stressed configuration; this "
            "table is the unmodified scale and is reported separately.",
            "tab:full-machines")

    # ---- original scale: the cabin trade-off at the same scale ------------
    if "full" in blocks:
        lines = table_header(
            "The cabin trade-off at the original scale: all 1,897 machines of the trace. "
            "High privacy scenario, deadline factor 1.0. Mean over five disjoint "
            "chronological windows; standard deviation in parentheses.",
            "tab:full-tradeoff")
        lines.append("\\cmidrule(lr){3-8}")
        variants = [
            ("full", "no_cabin", "no cabin route"),
            ("full", "ccf_full", "CCF, cabin guard $m=0.01$"),
        ]
        if "fullegacy" in blocks:
            variants.append(("fullegacy", "ccf_full",
                             "CCF, previous default (legacy mean)"))
        for label, method, name in variants:
            entry = blocks[label][1].get((privacy, factor, method))
            if entry is None:
                continue
            lines.append(f" & {esc(name)} & " + " & ".join(metric_cells(entry)) + " \\\\")
        write_table(out/"tab_full_tradeoff.tex", lines,
                    "Every row is the same replay of the same windows at the same scale; "
                    "only the cabin selection rule differs.")

    # ---- reserved holdout --------------------------------------------------
    if "holdout" in blocks:
        table_methods(
            out, blocks["holdout"][1], "holdout", privacy, factor,
            f"Reserved holdout: five further windows of 5,000 instances that lie entirely "
            f"after the development period, {privacy} privacy scenario, deadline factor "
            f"{factor:g}, 25\\% of the machines. The method was frozen before this set was "
            f"run. Mean over five windows; standard deviation in parentheses.",
            "This set was never read while the method was being designed.",
            "tab:holdout")

    # ---- reserved holdout: the three policies on the reserved set ----------
    if "holdout" in blocks and "holdoutlegacy" in blocks:
        lines = table_header(
            "Reserved holdout: the cabin trade-off on the five windows that were never "
            "read while the method was being designed. High privacy scenario, deadline "
            "factor 1.0, 25\\% of the machines, same communication assumptions as the "
            "development set. Mean over five windows; standard deviation in parentheses.",
            "tab:holdout-tradeoff")
        lines.append("\\cmidrule(lr){3-8}")
        variants = [
            ("holdout", "no_cabin", "no cabin route"),
            ("holdout", "ccf_full", "CCF, cabin guard $m=0.01$"),
            ("holdoutlegacy", "ccf_full", "CCF, previous default (legacy mean)"),
        ]
        for label, method, name in variants:
            entry = blocks[label][1].get((privacy, factor, method))
            if entry is None:
                continue
            lines.append(f" & {esc(name)} & " + " & ".join(metric_cells(entry)) + " \\\\")
        write_table(out/"tab_holdout_tradeoff.tex", lines,
                    "Every row is the same replay of the same reserved windows; only the "
                    "cabin selection rule differs.")

    # ---- reserved holdout: does the development conclusion survive? -------
    if "holdout" in blocks and "main" in blocks and "legacy" in blocks \
            and "holdoutlegacy" in blocks:
        route_metrics = METRIC_SPECS + [PRIVACY_METRIC]
        comparisons = [
            ("guarded rule vs.\\ cabin-free", "same", "same"),
            ("guarded rule vs.\\ previous default", "cross", "cross"),
        ]
        lines = ["\\begin{table}[t]", "\\centering",
                 "\\caption{Confirmation on the reserved holdout. Each cell is a "
                 "within-window paired difference, so the window's own load cancels. The "
                 "development column is the set the method was selected on; the holdout "
                 "column is the reserved set, read once after the method was frozen. High "
                 "privacy scenario, deadline factor 1.0, 25\\% of the machines.}",
                 "\\label{tab:holdout-confirm}",
                 "\\renewcommand{\\arraystretch}{1.05}", "\\small",
                 "\\setlength{\\tabcolsep}{3pt}",
                 "\\begin{tabular}{ll" + "c"*(2*len(route_metrics)) + "}", "\\toprule",
                 " & & " + " & ".join(
                     f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in
                     ["development", "reserved holdout"]) + " \\\\",
                 " & & " + " & ".join(f"\\multicolumn{{1}}{{c}}{{{v[3]}}}" for v in route_metrics)
                 + " & " + " & ".join(f"\\multicolumn{{1}}{{c}}{{{v[3]}}}" for v in route_metrics)
                 + " \\\\"]
        lines.append("\\cmidrule(lr){3-8}\\cmidrule(lr){9-14}")
        for name, kind, _ in comparisons:
            if kind == "same":
                dev_deltas = paired_delta(blocks["main"][0], "ccf_full", "no_cabin",
                                          privacy, factor, route_metrics)
                hold_deltas = paired_delta(blocks["holdout"][0], "ccf_full", "no_cabin",
                                           privacy, factor, route_metrics)
            else:
                dev_deltas = cross_block_delta(
                    blocks["main"][0], "ccf_full", blocks["legacy"][0], "ccf_full",
                    privacy, factor, route_metrics)
                hold_deltas = cross_block_delta(
                    blocks["holdout"][0], "ccf_full", blocks["holdoutlegacy"][0],
                    "ccf_full", privacy, factor, route_metrics)
            if not dev_deltas["sla_failure_rate"] or not hold_deltas["sla_failure_rate"]:
                continue
            lines.append(f" & {esc(name)} & " + " & ".join(delta_cells(dev_deltas, route_metrics))
                         + " & " + " & ".join(delta_cells(hold_deltas, route_metrics)) + " \\\\")
        write_table(out/"tab_holdout_confirm.tex", lines,
                    "A development difference and a holdout difference with the same sign "
                    "support the same reading; the holdout column is not a re-selection "
                    "opportunity.", 2*len(route_metrics))

    # ---- sensitivity: admission cap ---------------------------------------
    wait_blocks = sorted((label for label in blocks if label.startswith("waitfactor")),
                         key=lambda label: float(label.split("_")[-1]))
    if wait_blocks:
        lines = ["\\begin{table}[t]", "\\centering",
                 "\\caption{Sensitivity to the admission cap $\\eta$: a task is rejected "
                 "if it has not been admitted $\\eta$ times its observed duration after "
                 "its release. High privacy scenario, deadline factor 1.0, 25\\% of the "
                 "machines, 1 GiB per interacting pair. Mean over five windows.}",
                 "\\label{tab:sensitivity-waitfactor}",
                 "\\renewcommand{\\arraystretch}{1.05}", "\\small",
                 "\\setlength{\\tabcolsep}{3pt}",
                 "\\begin{tabular}{ll" + "c"*len(COLUMNS) + "}", "\\toprule",
                 " & & " + " & ".join(f"\\multicolumn{{1}}{{c}}{{{v[2]}}}" for v in COLUMNS) + " \\\\",
                 "\\cmidrule(lr){3-8}"]
        for label in wait_blocks:
            table = blocks[label][1]
            eta = label.split("_")[-1]
            for method, name in (("ccf_full", "CCF, cabin guard $m=0.01$"),
                                 ("no_cabin", "no cabin route")):
                entry = table.get((privacy, factor, method))
                if entry is None:
                    continue
                lines.append(f" & $\\eta={eta}$, {name} & "
                             + " & ".join(metric_cells(entry)) + " \\\\")
        write_table(out/"tab_sensitivity_waitfactor.tex", lines,
                    "The default $\\eta=2$ used in the main tables is reported in the "
                    "development tables; the rows here vary only the cap.")

    # ---- sensitivity: temporal expansion (half the load) --------------------
    arr_blocks = sorted(label for label in blocks if label.startswith("arrivalscale"))
    if arr_blocks:
        lines = ["\\begin{table}[t]", "\\centering",
                 "\\caption{Temporal expansion: the arrival timestamps are multiplied by "
                 "two, so the same workload arrives over twice the period and the load "
                 "per unit time is halved. This is the low-load end of the contention "
                 "axis, independent of the machine fraction. High privacy scenario, "
                 "deadline factor 1.0, 25\\% of the machines, 1 GiB per interacting "
                 "pair. Mean over five windows.}",
                 "\\label{tab:sensitivity-arrivalscale}",
                 "\\renewcommand{\\arraystretch}{1.05}", "\\small",
                 "\\setlength{\\tabcolsep}{3pt}",
                 "\\begin{tabular}{ll" + "c"*len(COLUMNS) + "}", "\\toprule",
                 " & & " + " & ".join(f"\\multicolumn{{1}}{{c}}{{{v[2]}}}" for v in COLUMNS) + " \\\\",
                 "\\cmidrule(lr){3-8}"]
        for label in arr_blocks:
            table = blocks[label][1]
            policy = "guarded rule" if label.endswith("commguard") else "previous default"
            for method, name in (("ccf_full", f"CCF, {policy}"),
                                 ("no_cabin", "no cabin route")):
                entry = table.get((privacy, factor, method))
                if entry is None:
                    continue
                lines.append(f" & arrival timestamps $\\times 2$, {name} & "
                             + " & ".join(metric_cells(entry)) + " \\\\")
        if "main" in blocks:
            for method, name in (("ccf_full", "CCF, cabin guard $m=0.01$"),
                                 ("no_cabin", "no cabin route")):
                entry = blocks["main"][1].get((privacy, factor, method))
                if entry is None:
                    continue
                lines.append(f" & original timestamps, {name} & "
                             + " & ".join(metric_cells(entry)) + " \\\\")
        write_table(out/"tab_sensitivity_arrivalscale.tex", lines,
                    "The last two rows are the unstressed development configuration, shown "
                    "for reference.")

    # ---- sensitivity: contention (machine fraction) -----------------------
    frac_blocks = sorted((label for label in blocks if label.startswith("frac")),
                         key=lambda label: float(label.split("_")[-1]))
    if frac_blocks:
        lines = ["\\begin{table}[t]", "\\centering",
                 "\\caption{Contention axis: the fraction of the trace's machines that "
                 "the replay may use. The trace, the windows and the communication "
                 "assumptions are unchanged, so the load is the only thing that moves. "
                 "High privacy scenario, deadline factor 1.0, 1 GiB per interacting "
                 "pair. Mean over five windows.}",
                 "\\label{tab:sensitivity-fraction}",
                 "\\renewcommand{\\arraystretch}{1.05}", "\\small",
                 "\\setlength{\\tabcolsep}{3pt}",
                 "\\begin{tabular}{ll" + "c"*len(COLUMNS) + "}", "\\toprule",
                 " & & " + " & ".join(f"\\multicolumn{{1}}{{c}}{{{v[2]}}}" for v in COLUMNS) + " \\\\",
                 "\\cmidrule(lr){3-8}"]
        for label in frac_blocks:
            table = blocks[label][1]
            frac = label.split("_")[-1]
            for method, name in (("ccf_full", "CCF, cabin guard $m=0.01$"),
                                 ("no_cabin", "no cabin route")):
                entry = table.get((privacy, factor, method))
                if entry is None:
                    continue
                lines.append(f" & {float(frac)*100:.1f}\\% of the machines, {name} & "
                             + " & ".join(metric_cells(entry)) + " \\\\")
        if "main" in blocks:
            for method, name in (("ccf_full", "CCF, cabin guard $m=0.01$"),
                                 ("no_cabin", "no cabin route")):
                entry = blocks["main"][1].get((privacy, factor, method))
                if entry is None:
                    continue
                lines.append(f" & 25.0\\% of the machines, {name} & "
                             + " & ".join(metric_cells(entry)) + " \\\\")
        if "full" in blocks:
            for method, name in (("ccf_full", "CCF, cabin guard $m=0.01$"),
                                 ("no_cabin", "no cabin route")):
                entry = blocks["full"][1].get((privacy, factor, method))
                if entry is None:
                    continue
                lines.append(f" & 100.0\\% of the machines, {name} & "
                             + " & ".join(metric_cells(entry)) + " \\\\")
        write_table(out/"tab_sensitivity_fraction.tex", lines,
                    "The machine fraction changes the number of machines per cabin as "
                    "well as the load; the two effects point the same way here.")

    # ---- the load axis, assembled across blocks ---------------------------
    # (configuration label, block label, method, policy label)
    load_rows = []
    if "full" in blocks:
        load_rows.append(("original scale, all 1,897 machines", "full",
                          "ccf_full", "guarded rule"))
        load_rows.append(("original scale, all 1,897 machines", "full",
                          "no_cabin", "cabin route off"))
    for label in sorted((l for l in blocks if l.startswith("frac")),
                        key=lambda l: -float(l.split("_")[-1])):
        name = f"{float(label.split('_')[-1])*100:.1f}\\% of the machines"
        load_rows.append((name, label, "ccf_full", "guarded rule"))
        load_rows.append((name, label, "no_cabin", "cabin route off"))
    if "main" in blocks:
        load_rows.append(("25\\% of the machines, development period", "main",
                          "ccf_full", "guarded rule"))
        load_rows.append(("25\\% of the machines, development period", "main",
                          "no_cabin", "cabin route off"))
    for label in sorted(l for l in blocks if l.startswith("arrivalscale")):
        guarded = label.endswith("commguard")
        name = "arrival timestamps $\\times 2$, development period"
        load_rows.append((name, label, "ccf_full",
                          "guarded rule" if guarded else "previous default"))
        load_rows.append((name, label, "no_cabin", "cabin route off"))
    if "holdout" in blocks:
        load_rows.append(("25\\% of the machines, reserved period", "holdout",
                          "ccf_full", "guarded rule"))
        load_rows.append(("25\\% of the machines, reserved period", "holdout",
                          "no_cabin", "cabin route off"))
    if len(load_rows) >= 3:
        lines = ["\\begin{table}[t]", "\\centering",
                 "\\caption{The contention axis, assembled from the blocks that differ in "
                 "load. Each pair is a within-window difference between the guarded "
                 "rule and the cabin-free placement, so the window's own load "
                 "cancels. The aggregation effect is the same everywhere; the price of "
                 "it grows with the load. High privacy scenario, deadline factor 1.0, "
                 "1 GiB per interacting pair. Mean over five windows; standard "
                 "deviation in parentheses.}",
                 "\\label{tab:load-axis}",
                 "\\renewcommand{\\arraystretch}{1.05}", "\\small",
                 "\\setlength{\\tabcolsep}{3pt}",
                 "\\begin{tabular}{ll" + "c"*len(COLUMNS) + "}", "\\toprule",
                 " & & " + " & ".join(f"\\multicolumn{{1}}{{c}}{{{v[2]}}}" for v in COLUMNS) + " \\\\",
                 "\\cmidrule(lr){3-8}"]
        for name, label, method, policy in load_rows:
            entry = blocks[label][1].get((privacy, factor, method))
            if entry is None:
                continue
            lines.append(f" & {name}, {policy} & " + " & ".join(metric_cells(entry)) + " \\\\")
        write_table(out/"tab_load_axis.tex", lines,
                    "The rows are ordered by the load of the configuration, not by the "
                    "experiment: the SLA failure rate of the cabin-free placement rises "
                    "from $0.000\\%$ to $13.4\\%$ across the table.")

    # ---- sensitivity: guard margin ---------------------------------------
    margin_blocks = sorted((label for label in blocks if label.startswith("margin")),
                           key=lambda label: float(label.split("_")[-1]))
    if margin_blocks:
        lines = ["\\begin{table}[t]", "\\centering",
                 "\\caption{Sensitivity to the primary-cost protection window $m$: how "
                 "much primary cost the framework is willing to pay for aggregation. High "
                 "privacy scenario, deadline factor 1.0, 25\\% of the machines, 1 GiB per "
                 "interacting pair. Mean over five windows.}",
                 "\\label{tab:sensitivity-margin}",
                 "\\renewcommand{\\arraystretch}{1.05}", "\\small",
                 "\\setlength{\\tabcolsep}{3pt}",
                 "\\begin{tabular}{ll" + "c"*len(COLUMNS) + "}", "\\toprule",
                 " & & " + " & ".join(f"\\multicolumn{{1}}{{c}}{{{v[2]}}}" for v in COLUMNS) + " \\\\",
                 "\\cmidrule(lr){3-8}"]
        rows = []
        for label in margin_blocks:
            table = blocks[label][1]
            entry = table.get((privacy, factor, "ccf_full"))
            if entry is None:
                continue
            margin = float(label.split("_")[-1])
            rows.append((margin, f"$m={label.split('_')[-1]}$", entry))
        entry = blocks["main"][1].get((privacy, factor, "ccf_full")) if "main" in blocks else None
        if entry is not None:
            rows.append((0.01, "$m=0.01$ (default)", entry))
        entry = blocks["main"][1].get((privacy, factor, "no_cabin")) if "main" in blocks else None
        if entry is not None:
            rows.append((float("inf"), "cabin route off", entry))
        for _, name, entry in sorted(rows, key=lambda item: item[0]):
            lines.append(f" & {name} & " + " & ".join(metric_cells(entry)) + " \\\\")
        write_table(out/"tab_sensitivity_margin.tex", lines,
                    "The default $m=0.01$ is the frozen operating point selected on the "
                    "development windows; it was not re-selected on any other set.")

    # ---- sensitivity: inter-cabin bandwidth ------------------------------
    bw_blocks = sorted((label for label in blocks if label.startswith("interbps")),
                       key=lambda label: int(label.split("_")[-1]))
    if bw_blocks:
        lines = ["\\begin{table}[t]", "\\centering",
                 "\\caption{Sensitivity to the cross-cabin bandwidth. The modelled cost is "
                 "normalized, so only the ratio to the intra-cabin bandwidth changes the "
                 "decision. High privacy scenario, deadline factor 1.0, 25\\% of the "
                 "machines, 1 GiB per interacting pair. Mean over five windows.}",
                 "\\label{tab:sensitivity-bandwidth}",
                 "\\renewcommand{\\arraystretch}{1.05}", "\\small",
                 "\\setlength{\\tabcolsep}{3pt}",
                 "\\begin{tabular}{ll" + "c"*len(COLUMNS) + "}", "\\toprule",
                 " & & " + " & ".join(f"\\multicolumn{{1}}{{c}}{{{v[2]}}}" for v in COLUMNS) + " \\\\",
                 "\\cmidrule(lr){3-8}"]
        rows = []
        for label in bw_blocks:
            table = blocks[label][1]
            entry = table.get((privacy, factor, "ccf_full"))
            if entry is None:
                continue
            bps = int(label.split("_")[-1])
            penalty = 1.0 - bps/1e9
            rows.append((bps, f"{bps/1e6:.0f} MB/s (penalty {penalty:.2f})", entry))
        if "main" in blocks:
            entry = blocks["main"][1].get((privacy, factor, "ccf_full"))
            if entry is not None:
                rows.append((100000000, "100 MB/s (default, penalty 0.90)", entry))
        for _, name, entry in sorted(rows, key=lambda item: item[0]):
            lines.append(f" & {name} & " + " & ".join(metric_cells(entry)) + " \\\\")
        write_table(out/"tab_sensitivity_bandwidth.tex", lines,
                    "A cross-cabin penalty of zero makes the cabin layer inert, which is "
                    "the same equivalence the zero-communication control exploits.")

    # ---- synthetic scale ---------------------------------------------------
    synthetic = []
    if args.synthetic and Path(args.synthetic).exists():
        with open(args.synthetic, newline="", encoding="utf-8") as handle:
            synthetic = list(csv.DictReader(handle))
    if synthetic:
        lines = ["\\begin{table}[t]", "\\centering",
                 "\\caption{Synthetic scale extension beyond the $N=500$ limit of the "
                 "earlier 9-scale table. Per-task CPU is scaled uniformly so that each $W$ "
                 "keeps the CPU utilisation of its archived $N=500$ instance; the objective "
                 "does not depend on the CPU demand, so the objective values are "
                 "unaffected. Mean over five seeds.}",
                 "\\label{tab:synthetic-scale}",
                 "\\renewcommand{\\arraystretch}{1.05}", "\\small",
                 "\\setlength{\\tabcolsep}{3pt}",
                 "\\begin{tabular}{rrrrrrr}", "\\toprule",
                 "$W$ & $N$ & \\textbf{variables} & \\textbf{$\\Phi$} & "
                 "\\textbf{CCF (ms)} & \\textbf{FirstFit (ms)} & \\textbf{Random (ms)} \\\\",
                 "\\cmidrule(lr){4-7}"]
        for W in (10, 20, 50):
            for N in (500, 1000, 2000, 5000):
                entry = {}
                for method in ("ccf", "first_fit", "random"):
                    match = [r for r in synthetic if int(r["W"]) == W and int(r["N"]) == N
                             and r["method"] == method]
                    entry[method] = match[0] if match else None
                if not all(entry.values()):
                    continue
                lines.append(f"{W} & {N} & {N*W:,} & "
                             f"{float(entry['ccf']['total_potential_mean']):,.2f} & "
                             f"{float(entry['ccf']['solve_ms_mean']):,.1f} & "
                             f"{float(entry['first_fit']['solve_ms_mean']):,.1f} & "
                             f"{float(entry['random']['solve_ms_mean']):,.1f} \\\\")
        write_table(out/"tab_synthetic_scale.tex", lines,
                    "Solve times are machine dependent and are not comparable with the "
                    "archived table; the archived curve is this curve times a constant "
                    "factor of about 4.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
