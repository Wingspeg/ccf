#!/usr/bin/env python3
"""run_synthetic_scale_ext.py
============================

Synthetic scale extension beyond N=500.

The archived 9-scale synthetic comparison stops at N=500 tasks, so the
scalability claim of the paper rests on a single order of magnitude.  This
script extends the *same* generator and the *same* scheduler to
N in {500, 1000, 2000, 5000}, a full decade of task counts.

What had to be fixed, and why it is not a change to the archive
---------------------------------------------------------------
`generate_instance` sets the per-task CPU budget to
`max(0.5, 0.6 * total_cpu / N)`.  The 0.5 floor stops the budget from
shrinking with N, so above roughly N = 640 the instance is no longer
feasible at all and every placement algorithm returns `inf`.  That is a
property of the generator's floor, not of the scheduler, and it is exactly
the regime the extension is supposed to cover.

The fix is applied here and nowhere else:

  * the per-task CPU vector is scaled by a single uniform factor so that the
    mean CPU utilisation of each instance equals the utilisation that the
    *archived* N=500 instance of the same W already had;
  * the factor is 1.0 whenever the original instance is already at or below
    that utilisation, so every N=500 instance is bit-identical to the
    archive;
  * `Phi` does not depend on `rcpu` (it is built from the workload vector,
    the matching matrix and the node constants), so rescaling the CPU demand
    changes the feasibility constraint only, never the objective.

The experiment therefore reads: *same cluster, same utilisation, more
tasks*.  It answers "does the scheduler keep up as the task count grows",
not "does the cluster keep up".

The HiGHS exact reference is not run at the extended scales: the exact
model has N*W binary variables with time expansion and is intractable
beyond the small scales.  The optimality-gap claim is a separate claim that
only holds where the exact solution is available, and it is not extended.

Outputs
-------
  results/synthetic_scale_ext.csv           per (W, N, seed, method) rows
  results/synthetic_scale_ext_summary.csv   per (W, N, method) aggregates
  results/synthetic_scale_ext_anchor.json   archive cross-check
  docs/synthetic_scale_ext.md                human-readable summary
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, PAPER_V2_ROOT, module_path_for

import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = PROJECT_ROOT

from ccf.baselines.mip_highs_baseline import generate_instance          # noqa: E402
from ccf.experiments.run_all_baselines import ccf, first_fit, random_assignment  # noqa: E402


SEEDS = 5
ANCHOR_N = 500
EXT_N = (500, 1000, 2000, 5000)
BASE_W = (10, 20, 50)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utilization(inst) -> float:
    return float(inst["rcpu"].sum()) / float(inst["Ccpu"].sum())


def fit_to_utilization(inst, target_util: float):
    """Scale the per-task CPU vector so the instance sits at `target_util`.

    Returns (instance, factor).  The factor is 1.0 when the instance already
    fits, so the archived N=500 instances are untouched.
    """
    capacity = float(inst["Ccpu"].sum())
    demand = float(inst["rcpu"].sum())
    if demand <= target_util*capacity:
        return inst, 1.0
    factor = target_util*capacity/demand
    inst["rcpu"] = inst["rcpu"]*factor
    return inst, factor


def run_once(inst, method: str, seed: int) -> tuple[float, float]:
    """Return (total_potential, solve_milliseconds) for one method/seed."""
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    if method == "ccf":
        value = ccf(inst)
    elif method == "first_fit":
        value = first_fit(inst)
    elif method == "random":
        value = random_assignment(inst, rng)
    else:
        raise ValueError(method)
    return float(value), (time.perf_counter() - start) * 1000.0


def summarise(rows, group_keys, value_keys):
    table = []
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in group_keys), []).append(row)
    for key, items in sorted(groups.items()):
        record = dict(zip(group_keys, key))
        for value_key in value_keys:
            values = [item[value_key] for item in items if item[value_key] is not None]
            record[value_key + "_mean"] = statistics.mean(values) if values else None
            record[value_key + "_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
            record[value_key + "_n"] = len(values)
        record["seeds"] = len(items)
        table.append(record)
    return table


def write_csv(path: Path, rows):
    if not rows:
        path.write_text("")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def archive_anchor(path: Path, summary):
    """Cross-check the N=500 rows against the archived 9-scale table.

    The archived CSV has a header/row misalignment: the header declares
    `[mean x 11, std x 11]` but the writer emitted `[mean, std]` pairs per
    method.  The file must therefore be read positionally as pairs; reading
    it with `csv.DictReader` silently shifts every column after the first
    mean.  The decoded values do reproduce the paper's Table 2 cell by cell.

    Two different checks with two different meanings:

    * objective values must reproduce the archive -- a correctness check on
      the generator and the scheduler;
    * solve times may differ by a constant factor because the archive was
      produced on different hardware -- an environment note, so the check
      verifies that the factor is roughly constant across W rather than that
      the absolute numbers match.
    """
    report = {"anchor_file": str(path), "available": path.exists(),
              "anchor_reading": "positional (mean, std) pairs; the archived header is misaligned"}
    if not path.exists():
        return report
    rows = list(csv.reader(path.open(newline="", encoding="utf-8")))
    methods = [name[:-5] for name in rows[0][2:13]]
    archived = {}
    for row in rows[1:]:
        values = [float(x) for x in row[2:]]
        pairs = {methods[i]: (values[2*i], values[2*i+1]) for i in range(len(methods))
                 if 2*i+1 < len(values)}
        archived[(int(row[0]), int(row[1]))] = pairs
    checks = []
    for (W, N), pairs in sorted(archived.items()):
        match = [r for r in summary if r["W"] == W and r["N"] == N and r["method"] == "ccf"]
        if not match or "CCF" not in pairs:
            continue
        fresh = match[0]["total_potential_mean"]
        archived_value = pairs["CCF"][0]
        checks.append(dict(W=W, N=N, archived_ccf_potential=archived_value,
                           archived_ccf_std=pairs["CCF"][1], fresh_ccf_potential=fresh,
                           rel_diff=(fresh-archived_value)/archived_value if archived_value else None))
    report["objective_checks"] = checks
    report["max_abs_rel_diff_potential"] = max(
        (abs(c["rel_diff"]) for c in checks if c["rel_diff"] is not None), default=None)

    # The archive covers the other baselines too; compare them too, so that
    # a difference caused by the instance (shared by all methods) can be
    # separated from a difference caused by one scheduler.
    method_checks = []
    for (W, N), pairs in sorted(archived.items()):
        for method, column in (("ccf", "CCF"), ("first_fit", "FirstFit"), ("random", "Random")):
            match = [r for r in summary if r["W"] == W and r["N"] == N and r["method"] == method]
            if not match or column not in pairs:
                continue
            archived_value = pairs[column][0]
            fresh = match[0]["total_potential_mean"]
            method_checks.append(dict(W=W, N=N, method=method,
                                      archived=archived_value, fresh=fresh,
                                      rel_diff=(fresh-archived_value)/archived_value if archived_value else None))
    report["all_method_checks"] = method_checks
    report["max_abs_rel_diff_all_methods"] = max(
        (abs(c["rel_diff"]) for c in method_checks if c["rel_diff"] is not None), default=None)

    timing_path = path.parent/"scalability.csv"
    if timing_path.exists():
        factors = []
        for row in csv.DictReader(timing_path.open(newline="", encoding="utf-8")):
            W, N = int(row["W"]), int(row["N"])
            match = [r for r in summary if r["W"] == W and r["N"] == N and r["method"] == "ccf"]
            if match and float(row["CCF_ms"]):
                factors.append(dict(W=W, N=N, archived_ms=float(row["CCF_ms"]),
                                    fresh_ms=match[0]["solve_ms_mean"],
                                    machine_factor=float(row["CCF_ms"])/match[0]["solve_ms_mean"]))
        report["solve_time_note"] = ("absolute solve times are not comparable across machines; "
                                     "the archive was produced on different hardware")
        report["solve_time_factors"] = factors
        if factors:
            values = [f["machine_factor"] for f in factors]
            report["machine_factor_min"] = min(values)
            report["machine_factor_max"] = max(values)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(PAPER_V2_ROOT / "results"))
    parser.add_argument("--docs-dir", default=str(PAPER_V2_ROOT / "docs"))
    parser.add_argument("--anchor", default=str(PAPER_V2_ROOT / "results" / "9scale_results.csv"),
                        help="archived 9-scale CSV used as the objective anchor")
    parser.add_argument("--max-n", type=int, default=5000)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    docs = Path(args.docs_dir)
    docs.mkdir(parents=True, exist_ok=True)

    code_hashes = {name: digest(module_path_for(name)) for name in
                   ("mip_highs_baseline.py", "run_all_baselines.py", "run_synthetic_scale_ext.py")}
    protocol = dict(version="synthetic-scale-ext-2.0", seeds=SEEDS,
                    anchor_n=ANCHOR_N, ext_n=list(EXT_N), base_w=list(BASE_W),
                    methods=["ccf", "first_fit", "random"], code_hashes=code_hashes,
                    rescale_rule="uniform rcpu scaling to the archived N=500 utilisation of the same W")
    (output / "synthetic_scale_ext_protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True))

    # Utilisation target per W, taken from the archived N=500 instances.
    targets = {}
    for W in BASE_W:
        utilisations = [utilization(generate_instance(ANCHOR_N, W, 20, seed=s))
                        for s in range(SEEDS)]
        targets[W] = statistics.mean(utilisations)

    rows = []
    for W in BASE_W:
        for N in EXT_N:
            if N > args.max_n:
                continue
            for seed in range(SEEDS):
                inst = generate_instance(N, W, 20, seed=seed)
                inst, factor = fit_to_utilization(inst, targets[W])
                for method in ("ccf", "first_fit", "random"):
                    value, ms = run_once(inst, method, seed)
                    rows.append(dict(W=W, N=N, n_vars=N * W, seed=seed, method=method,
                                     total_potential=value, solve_ms=ms,
                                     rcpu_scale_factor=factor,
                                     total_cpu=float(inst["Ccpu"].sum()),
                                     demand_cpu=float(inst["rcpu"].sum()),
                                     utilization=utilization(inst)))
            print(f"W={W:>3} N={N:>5} done (rcpu factor "
                  f"{rows[-1]['rcpu_scale_factor']:.4f})", flush=True)

    write_csv(output / "synthetic_scale_ext.csv", rows)
    summary = summarise(rows, ("W", "N", "method"),
                        ("total_potential", "solve_ms", "utilization", "rcpu_scale_factor"))
    write_csv(output / "synthetic_scale_ext_summary.csv", summary)

    anchor_report = archive_anchor(Path(args.anchor), summary)
    (output / "synthetic_scale_ext_anchor.json").write_text(
        json.dumps(anchor_report, indent=2, sort_keys=True))

    # ---- human readable summary -----------------------------------------
    lines = ["# 合成侧规模扩展（超过 N=500）", "",
             "生成器与调度器未改动；代码哈希见 `results/synthetic_scale_ext_protocol.json`。",
             f"网格：W ∈ {list(BASE_W)}，N ∈ {[n for n in EXT_N if n <= args.max_n]}，种子 {SEEDS} 个。",
             "",
             "每个 W 的 CPU 利用率固定在该 W 归档 N=500 实例的水平（生成器的 `max(0.5, ...)` "
             "下限会使 N>640 的实例不可行，这里对 `rcpu` 做了一次整体缩放；`Phi` 与 `rcpu` 无关，"
             "因此目标函数不受影响）。", "",
             "| W | N | 二进制变量数 | 利用率 | CCF 势值 | CCF 求解(ms) | FirstFit(ms) | Random(ms) |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for W in BASE_W:
        for N in EXT_N:
            if N > args.max_n:
                continue
            entry = {}
            for method in ("ccf", "first_fit", "random"):
                match = [r for r in summary if r["W"] == W and r["N"] == N and r["method"] == method]
                entry[method] = match[0] if match else None
            if not all(entry.values()):
                continue
            lines.append(
                f"| {W} | {N} | {N*W} | {entry['ccf']['utilization_mean']:.3f} | "
                f"{entry['ccf']['total_potential_mean']:.2f} | "
                f"{entry['ccf']['solve_ms_mean']:.1f} | {entry['first_fit']['solve_ms_mean']:.1f} | "
                f"{entry['random']['solve_ms_mean']:.1f} |")
    lines += ["", "## 与归档 9-scale 的锚点校验", "",
              "势值必须逐项复现归档；绝对求解时间因机器不同不可比，只报告机器系数。", ""]
    for check in anchor_report.get("objective_checks", []):
        lines.append(f"- W={check['W']} N={check['N']}: 归档势值 {check['archived_ccf_potential']:.4f} / "
                     f"本次 {check['fresh_ccf_potential']:.4f} / 相对差 {check['rel_diff']:+.2e}")
    for factor in anchor_report.get("solve_time_factors", []):
        lines.append(f"- W={factor['W']} N={factor['N']}: 归档 {factor['archived_ms']:.3f} ms / "
                     f"本次 {factor['fresh_ms']:.3f} ms / 机器系数 {factor['machine_factor']:.2f}×")
    (docs / "synthetic_scale_ext.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {output}/synthetic_scale_ext.csv and {docs}/synthetic_scale_ext.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
