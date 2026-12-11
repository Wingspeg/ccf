import csv
import os

path = os.path.expanduser("~/tjccf/results/paper_final_30000/paper_tables/summary_mean_std_ci95.csv")
rows = list(csv.DictReader(open(path, encoding="utf-8")))
print("rows", len(rows))
for split in sorted({r["split"] for r in rows}):
    for factor in sorted({r["deadline_factor"] for r in rows}):
        print("\n===", split, factor, "===")
        for r in rows:
            if r["split"] != split or r["deadline_factor"] != factor:
                continue
            def x(key):
                value = r.get(key, "")
                return "NA" if value in ("", "None") else f"{float(value):.6f}"
            print(f"{r['method']:15s} n={r['n']} obj={x('mean_canonical_objective_mean')} "
                  f"sd={x('mean_canonical_objective_std')} viol={x('deadline_violation_rate_mean')} "
                  f"succ={x('schedule_success_rate_mean')} flow={x('mean_flow_time_mean')} "
                  f"time={x('elapsed_seconds_mean')}")
print("\n=== sanity ===")
for r in rows:
    if r["n"] != "5":
        print("BAD_N", r)
    for key in ("schedule_success_rate_mean", "deadline_violation_rate_mean"):
        value = r.get(key, "")
        if value not in ("", "None") and not 0 <= float(value) <= 1:
            print("BAD_RATE", r["split"], r["deadline_factor"], r["method"], key, value)
