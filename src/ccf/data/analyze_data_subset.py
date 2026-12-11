#!/usr/bin/env python3
"""分析数据分布，找出适合论文的子集。"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import csv
import statistics
from collections import Counter
from pathlib import Path


def analyze(csv_path: Path, output_path: Path = None):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    
    print(f"=== 数据字段分析 ===")
    print(f"总任务数: {len(rows)}")
    print(f"字段: {list(rows[0].keys())}")
    
    # GPU 类型分布
    print("\n=== GPU 类型分布 ===")
    gpu_types = Counter(r.get("requested_gpu_type", "N/A") for r in rows)
    for k, v in sorted(gpu_types.items(), key=lambda x: -x[1])[:10]:
        print(f"  {k or '(empty)'}: {v} ({v/len(rows)*100:.1f}%)")
    
    # Workload 分布
    print("\n=== Workload 分布 ===")
    workloads = Counter(r.get("workload", "N/A") for r in rows)
    for k, v in sorted(workloads.items(), key=lambda x: -x[1])[:10]:
        print(f"  {k or '(empty)'}: {v} ({v/len(rows)*100:.1f}%)")
    
    # 安全标签分布
    print("\n=== 安全标签分布 ===")
    security = Counter(r.get("high_security", "N/A") for r in rows)
    for k, v in security.items():
        print(f"  {k}: {v} ({v/len(rows)*100:.1f}%)")
    
    # 资源需求统计
    print("\n=== 资源需求统计 ===")
    cpu_vals = [float(r["cpu"]) for r in rows]
    mem_vals = [float(r["memory"]) for r in rows]
    gpu_vals = [float(r["gpu"]) for r in rows]
    dur_vals = [float(r["duration"]) for r in rows]
    
    print(f"  CPU: min={min(cpu_vals):.2f}, max={max(cpu_vals):.2f}, mean={statistics.mean(cpu_vals):.2f}")
    print(f"  Memory: min={min(mem_vals):.2f}, max={max(mem_vals):.2f}, mean={statistics.mean(mem_vals):.2f}")
    print(f"  GPU: min={min(gpu_vals):.2f}, max={max(gpu_vals):.2f}, mean={statistics.mean(gpu_vals):.2f}")
    print(f"  Duration: min={min(dur_vals):.2f}, max={max(dur_vals):.2f}, mean={statistics.mean(dur_vals):.2f}")
    
    # 任务时长分布
    print("\n=== 任务时长分布 ===")
    dur_buckets = Counter()
    for d in dur_vals:
        if d < 60: dur_buckets["<1min"] += 1
        elif d < 300: dur_buckets["1-5min"] += 1
        elif d < 900: dur_buckets["5-15min"] += 1
        elif d < 3600: dur_buckets["15min-1h"] += 1
        else: dur_buckets[">1h"] += 1
    for k in ["<1min", "1-5min", "5-15min", "15min-1h", ">1h"]:
        v = dur_buckets.get(k, 0)
        print(f"  {k}: {v} ({v/len(rows)*100:.1f}%)")
    
    # 资源需求异常值分析
    print("\n=== 可能的异常值 ===")
    large_cpu = [r for r in rows if float(r["cpu"]) > 50]
    large_mem = [r for r in rows if float(r["memory"]) > 100]
    large_gpu = [r for r in rows if float(r["gpu"]) > 4]
    long_dur = [r for r in rows if float(r["duration"]) > 3600 * 24]  # > 1 day
    
    print(f"  CPU > 50: {len(large_cpu)} tasks")
    print(f"  Memory > 100GB: {len(large_mem)} tasks")
    print(f"  GPU > 4: {len(large_gpu)} tasks")
    print(f"  Duration > 1 day: {len(long_dur)} tasks")
    
    # 适合论文的子集建议
    print("\n=== 适合论文的子集建议 ===")
    
    # 条件1: 有明确 GPU 类型请求
    with_gpu = [r for r in rows if r.get("requested_gpu_type", "").strip()]
    print(f"  有明确 GPU 类型请求: {len(with_gpu)} tasks ({len(with_gpu)/len(rows)*100:.1f}%)")
    
    # 条件2: 资源需求合理（不超过单机容量）
    reasonable = [r for r in rows if 
                  float(r["cpu"]) <= 100 and 
                  float(r["memory"]) <= 500 and 
                  float(r["gpu"]) <= 8]
    print(f"  资源需求合理: {len(reasonable)} tasks ({len(reasonable)/len(rows)*100:.1f}%)")
    
    # 条件3: 时长在合理范围（1分钟 - 1天）
    reasonable_dur = [r for r in rows if 60 <= float(r["duration"]) <= 3600 * 24]
    print(f"  时长合理(1min-1day): {len(reasonable_dur)} tasks ({len(reasonable_dur)/len(rows)*100:.1f}%)")
    
    # 组合条件
    good_subset = [r for r in rows if 
                   float(r["cpu"]) <= 100 and 
                   float(r["memory"]) <= 500 and 
                   float(r["gpu"]) <= 8 and
                   60 <= float(r["duration"]) <= 3600 * 24]
    print(f"  综合筛选后: {len(good_subset)} tasks ({len(good_subset)/len(rows)*100:.1f}%)")
    
    if output_path:
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(good_subset)
        print(f"\n已保存筛选后的数据到: {output_path}")


if __name__ == "__main__":
    import sys
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/continuous_inputs_v1/window_00.csv")
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    analyze(csv_path, output_path)
