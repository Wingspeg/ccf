#!/usr/bin/env python3
"""分析数据差异化特征，帮助选择有代表性的子集。"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def analyze_diversity(csv_path: Path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    
    print(f"总任务数: {len(rows)}")
    
    # 1. 按 workload 分组分析
    print("\n" + "="*60)
    print("按 workload 分组分析")
    print("="*60)
    by_workload = defaultdict(list)
    for r in rows:
        wl = r.get("workload", "") or "unknown"
        by_workload[wl].append(r)
    
    for wl, tasks in sorted(by_workload.items(), key=lambda x: -len(x[1]))[:8]:
        if not tasks or wl == "unknown":
            continue
        cpus = [float(t["cpu"]) for t in tasks]
        mems = [float(t["memory"]) for t in tasks]
        gpus = [float(t["gpu"]) for t in tasks]
        durs = [float(t["duration"]) for t in tasks]
        
        print(f"\n{wl} ({len(tasks)} tasks, {len(tasks)/len(rows)*100:.1f}%):")
        print(f"  CPU: mean={statistics.mean(cpus):.1f}, median={statistics.median(cpus):.1f}, range=[{min(cpus):.1f}, {max(cpus):.1f}]")
        print(f"  Memory: mean={statistics.mean(mems):.1f}, median={statistics.median(mems):.1f}, range=[{min(mems):.1f}, {max(mems):.1f}]")
        print(f"  GPU: mean={statistics.mean(gpus):.2f}, median={statistics.median(gpus):.2f}, range=[{min(gpus):.2f}, {max(gpus):.2f}]")
        print(f"  Duration: mean={statistics.mean(durs):.0f}s ({statistics.mean(durs)/60:.1f}min), median={statistics.median(durs):.0f}s")
    
    # 2. 按 GPU 类型分组
    print("\n" + "="*60)
    print("按 GPU 类型分组")
    print("="*60)
    by_gpu = defaultdict(list)
    for r in rows:
        gpu = r.get("requested_gpu_type", "") or "unspecified"
        by_gpu[gpu].append(r)
    
    for gpu, tasks in sorted(by_gpu.items(), key=lambda x: -len(x[1])):
        print(f"{gpu}: {len(tasks)} tasks ({len(tasks)/len(rows)*100:.1f}%)")
    
    # 3. 按任务时长分桶
    print("\n" + "="*60)
    print("按任务时长分桶")
    print("="*60)
    dur_buckets = {
        "short (<5min)": [],
        "medium (5min-1h)": [],
        "long (1h-12h)": [],
        "very_long (>12h)": []
    }
    for r in rows:
        d = float(r["duration"])
        if d < 300:
            dur_buckets["short (<5min)"].append(r)
        elif d < 3600:
            dur_buckets["medium (5min-1h)"].append(r)
        elif d < 43200:
            dur_buckets["long (1h-12h)"].append(r)
        else:
            dur_buckets["very_long (>12h)"].append(r)
    
    for name, tasks in dur_buckets.items():
        print(f"{name}: {len(tasks)} tasks ({len(tasks)/len(rows)*100:.1f}%)")
    
    # 4. 按资源需求分桶
    print("\n" + "="*60)
    print("按资源需求特征分桶")
    print("="*60)
    
    # CPU 需求
    cpu_buckets = {"low (<4)": 0, "medium (4-16)": 0, "high (>16)": 0}
    for r in rows:
        cpu = float(r["cpu"])
        if cpu < 4:
            cpu_buckets["low (<4)"] += 1
        elif cpu <= 16:
            cpu_buckets["medium (4-16)"] += 1
        else:
            cpu_buckets["high (>16)"] += 1
    print("\nCPU 需求分布:")
    for name, count in cpu_buckets.items():
        print(f"  {name}: {count} tasks ({count/len(rows)*100:.1f}%)")
    
    # Memory 需求
    mem_buckets = {"low (<16GB)": 0, "medium (16-64GB)": 0, "high (>64GB)": 0}
    for r in rows:
        mem = float(r["memory"])
        if mem < 16:
            mem_buckets["low (<16GB)"] += 1
        elif mem <= 64:
            mem_buckets["medium (16-64GB)"] += 1
        else:
            mem_buckets["high (>64GB)"] += 1
    print("\nMemory 需求分布:")
    for name, count in mem_buckets.items():
        print(f"  {name}: {count} tasks ({count/len(rows)*100:.1f}%)")
    
    # GPU 需求
    gpu_buckets = {"low (<0.5)": 0, "medium (0.5-2)": 0, "high (>2)": 0}
    for r in rows:
        gpu = float(r["gpu"])
        if gpu < 0.5:
            gpu_buckets["low (<0.5)"] += 1
        elif gpu <= 2:
            gpu_buckets["medium (0.5-2)"] += 1
        else:
            gpu_buckets["high (>2)"] += 1
    print("\nGPU 需求分布:")
    for name, count in gpu_buckets.items():
        print(f"  {name}: {count} tasks ({count/len(rows)*100:.1f}%)")
    
    # 5. 建议的差异化采样策略
    print("\n" + "="*60)
    print("建议的差异化采样策略")
    print("="*60)
    print("""
为了体现差异化，建议按以下维度进行分层采样：

1. 按 workload 类型（如果有标签）
   - bert, ctr, inception, graphlearn, nmt 等
   - 每种类型采样一定数量

2. 按任务时长
   - short (<5min): 采样 20%
   - medium (5min-1h): 采样 30%
   - long (1h-12h): 采样 30%
   - very_long (>12h): 采样 20% 或排除

3. 按资源需求强度
   - low/medium/high 各采样一定比例

4. 按 GPU 类型请求（如果有）
   - V100, P100, T4 等各采样一定数量

这样可以确保数据子集覆盖不同类型的工作负载和调度场景。
""")


if __name__ == "__main__":
    import sys
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/continuous_inputs_v1/window_00.csv")
    analyze_diversity(csv_path)
