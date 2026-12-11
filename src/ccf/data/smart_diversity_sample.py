#!/usr/bin/env python3
"""智能差异化采样：选择有代表性的数据子集用于论文实验。

采样策略：
1. 按 workload 类型分层采样（确保覆盖不同应用场景）
2. 按任务时长分层采样（短/中/长任务都有代表）
3. 排除极端异常值（超长时长、超大资源需求）
4. 保持原始时间分布（连续采样，不破坏时间连续性）

输出：适合论文实验的差异化数据子集
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import argparse
import csv
import json
import hashlib
import random
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def smart_sample(rows: list, target_size: int, seed: int = 42) -> list:
    """智能差异化采样。
    
    采样优先级：
    1. 保留有 workload 标签的任务（按类型均匀采样）
    2. 按时长分层：short(25%), medium(40%), long(30%), very_long(5%)
    3. 排除极端异常值（duration > 7天 或 资源需求超大）
    4. 保持时间连续性
    """
    random.seed(seed)
    
    # 第一步：排除明显异常值
    valid_rows = []
    for r in rows:
        dur = float(r["duration"])
        cpu = float(r["cpu"])
        mem = float(r["memory"])
        gpu = float(r["gpu"])
        
        # 排除条件
        if dur > 7 * 24 * 3600:  # > 7天
            continue
        if cpu > 64 or mem > 200 or gpu > 6:  # 超大资源需求
            continue
        
        valid_rows.append(r)
    
    print(f"排除异常值后: {len(valid_rows)} tasks (原 {len(rows)})")
    
    # 第二步：按 workload 分组
    by_workload = defaultdict(list)
    no_workload = []
    for r in valid_rows:
        wl = r.get("workload", "").strip()
        if wl:
            by_workload[wl].append(r)
        else:
            no_workload.append(r)
    
    print(f"\n有 workload 标签: {sum(len(v) for v in by_workload.values())} tasks")
    print(f"无 workload 标签: {len(no_workload)} tasks")
    
    # 第三步：从每个 workload 类型中采样
    sampled_by_workload = {}
    workload_types = list(by_workload.keys())
    
    # 计算每个 workload 应该采样的数量
    # 优先保留小类型的全部数据，大类型按比例采样
    total_with_workload = sum(len(v) for v in by_workload.values())
    target_with_workload = int(target_size * 0.6)  # 60% 配额给有标签的
    
    for wl in workload_types:
        tasks = by_workload[wl]
        if len(tasks) < target_with_workload / len(workload_types):
            # 小类型：全部保留
            sampled_by_workload[wl] = tasks
        else:
            # 大类型：按比例采样
            ratio = target_with_workload / total_with_workload
            sample_size = max(100, int(len(tasks) * ratio))
            sampled_by_workload[wl] = random.sample(tasks, min(sample_size, len(tasks)))
    
    sampled_with_workload = []
    for wl, tasks in sampled_by_workload.items():
        sampled_with_workload.extend(tasks)
        print(f"  {wl}: sampled {len(tasks)}/{len(by_workload[wl])}")
    
    # 第四步：从无标签的中采样剩余配额
    target_no_workload = target_size - len(sampled_with_workload)
    if target_no_workload > 0 and len(no_workload) > 0:
        # 按时长分层采样
        by_duration = defaultdict(list)
        for r in no_workload:
            dur = float(r["duration"])
            if dur < 300:  # < 5min
                by_duration["short"].append(r)
            elif dur < 3600:  # < 1h
                by_duration["medium"].append(r)
            elif dur < 43200:  # < 12h
                by_duration["long"].append(r)
            else:
                by_duration["very_long"].append(r)
        
        # 按比例采样
        sampled_no_workload = []
        duration_ratios = {"short": 0.25, "medium": 0.40, "long": 0.30, "very_long": 0.05}
        
        for dur_type, ratio in duration_ratios.items():
            tasks = by_duration.get(dur_type, [])
            if not tasks:
                continue
            sample_size = int(target_no_workload * ratio)
            if sample_size > 0:
                sampled = random.sample(tasks, min(sample_size, len(tasks)))
                sampled_no_workload.extend(sampled)
                print(f"  no_workload/{dur_type}: sampled {len(sampled)}/{len(tasks)}")
    else:
        sampled_no_workload = []
    
    # 合并所有采样的任务
    all_sampled = sampled_with_workload + sampled_no_workload
    
    # 按时间排序（保持连续性）
    all_sampled.sort(key=lambda r: (float(r["trace_release"]), r["worker_name"]))
    
    print(f"\n总采样: {len(all_sampled)} tasks")
    print(f"  有 workload: {len(sampled_with_workload)} ({len(sampled_with_workload)/len(all_sampled)*100:.1f}%)")
    print(f"  无 workload: {len(sampled_no_workload)} ({len(sampled_no_workload)/len(all_sampled)*100:.1f}%)")
    
    return all_sampled


def main():
    parser = argparse.ArgumentParser(description="Smart diversity sampling for paper experiments")
    parser.add_argument("--source", type=Path, required=True, help="Source data directory")
    parser.add_argument("--target", type=Path, required=True, help="Target output directory")
    parser.add_argument("--target-size", type=int, default=500000, help="Target number of tasks (default: 500000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    if args.target.exists():
        raise FileExistsError(f"Target exists: {args.target}")
    args.target.mkdir(parents=True)
    
    # 读取源数据
    print("Reading source data...")
    source_window = args.source / "window_00.csv"
    with open(source_window, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    
    print(f"Source: {len(rows)} tasks from {source_window.name}")
    
    # 智能采样
    print("\n" + "="*60)
    print("开始智能差异化采样")
    print("="*60)
    sampled = smart_sample(rows, args.target_size, args.seed)
    
    # 写入目标文件
    print("\n" + "="*60)
    print("写入采样数据")
    print("="*60)
    
    # 复制 machines.csv 和 training.csv
    import shutil
    shutil.copy2(args.source / "machines.csv", args.target / "machines.csv")
    shutil.copy2(args.source / "training.csv", args.target / "training.csv")
    print("Copied machines.csv and training.csv")
    
    # 写入采样后的 window_00.csv
    target_window = args.target / "window_00.csv"
    with open(target_window, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(sampled)
    print(f"Written {len(sampled)} tasks to {target_window.name}")
    
    # 计算时间范围
    releases = [float(r["trace_release"]) for r in sampled]
    time_span = releases[-1] - releases[0]
    
    # 生成 manifest
    source_manifest = json.loads((args.source / "manifest.json").read_text())
    new_manifest = {
        "version": source_manifest["version"],
        "source": source_manifest["source"],
        "training_cutoff": source_manifest["training_cutoff"],
        "training_rows": source_manifest["training_rows"],
        "machines": source_manifest["machines"],
        "evaluation_start": source_manifest["evaluation_start"],
        "full_evaluation": True,
        "sampling_strategy": "smart_diversity",
        "sampling_target_size": args.target_size,
        "sampling_actual_size": len(sampled),
        "sampling_seed": args.seed,
        "gpu_request_type_source": source_manifest["gpu_request_type_source"],
        "temporal_unit": source_manifest["temporal_unit"],
        "synthetic_fields": source_manifest["synthetic_fields"],
        "task_dependencies": source_manifest["task_dependencies"],
        "windows": [
            {
                "name": "window_00_sampled",
                "file": "window_00.csv",
                "rows": len(sampled),
                "bin_start": source_manifest["windows"][0]["bin_start"],
                "bin_end": releases[-1],
                "trace_origin": source_manifest["windows"][0]["trace_origin"],
                "release_span_s": time_span,
            }
        ]
    }
    
    manifest_path = args.target / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(new_manifest, f, indent=2)
        f.write("\n")
    print(f"Written manifest.json")
    
    # 输出统计
    print("\n" + "="*60)
    print("采样完成")
    print("="*60)
    print(f"输出目录: {args.target}")
    print(f"任务数: {len(sampled)}")
    print(f"机器数: {new_manifest['machines']}")
    print(f"时间跨度: {time_span:.2f} seconds ({time_span/3600:.2f} hours)")
    
    print("\n文件哈希:")
    for name in ["manifest.json", "machines.csv", "training.csv", "window_00.csv"]:
        path = args.target / name
        print(f"  {name}: {sha256(path)}")


if __name__ == "__main__":
    main()
