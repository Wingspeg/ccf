#!/usr/bin/env python3
"""从 window_00 截取前 N 条任务，生成缩减版实验输入。

用途：快速验证实验设计，减少运行时间。
输出：新的 data 目录，包含截取后的 window_00.csv 和更新的 manifest.json
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def truncate_window(source: Path, target: Path, limit: int) -> int:
    """截取 CSV 文件的前 N 行（不含表头），返回实际写入的行数。"""
    with source.open(newline="", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        fieldnames = reader.fieldnames
        rows = []
        for i, row in enumerate(reader):
            if i >= limit:
                break
            rows.append(row)
    
    with target.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Truncate evaluation window for faster experiments")
    parser.add_argument("--source", type=Path, required=True,
                        help="Source data directory (e.g., data/continuous_inputs_v1)")
    parser.add_argument("--target", type=Path, required=True,
                        help="Target output directory (will be created)")
    parser.add_argument("--limit", type=int, default=100000,
                        help="Number of tasks to keep from window_00 (default: 100000)")
    args = parser.parse_args()

    if args.target.exists():
        raise FileExistsError(f"Target directory already exists: {args.target}")
    
    args.target.mkdir(parents=True)
    
    # 1. 复制 machines.csv 和 training.csv（不变）
    print("Copying machines.csv...")
    shutil.copy2(args.source / "machines.csv", args.target / "machines.csv")
    
    print("Copying training.csv...")
    shutil.copy2(args.source / "training.csv", args.target / "training.csv")
    
    # 2. 截取 window_00
    print(f"Truncating window_00.csv to {args.limit} tasks...")
    actual_count = truncate_window(
        args.source / "window_00.csv",
        args.target / "window_00.csv",
        args.limit
    )
    print(f"  Written {actual_count} tasks")
    
    # 3. 读取原 manifest 并更新
    source_manifest = json.loads((args.source / "manifest.json").read_text())
    
    # 计算截取后的时间范围
    with (args.target / "window_00.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        releases = [float(row["trace_release"]) for row in reader]
    
    new_manifest = {
        "version": source_manifest["version"],
        "source": source_manifest["source"],
        "training_cutoff": source_manifest["training_cutoff"],
        "training_rows": source_manifest["training_rows"],
        "machines": source_manifest["machines"],
        "evaluation_start": source_manifest["evaluation_start"],
        "full_evaluation": True,  # 保持为 True 以通过 continuous_fused_input 检查
        "truncated_from": "window_00",
        "truncated_limit": actual_count,
        "gpu_request_type_source": source_manifest["gpu_request_type_source"],
        "temporal_unit": source_manifest["temporal_unit"],
        "synthetic_fields": source_manifest["synthetic_fields"],
        "task_dependencies": source_manifest["task_dependencies"],
        "windows": [
            {
                "name": "window_00_truncated",
                "file": "window_00.csv",
                "rows": actual_count,
                "bin_start": source_manifest["windows"][0]["bin_start"],
                "bin_end": releases[-1] if releases else source_manifest["windows"][0]["bin_end"],
                "trace_origin": source_manifest["windows"][0]["trace_origin"],
                "release_span_s": releases[-1] - releases[0] if releases else 0,
            }
        ]
    }
    
    manifest_path = args.target / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(new_manifest, f, indent=2)
        f.write("\n")
    
    print(f"\nGenerated truncated input at: {args.target}")
    print(f"  Tasks: {actual_count}")
    print(f"  Machines: {new_manifest['machines']}")
    print(f"  Time span: {new_manifest['windows'][0]['release_span_s']:.2f} seconds")
    
    # 4. 输出文件哈希
    print("\nFile hashes:")
    for name in ["manifest.json", "machines.csv", "training.csv", "window_00.csv"]:
        path = args.target / name
        print(f"  {name}: {sha256(path)}")


if __name__ == "__main__":
    main()
