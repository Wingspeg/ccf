#!/usr/bin/env python3
"""Export a bounded temporal train/validation/test sample from SQLite."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
import sqlite3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-split", type=int, default=30000)
    args = parser.parse_args()
    conn = sqlite3.connect(args.db)
    query = """
      WITH ordered AS (
        SELECT *, NTILE(3) OVER (ORDER BY arrival_time, worker_name) AS split_id
        FROM ccf_instances
        WHERE duration_s > 0 AND arrival_time IS NOT NULL
      ), limited AS (
        SELECT *, ROW_NUMBER() OVER (PARTITION BY split_id ORDER BY arrival_time, worker_name) AS split_row
        FROM ordered
      )
      SELECT worker_name, job_name, task_name, machine_id, arrival_time,
             instance_start_time, duration_s,
             arrival_time + MAX(300.0, 2.0 * duration_s) AS deadline_s,
             cpu_request, memory_request_gb, gpu_request, gpu_type,
             cpu_capacity, memory_capacity_gb, gpu_capacity, logical_cabin,
             workload, data_quality_flag,
             CASE split_id WHEN 1 THEN 'train' WHEN 2 THEN 'validation' ELSE 'test' END AS split
      FROM limited WHERE split_row <= ?
      ORDER BY arrival_time, worker_name
    """
    cursor = conn.execute(query, (args.per_split,))
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([column[0] for column in cursor.description])
        writer.writerows(cursor)
    print("rows", conn.execute("SELECT COUNT(*) FROM (" + query + ")", (args.per_split,)).fetchone()[0])
    conn.close()


if __name__ == "__main__":
    main()
