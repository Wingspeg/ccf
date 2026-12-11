#!/usr/bin/env python3
"""Export a complete machine-to-logical-cabin map from the cleaned database."""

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
    args = parser.parse_args()
    conn = sqlite3.connect(args.db)
    rows = conn.execute(
        """
        SELECT m.machine_id, m.gpu_type, m.cpu_capacity, m.memory_capacity_gb,
               m.gpu_capacity,
               COALESCE((SELECT logical_cabin FROM ccf_instances x
                         WHERE x.machine_id = m.machine_id
                           AND x.logical_cabin IS NOT NULL LIMIT 1),
                        'gpu=' || COALESCE(m.gpu_type, 'UNKNOWN') ||
                        '|cpu=' || COALESCE(CAST(m.cpu_capacity AS TEXT), 'UNKNOWN') ||
                        '|mem=' || COALESCE(CAST(m.memory_capacity_gb AS TEXT), 'UNKNOWN') ||
                        '|gpus=' || COALESCE(CAST(m.gpu_capacity AS TEXT), 'UNKNOWN')) AS logical_cabin,
               CASE WHEN EXISTS (SELECT 1 FROM ccf_instances x
                                 WHERE x.machine_id = m.machine_id
                                   AND x.logical_cabin IS NOT NULL)
                    THEN 'trace_derived_machine_spec_v1'
                    ELSE 'capacity_fallback_v1' END AS cabin_source
        FROM machines m ORDER BY m.machine_id
        """
    ).fetchall()
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["machine_id", "gpu_type", "cpu_capacity", "memory_capacity_gb",
                         "gpu_capacity", "logical_cabin", "cabin_source"])
        writer.writerows(rows)
    print("machines", len(rows), "cabins", len({row[5] for row in rows}))
    conn.close()


if __name__ == "__main__":
    main()
