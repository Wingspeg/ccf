#!/usr/bin/env python3
"""Add CCF-ready derived features to the cleaned Alibaba v2020 database."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import json
import sqlite3


def add_column(conn, table, column, definition):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(" + table + ")")}
    if column not in columns:
        conn.execute("ALTER TABLE " + table + " ADD COLUMN " + column + " " + definition)


def enrich(conn):
    # These are explicit experimental labels, not labels released by Alibaba.
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS ccf_cabin_policy (
            policy_id TEXT PRIMARY KEY,
            description TEXT NOT NULL,
            source TEXT NOT NULL
        );
        INSERT OR IGNORE INTO ccf_cabin_policy VALUES
          ('gpu_type_capacity_v1',
           'Logical cabin = GPU type plus machine CPU, memory, and GPU capacity.',
           'Derived from pai_machine_spec; not a physical or geographic cabin.'),
          ('security_scenario_v1',
           'Security levels are experiment scenarios and are not observed trace labels.',
           'User-defined CCF policy; do not interpret as Alibaba ground truth.');

        CREATE TABLE IF NOT EXISTS ccf_security_scenarios (
            scenario_id TEXT PRIMARY KEY,
            rule TEXT NOT NULL,
            interpretation TEXT NOT NULL
        );
        INSERT OR IGNORE INTO ccf_security_scenarios VALUES
          ('uniform_low', 'security_level = 1 for every instance', 'stress scheduling without security filtering'),
          ('workload_tiered', 'known workload tags receive level 3; unknown workloads receive level 1', 'controlled workload-sensitive scenario'),
          ('mixed_random_seeded', 'levels 1/2/3 sampled with a fixed seed', 'sensitivity scenario, not ground truth');
        """
    )

    for column, definition in [
        ("task_instance_count", "REAL"),
        ("job_task_count", "INTEGER"),
        ("job_instance_count", "INTEGER"),
        ("job_duration_s", "REAL"),
        ("cpu_request_fraction", "REAL"),
        ("gpu_request_fraction", "REAL"),
        ("memory_request_fraction", "REAL"),
        ("cpu_usage_fraction", "REAL"),
        ("gpu_usage_fraction", "REAL"),
        ("machine_load_fraction", "REAL"),
        ("logical_cabin_source", "TEXT"),
        ("data_quality_flag", "TEXT"),
    ]:
        add_column(conn, "ccf_instances", column, definition)

    conn.execute(
        """
        UPDATE ccf_instances
        SET task_instance_count = (
                SELECT instance_count FROM tasks t
                WHERE t.job_name = ccf_instances.job_name
                  AND t.task_name = ccf_instances.task_name
            ),
            job_task_count = (
                SELECT COUNT(*) FROM tasks t WHERE t.job_name = ccf_instances.job_name
            ),
            job_instance_count = (
                SELECT COUNT(*) FROM instances i WHERE i.job_name = ccf_instances.job_name
            ),
            job_duration_s = (
                SELECT completion_time - arrival_time FROM jobs j
                WHERE j.job_name = ccf_instances.job_name
            ),
            cpu_request_fraction = CASE WHEN cpu_capacity > 0 THEN cpu_request / cpu_capacity END,
            gpu_request_fraction = CASE WHEN gpu_capacity > 0 THEN gpu_request / gpu_capacity END,
            memory_request_fraction = CASE WHEN memory_capacity_gb > 0 THEN memory_request_gb / memory_capacity_gb END,
            cpu_usage_fraction = CASE WHEN cpu_capacity > 0 THEN cpu_usage / cpu_capacity END,
            gpu_usage_fraction = CASE WHEN gpu_capacity > 0 THEN gpu_util / (100.0 * gpu_capacity) END,
            machine_load_fraction = CASE WHEN cpu_capacity > 0 THEN machine_load_1m / cpu_capacity END,
            logical_cabin = COALESCE(
                logical_cabin,
                'gpu=' || COALESCE(gpu_type, 'UNKNOWN') ||
                '|cpu=' || COALESCE(CAST(cpu_capacity AS TEXT), 'UNKNOWN') ||
                '|mem=' || COALESCE(CAST(memory_capacity_gb AS TEXT), 'UNKNOWN') ||
                '|gpus=' || COALESCE(CAST(gpu_capacity AS TEXT), 'UNKNOWN')
            ),
            logical_cabin_source = 'derived_machine_spec_v1',
            data_quality_flag = CASE
                WHEN duration_s <= 0 THEN 'zero_duration'
                WHEN cpu_request IS NULL OR memory_request_gb IS NULL THEN 'missing_request'
                WHEN cpu_usage IS NULL AND machine_cpu_util IS NULL THEN 'missing_usage_metrics'
                WHEN workload IS NULL OR workload = '' THEN 'missing_workload_tag'
                ELSE 'complete_for_core_features'
            END
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ccf_cabin ON ccf_instances(logical_cabin)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ccf_quality ON ccf_instances(data_quality_flag)")
    conn.commit()


def summary(conn):
    return {
        "rows": conn.execute("SELECT COUNT(*) FROM ccf_instances").fetchone()[0],
        "logical_cabins": conn.execute("SELECT COUNT(DISTINCT logical_cabin) FROM ccf_instances").fetchone()[0],
        "quality_flags": dict(conn.execute(
            "SELECT data_quality_flag, COUNT(*) FROM ccf_instances GROUP BY data_quality_flag"
        ).fetchall()),
        "security_levels_observed": False,
        "security_scenarios": [row[0] for row in conn.execute(
            "SELECT scenario_id FROM ccf_security_scenarios ORDER BY scenario_id"
        )],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    args = parser.parse_args()
    conn = sqlite3.connect(args.db, timeout=120)
    try:
        enrich(conn)
        result = summary(conn)
        with open(args.db + ".enrichment.json", "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
