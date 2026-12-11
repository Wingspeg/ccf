#!/usr/bin/env python3
"""Construct CCF graph tables and replayable scheduling inputs."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import csv
import json
import os
import sqlite3


def build(conn, sample_limit):
    conn.executescript(
        """
        DROP TABLE IF EXISTS ccf_graph_nodes;
        DROP TABLE IF EXISTS ccf_graph_edges;
        DROP TABLE IF EXISTS ccf_schedule_inputs;
        CREATE TABLE ccf_graph_nodes (
            node_id TEXT PRIMARY KEY,
            node_type TEXT NOT NULL,
            source_id TEXT NOT NULL,
            gpu_type TEXT,
            cpu_capacity REAL,
            memory_capacity_gb REAL,
            gpu_capacity REAL,
            logical_cabin TEXT,
            workload TEXT,
            cpu_request REAL,
            memory_request_gb REAL,
            gpu_request REAL,
            arrival_time REAL,
            duration_s REAL
        );
        CREATE TABLE ccf_graph_edges (
            src_id TEXT NOT NULL,
            dst_id TEXT NOT NULL,
            edge_type TEXT NOT NULL,
            weight REAL,
            PRIMARY KEY (src_id, dst_id, edge_type)
        );
        CREATE TABLE ccf_schedule_inputs (
            sample_id INTEGER PRIMARY KEY,
            worker_name TEXT NOT NULL,
            job_name TEXT NOT NULL,
            task_name TEXT NOT NULL,
            machine_id TEXT NOT NULL,
            release_time REAL NOT NULL,
            observed_start_time REAL,
            duration_s REAL NOT NULL,
            deadline_s REAL,
            deadline_source TEXT NOT NULL,
            cpu_request REAL,
            memory_request_gb REAL,
            gpu_request REAL,
            gpu_type TEXT,
            cpu_capacity REAL,
            memory_capacity_gb REAL,
            gpu_capacity REAL,
            logical_cabin TEXT,
            workload TEXT,
            data_quality_flag TEXT,
            split TEXT NOT NULL
        );
        CREATE INDEX idx_graph_nodes_type ON ccf_graph_nodes(node_type);
        CREATE INDEX idx_graph_edges_type ON ccf_graph_edges(edge_type);
        CREATE INDEX idx_schedule_release ON ccf_schedule_inputs(release_time);
        CREATE INDEX idx_schedule_machine ON ccf_schedule_inputs(machine_id);
        """
    )

    conn.execute(
        """
        INSERT INTO ccf_graph_nodes
        SELECT 'machine:' || machine_id, 'machine', machine_id, gpu_type,
               cpu_capacity, memory_capacity_gb, gpu_capacity, NULL, NULL,
               NULL, NULL, NULL, NULL, NULL
        FROM machines
        """
    )
    conn.execute(
        """
        INSERT INTO ccf_graph_nodes
        SELECT DISTINCT 'cabin:' || logical_cabin, 'cabin', logical_cabin,
               NULL, NULL, NULL, NULL, logical_cabin, NULL,
               NULL, NULL, NULL, NULL, NULL
        FROM ccf_instances WHERE logical_cabin IS NOT NULL
        """
    )
    conn.execute(
        """
        INSERT INTO ccf_graph_nodes
        SELECT DISTINCT 'job:' || job_name, 'job', job_name,
               NULL, NULL, NULL, NULL, NULL, NULL,
               NULL, NULL, NULL, MIN(arrival_time), MAX(job_duration_s)
        FROM ccf_instances GROUP BY job_name
        """
    )
    conn.execute(
        """
        INSERT INTO ccf_graph_nodes
        SELECT DISTINCT 'task:' || job_name || ':' || task_name, 'task',
               job_name || ':' || task_name, gpu_type, NULL, NULL, NULL,
               NULL, workload, cpu_request, memory_request_gb, gpu_request,
               MIN(arrival_time), MAX(duration_s)
        FROM ccf_instances GROUP BY job_name, task_name
        """
    )
    conn.execute(
        """
        INSERT INTO ccf_graph_nodes
        SELECT worker_name, 'instance', worker_name, gpu_type,
               cpu_capacity, memory_capacity_gb, gpu_capacity, logical_cabin,
               workload, cpu_request, memory_request_gb, gpu_request,
               arrival_time, duration_s
        FROM ccf_instances
        """
    )

    conn.execute(
        """
        INSERT INTO ccf_graph_edges
        SELECT 'job:' || job_name, 'task:' || job_name || ':' || task_name,
               'job_has_task', 1.0
        FROM ccf_instances GROUP BY job_name, task_name
        """
    )
    conn.execute(
        """
        INSERT INTO ccf_graph_edges
        SELECT 'task:' || job_name || ':' || task_name, worker_name,
               'task_has_instance', 1.0
        FROM ccf_instances
        """
    )
    conn.execute(
        """
        INSERT INTO ccf_graph_edges
        SELECT worker_name, 'machine:' || machine_id, 'instance_runs_on', 1.0
        FROM ccf_instances
        """
    )
    conn.execute(
        """
        INSERT INTO ccf_graph_edges
        SELECT worker_name, 'cabin:' || logical_cabin, 'instance_belongs_to_cabin', 1.0
        FROM ccf_instances WHERE logical_cabin IS NOT NULL
        """
    )
    conn.execute(
        """
        INSERT INTO ccf_graph_edges
        SELECT DISTINCT 'machine:' || machine_id, 'cabin:' || logical_cabin,
               'machine_belongs_to_cabin', 1.0
        FROM ccf_instances
        WHERE logical_cabin IS NOT NULL
        """
    )

    # Temporal split avoids mixing future workload patterns into training.
    min_time, max_time = conn.execute(
        "SELECT MIN(arrival_time), MAX(arrival_time) FROM ccf_instances"
    ).fetchone()
    span = max_time - min_time
    q1, q2 = min_time + span / 3.0, min_time + 2.0 * span / 3.0
    limit_clause = "" if sample_limit <= 0 else " LIMIT " + str(int(sample_limit))
    conn.execute(
        """
        INSERT INTO ccf_schedule_inputs
        SELECT ROW_NUMBER() OVER (ORDER BY arrival_time, worker_name),
               worker_name, job_name, task_name, machine_id,
               arrival_time, instance_start_time, duration_s,
               arrival_time + MAX(300.0, 2.0 * duration_s),
               'derived_release_plus_max_300_or_2x_duration',
               cpu_request, memory_request_gb, gpu_request, gpu_type,
               cpu_capacity, memory_capacity_gb, gpu_capacity, logical_cabin,
               workload, data_quality_flag,
               CASE WHEN arrival_time < ? THEN 'train'
                    WHEN arrival_time < ? THEN 'validation' ELSE 'test' END
        FROM ccf_instances
        WHERE duration_s > 0 AND arrival_time IS NOT NULL
        ORDER BY arrival_time, worker_name
        """ + limit_clause,
        (q1, q2),
    )
    conn.commit()
    return {
        "graph_nodes": conn.execute("SELECT COUNT(*) FROM ccf_graph_nodes").fetchone()[0],
        "graph_edges": conn.execute("SELECT COUNT(*) FROM ccf_graph_edges").fetchone()[0],
        "nodes_by_type": dict(conn.execute(
            "SELECT node_type, COUNT(*) FROM ccf_graph_nodes GROUP BY node_type"
        ).fetchall()),
        "edges_by_type": dict(conn.execute(
            "SELECT edge_type, COUNT(*) FROM ccf_graph_edges GROUP BY edge_type"
        ).fetchall()),
        "schedule_inputs": conn.execute("SELECT COUNT(*) FROM ccf_schedule_inputs").fetchone()[0],
        "schedule_splits": dict(conn.execute(
            "SELECT split, COUNT(*) FROM ccf_schedule_inputs GROUP BY split"
        ).fetchall()),
        "deadline_source": "derived; no deadline field exists in the Alibaba trace",
    }


def export_csv(conn, output_dir):
    for filename, query in {
        "graph_nodes.csv": "SELECT * FROM ccf_graph_nodes ORDER BY node_type, node_id",
        "graph_edges.csv": "SELECT * FROM ccf_graph_edges ORDER BY edge_type, src_id, dst_id",
        "schedule_inputs.csv": "SELECT * FROM ccf_schedule_inputs ORDER BY release_time, sample_id",
    }.items():
        with open(os.path.join(output_dir, filename), "w", newline="", encoding="utf-8") as handle:
            cursor = conn.execute(query)
            writer = csv.writer(handle)
            writer.writerow([col[0] for col in cursor.description])
            writer.writerows(cursor)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-limit", type=int, default=100000)
    args = parser.parse_args()
    conn = sqlite3.connect(args.db, timeout=120)
    try:
        result = build(conn, args.sample_limit)
        export_csv(conn, args.output_dir)
        with open(os.path.join(args.output_dir, "input_manifest.json"), "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
