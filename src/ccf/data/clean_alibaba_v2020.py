#!/usr/bin/env python3
"""Build a normalized SQLite dataset from Alibaba GPU trace v2020.

The raw tarballs are kept untouched. This pipeline only retains fields needed
for CCF scheduling, normalizes resource units, and records provenance for
fields that are not present in the trace (logical cabins and security labels).
"""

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
import tarfile
from collections import Counter
from contextlib import closing


TABLES = {
    "jobs": ("pai_job_table.tar.gz", "pai_job_table.csv"),
    "tasks": ("pai_task_table.tar.gz", "pai_task_table.csv"),
    "instances": ("pai_instance_table.tar.gz", "pai_instance_table.csv"),
    "groups": ("pai_group_tag_table.tar.gz", "pai_group_tag_table.csv"),
    "machines": ("pai_machine_spec.tar.gz", "pai_machine_spec.csv"),
    "machine_metrics": ("pai_machine_metric.tar.gz", "pai_machine_metric.csv"),
    "sensors": ("pai_sensor_table.tar.gz", "pai_sensor_table.csv"),
}


def as_float(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def as_int(value):
    number = as_float(value)
    return None if number is None else int(number)


def source_stream(raw_dir, archive_name, member_name):
    archive = tarfile.open(os.path.join(raw_dir, archive_name), "r:gz")
    member = archive.extractfile(member_name)
    if member is None:
        archive.close()
        raise FileNotFoundError(member_name)
    return archive, member


def create_schema(conn):
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        CREATE TABLE jobs (
            job_name TEXT PRIMARY KEY,
            job_id TEXT,
            user_id TEXT,
            status TEXT,
            arrival_time REAL,
            completion_time REAL
        );
        CREATE TABLE tasks (
            job_name TEXT,
            task_name TEXT,
            instance_count REAL,
            status TEXT,
            start_time REAL,
            end_time REAL,
            cpu_request REAL,
            memory_request_gb REAL,
            gpu_request REAL,
            gpu_type TEXT,
            PRIMARY KEY (job_name, task_name)
        );
        CREATE TABLE instances (
            worker_name TEXT PRIMARY KEY,
            job_name TEXT,
            task_name TEXT,
            instance_name TEXT,
            job_id TEXT,
            status TEXT,
            start_time REAL,
            end_time REAL,
            machine_id TEXT
        );
        CREATE TABLE groups (
            job_id TEXT PRIMARY KEY,
            user_id TEXT,
            gpu_type_spec TEXT,
            group_tag TEXT,
            workload TEXT
        );
        CREATE TABLE machines (
            machine_id TEXT PRIMARY KEY,
            gpu_type TEXT,
            cpu_capacity REAL,
            memory_capacity_gb REAL,
            gpu_capacity REAL
        );
        CREATE TABLE machine_metrics (
            worker_name TEXT PRIMARY KEY,
            machine_id TEXT,
            start_time REAL,
            end_time REAL,
            cpu_iowait REAL,
            cpu_kernel REAL,
            cpu_user REAL,
            gpu_util REAL,
            load_1m REAL,
            network_receive REAL,
            co_located_workers REAL,
            cpu_util REAL
        );
        CREATE TABLE sensors (
            worker_name TEXT PRIMARY KEY,
            job_name TEXT,
            task_name TEXT,
            job_id TEXT,
            machine_id TEXT,
            gpu_name TEXT,
            cpu_usage REAL,
            gpu_util REAL,
            avg_memory_gb REAL,
            max_memory_gb REAL,
            avg_gpu_memory_gb REAL,
            max_gpu_memory_gb REAL,
            network_read REAL,
            network_write REAL,
            network_read_count REAL,
            network_write_count REAL
        );
        CREATE TABLE ccf_instances (
            worker_name TEXT PRIMARY KEY,
            job_name TEXT,
            job_id TEXT,
            task_name TEXT,
            machine_id TEXT,
            gpu_type TEXT,
            workload TEXT,
            group_tag TEXT,
            status TEXT,
            arrival_time REAL,
            task_start_time REAL,
            instance_start_time REAL,
            instance_end_time REAL,
            duration_s REAL,
            queue_wait_s REAL,
            cpu_request REAL,
            memory_request_gb REAL,
            gpu_request REAL,
            cpu_usage REAL,
            gpu_util REAL,
            avg_memory_gb REAL,
            machine_cpu_util REAL,
            machine_gpu_util REAL,
            machine_load_1m REAL,
            machine_network_receive REAL,
            machine_co_located_workers REAL,
            cpu_capacity REAL,
            memory_capacity_gb REAL,
            gpu_capacity REAL,
            logical_cabin TEXT,
            security_level INTEGER
        );
        CREATE INDEX idx_tasks_job ON tasks(job_name);
        CREATE INDEX idx_instances_job ON instances(job_name);
        CREATE INDEX idx_instances_machine ON instances(machine_id);
        CREATE INDEX idx_metrics_machine_time ON machine_metrics(machine_id, start_time);
        CREATE INDEX idx_ccf_arrival ON ccf_instances(arrival_time);
        """
    )


def load_table(conn, raw_dir, table_name, batch_size=10000):
    archive_name, member_name = TABLES[table_name]
    archive, member = source_stream(raw_dir, archive_name, member_name)
    counts = Counter()
    try:
        header_name = member_name.replace(".csv", ".header")
        with open(os.path.join(raw_dir, header_name), encoding="utf-8") as header_file:
            fieldnames = next(csv.reader(header_file))
        reader = csv.DictReader(
            (line.decode("utf-8") for line in member), fieldnames=fieldnames
        )
        rows = []
        for row in reader:
            if table_name == "jobs":
                values = (
                    row["job_name"], row["inst_id"], row["user"], row["status"],
                    as_float(row["start_time"]), as_float(row["end_time"]),
                )
                sql = "INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?, ?)"
            elif table_name == "tasks":
                values = (
                    row["job_name"], row["task_name"], as_float(row["inst_num"]),
                    row["status"], as_float(row["start_time"]), as_float(row["end_time"]),
                    None if as_float(row["plan_cpu"]) is None else as_float(row["plan_cpu"]) / 100.0,
                    as_float(row["plan_mem"]),
                    None if as_float(row["plan_gpu"]) is None else as_float(row["plan_gpu"]) / 100.0,
                    row["gpu_type"],
                )
                sql = "INSERT OR REPLACE INTO tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            elif table_name == "instances":
                values = (
                    row["worker_name"], row["job_name"], row["task_name"], row["inst_name"],
                    row["inst_id"], row["status"], as_float(row["start_time"]),
                    as_float(row["end_time"]), row["machine"],
                )
                sql = "INSERT OR REPLACE INTO instances VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            elif table_name == "groups":
                values = (row["inst_id"], row["user"], row["gpu_type_spec"], row["group"], row["workload"])
                sql = "INSERT OR REPLACE INTO groups VALUES (?, ?, ?, ?, ?)"
            elif table_name == "machines":
                values = (row["machine"], row["gpu_type"], as_float(row["cap_cpu"]), as_float(row["cap_mem"]), as_float(row["cap_gpu"]))
                sql = "INSERT OR REPLACE INTO machines VALUES (?, ?, ?, ?, ?)"
            elif table_name == "machine_metrics":
                values = (
                    row["worker_name"], row["machine"], as_float(row["start_time"]), as_float(row["end_time"]),
                    as_float(row["machine_cpu_iowait"]), as_float(row["machine_cpu_kernel"]),
                    as_float(row["machine_cpu_usr"]), as_float(row["machine_gpu"]),
                    as_float(row["machine_load_1"]), as_float(row["machine_net_receive"]),
                    as_float(row["machine_num_worker"]), as_float(row["machine_cpu"]),
                )
                sql = "INSERT OR REPLACE INTO machine_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            else:
                values = (
                    row["worker_name"], row["job_name"], row["task_name"], row["inst_id"], row["machine"],
                    row["gpu_name"], as_float(row["cpu_usage"]), as_float(row["gpu_wrk_util"]),
                    as_float(row["avg_mem"]), as_float(row["max_mem"]), as_float(row["avg_gpu_wrk_mem"]),
                    as_float(row["max_gpu_wrk_mem"]), as_float(row["read"]), as_float(row["write"]),
                    as_float(row["read_count"]), as_float(row["write_count"]),
                )
                sql = "INSERT OR REPLACE INTO sensors VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            rows.append(values)
            counts["rows"] += 1
            if len(rows) >= batch_size:
                conn.executemany(sql, rows)
                rows = []
        if rows:
            conn.executemany(sql, rows)
    finally:
        member.close()
        archive.close()
    return counts["rows"]


def build_derived(conn):
    conn.execute(
        """
        INSERT INTO ccf_instances
        SELECT i.worker_name, i.job_name, i.job_id, i.task_name, i.machine_id,
               COALESCE(t.gpu_type, m.gpu_type), g.workload, g.group_tag, i.status,
               j.arrival_time, t.start_time, i.start_time, i.end_time,
               i.end_time - i.start_time,
               CASE WHEN t.start_time IS NOT NULL AND j.arrival_time IS NOT NULL
                    THEN t.start_time - j.arrival_time END,
               t.cpu_request, t.memory_request_gb, t.gpu_request,
               s.cpu_usage, s.gpu_util, s.avg_memory_gb,
               mm.cpu_util, mm.gpu_util, mm.load_1m, mm.network_receive,
               mm.co_located_workers, m.cpu_capacity, m.memory_capacity_gb, m.gpu_capacity,
               NULL, NULL
        FROM instances i
        JOIN jobs j ON j.job_name = i.job_name
        JOIN tasks t ON t.job_name = i.job_name AND t.task_name = i.task_name
        LEFT JOIN groups g ON g.job_id = i.job_id
        LEFT JOIN machines m ON m.machine_id = i.machine_id
        LEFT JOIN sensors s ON s.worker_name = i.worker_name
        LEFT JOIN machine_metrics mm ON mm.worker_name = i.worker_name
        WHERE j.status = 'Terminated'
          AND t.status = 'Terminated'
          AND i.status = 'Terminated'
          AND i.start_time IS NOT NULL AND i.end_time IS NOT NULL
          AND i.end_time >= i.start_time
          AND i.machine_id IS NOT NULL
        """
    )
    conn.commit()


def collect_summary(conn):
    summary = {"provenance": {
        "source": "Alibaba cluster-trace-gpu-v2020",
        "raw_data_preserved": True,
        "cpu_and_gpu_requests_converted_from_percent_to_units": True,
        "logical_cabin_is_not_present_in_source": True,
        "security_level_is_not_present_in_source": True,
        "machine_metrics_are_instance_lifetime_averages": True,
    }}
    for table in ("jobs", "tasks", "instances", "groups", "machines", "machine_metrics", "sensors", "ccf_instances"):
        summary[table + "_rows"] = conn.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
    summary["successful_ccf_instances"] = conn.execute(
        "SELECT COUNT(*) FROM ccf_instances WHERE duration_s > 0"
    ).fetchone()[0]
    summary["job_status"] = dict(conn.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
    summary["task_status"] = dict(conn.execute("SELECT status, COUNT(*) FROM tasks GROUP BY status").fetchall())
    summary["gpu_types"] = dict(conn.execute("SELECT COALESCE(gpu_type, ''), COUNT(*) FROM ccf_instances GROUP BY gpu_type").fetchall())
    summary["time_range"] = conn.execute("SELECT MIN(arrival_time), MAX(instance_end_time) FROM ccf_instances").fetchone()
    return summary


def export_csv(conn, output_dir):
    exports = {
        "ccf_instances.csv": "SELECT * FROM ccf_instances ORDER BY arrival_time, job_name, task_name, worker_name",
        "machines.csv": "SELECT * FROM machines ORDER BY machine_id",
        "machine_metrics.csv": "SELECT * FROM machine_metrics ORDER BY start_time, machine_id, worker_name",
    }
    for filename, query in exports.items():
        path = os.path.join(output_dir, filename)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            cursor = conn.execute(query)
            writer.writerow([column[0] for column in cursor.description])
            writer.writerows(cursor)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    db_path = os.path.join(args.output_dir, "ccf_v2020.sqlite")
    if os.path.exists(db_path):
        raise SystemExit("Refusing to overwrite existing output: " + db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        create_schema(conn)
        loaded = {}
        for table_name in TABLES:
            loaded[table_name] = load_table(conn, args.raw_dir, table_name)
            conn.commit()
        build_derived(conn)
        summary = collect_summary(conn)
        summary["loaded_rows"] = loaded
        with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        export_csv(conn, args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
