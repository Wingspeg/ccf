#!/usr/bin/env python3
"""Offline onboarding, read-only asset audit, consistent private archive and verification.

No network access, credential discovery, experiment launch on real data or source deletion.
The private archive must be moved off this computer before equipment is returned.
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, WORKSPACE_ROOT, module_path_for

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = WORKSPACE_ROOT
CODE = PROJECT_ROOT
INPUT_NAMES = ("paper_v2_fast_inputs", "paper_v22_holdout_reserved", "paper_v2_smoke_inputs")
DB = Path("data/ccf_v2020/ccf_v2020.sqlite")
SKIP_NAMES = {".git", "__pycache__", ".DS_Store", ".venv", ".env", "running.lock"}


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def new_directory(value):
    output = Path(value).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    return output


def audit():
    """Read historical reports and stamps without rewriting any result directory."""
    inputs = []
    for name in INPUT_NAMES:
        directory = ROOT / "data/ccf_v2020" / name
        entry = {"path": str(directory.relative_to(ROOT)), "present": directory.is_dir(),
                 "use_status": "consumed_evaluation" if "holdout" in name else "development"}
        manifest = directory / "manifest.json"
        if manifest.exists():
            source = json.loads(manifest.read_text())
            entry.update(training_rows=source.get("training_rows"), machines=source.get("machines"),
                         windows=[{k: w[k] for k in ("name", "rows", "trace_origin", "release_span_s")
                                   if k in w} for w in source["windows"]],
                         files=[dict(path=p.name, bytes=p.stat().st_size, sha256=sha(p))
                                for p in sorted(directory.iterdir()) if p.is_file()])
        inputs.append(entry)
    experiments = []
    for report in sorted((ROOT / "paper_v2/results").glob("replay_v3_*/inspection.json")):
        directory = report.parent
        recorded = json.loads(report.read_text())
        protocol_path = directory / "protocol.json"
        protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
        fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        stamps = list(directory.rglob("completed.json"))
        stamp_failures = 0
        for stamp in stamps:
            if (json.loads(stamp.read_text()).get("fingerprint") != fingerprint
                    or not (stamp.parent / "metrics.json").is_file()):
                stamp_failures += 1
        code_checks = {name: (module_path_for(name)).is_file() and sha(module_path_for(name)) == expected
                       for name, expected in protocol.get("code_hashes", {}).items()}
        experiments.append(dict(
            name=directory.name, expected_cases=recorded.get("expected_cases"),
            recorded_complete_cases=recorded.get("complete_cases"),
            recorded_missing=len(recorded.get("missing_cases", [])),
            recorded_integrity_failures=len(recorded.get("integrity_failures", [])),
            present_metrics=len(list(directory.rglob("metrics.json"))),
            present_completion_stamps=len(stamps), invalid_stamps=stamp_failures,
            code_matches_current=bool(code_checks) and all(code_checks.values()),
            code_file_checks=code_checks, protocol_sha256=sha(protocol_path) if protocol else None,
            behavior_model=protocol.get("behavior_model", "not_recorded"),
            input_role="consumed_holdout" if "holdout" in directory.name else "development",
            evidence_status="diagnostic_only" if "gnn_smoke" in directory.name
                            else "historical_not_final_paper_evidence"))
    dependencies = {}
    for name in ("numpy", "scipy", "highspy"):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    raw_repo = ROOT / "data/clusterdata-repo"
    source_commit = None
    if (raw_repo / ".git").exists():
        source_commit = subprocess.check_output(
            ["git", "-C", str(raw_repo), "rev-parse", "HEAD"], text=True).strip()
    return dict(created_at=now(), source_commit=git("rev-parse", "HEAD"),
                worktree_clean=not bool(git("status", "--porcelain")),
                python=platform.python_version(), platform=platform.platform(), dependencies=dependencies,
                data_source_commit=source_commit, inputs=inputs, experiments=experiments,
                database_present=(ROOT / DB).is_file(),
                remote_server_state="not_verified", off_device_backup="not_verified",
                warning="Report/stamp checks are not a fresh scientific validation or metric recomputation.")


def write_audit(output):
    report = audit()
    dump(output / "asset_audit.json", report)
    dump(output / "experiment_ledger.json", dict(
        created_at=report["created_at"], source_commit=report["source_commit"],
        interpretation=report["warning"], experiments=report["experiments"]))
    return report


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def demo(output):
    inputs = output / "inputs"
    inputs.mkdir()
    machines = [dict(machine_id=f"demo-m{i}", cpu=4, memory=16, gpu=1,
                     gpu_type="synthetic", cabin=f"c{i % 2}") for i in range(4)]
    tasks = [dict(worker_name=f"demo-w{i}", job_name=f"demo-job{i // 3}", task_name="worker",
                  workload=f"synthetic-{i % 2}", release=i // 4, trace_release=100 + i // 4,
                  duration=2 + i % 3,
                  cpu=1, memory=2, gpu=0.25, gpu_type="synthetic") for i in range(24)]
    training = [dict(row, worker_name=f"history-{i}", job_name=f"history-job-{i}",
                     completed_at=-1, release=-100) for i, row in enumerate(tasks[:12])]
    write_csv(inputs / "machines.csv", machines)
    write_csv(inputs / "training.csv", training)
    write_csv(inputs / "window_00.csv", tasks)
    dump(inputs / "manifest.json", dict(version="synthetic-onboarding-only", training_rows=12,
         machines=4, windows=[dict(name="window_00", file="window_00.csv", rows=24)],
         warning="Synthetic software demonstration; never use as paper evidence."))
    subprocess.run([sys.executable, str(module_path_for("run_paper_v3.py")), "--inputs", str(inputs),
                    "--output-dir", str(output / "results"), "--workers", "1",
                    "--methods", "ccf_full", "no_cabin", "--behavior-model", "median",
                    "--privacy", "high", "--factors", "1.0", "--machine-fraction", "1.0",
                    "--cabin-policy", "comm_guard", "--guard-margin", "0.01",
                    "--comm-bytes", "1073741824", "--comm-weights", "0"],
                   check=True, env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    inspection = json.loads((output / "results/inspection.json").read_text())
    if (inspection["complete_cases"] != 2 or inspection["expected_cases"] != 2
            or inspection["missing_cases"] or inspection["integrity_failures"]):
        raise RuntimeError("Onboarding demonstration did not pass integrity checks")
    print("DEMO PASS: 2/2 synthetic cases; this is not research evidence", flush=True)


def safe_asset(path):
    parts = path.relative_to(ROOT).parts
    return (path.is_file() and not path.is_symlink() and not any(p in SKIP_NAMES for p in parts)
            and not any(p.startswith(".env.") or p.startswith("id_rsa")
                        or p.startswith("id_ed25519") for p in parts)
            and path.suffix not in {".pem", ".key", ".pyc", ".pyo"}
            and not path.name.endswith(("-wal", "-shm")))


def private_assets():
    directories = ["data/clusterdata-repo/cluster-trace-gpu-v2020", "data/ccf_v2020",
                   "paper_v2/docs", "paper_v2/tex", "paper_v2/original_source", "paper_v2/results",
                   "A_Converging_Computing_Framework_of_Coordinating_and_Scheduling_for_Computing_Power_Networks"]
    files = set()
    for relative in directories:
        for path in (ROOT / relative).rglob("*"):
            if safe_asset(path) and path != ROOT / DB:
                files.add(path)
    for path in ROOT.iterdir():
        if path.suffix in {".md", ".pdf", ".png", ".jpg", ".xlsx", ".zip"} and safe_asset(path):
            files.add(path)
    for relative in ("paper_v2/README.md", "paper_v2/original_paper.txt", "paper_v2/svjour3.zip",
                     "paper_v2/tex.zip"):
        path = ROOT / relative
        if safe_asset(path):
            files.add(path)
    return sorted(files)


class HashingReader:
    def __init__(self, handle):
        self.handle = handle
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        chunk = self.handle.read(size)
        self.digest.update(chunk)
        return chunk


def archive(output):
    if output == ROOT or ROOT in output.parents:
        raise ValueError("Put the private package outside the project to prevent recursive self-archival")
    if git("branch", "--show-current") != "main":
        raise RuntimeError("Archive the clean main branch so the source bundle has an unambiguous default branch")
    if git("status", "--porcelain"):
        raise RuntimeError("Commit tracked source changes before archiving for an unambiguous source snapshot")
    if not (ROOT / DB).is_file():
        raise FileNotFoundError("Consistent database archive requires the local cleaned SQLite database")
    report = write_audit(output)
    archive_path = output / "ccf-private-handover.tar"
    members = []
    print("SNAPSHOT: backing up SQLite through its read-only connection", flush=True)
    with tempfile.TemporaryDirectory(prefix="ccf-handover-stage-", dir=output) as temporary:
        staging = Path(temporary)
        snapshot = staging / "ccf_v2020.sqlite"
        with sqlite3.connect((ROOT / DB).as_uri() + "?mode=ro", uri=True) as source:
            with sqlite3.connect(snapshot) as target:
                source.backup(target)
                check = target.execute("PRAGMA quick_check").fetchall()
                if check != [("ok",)]:
                    raise RuntimeError(f"SQLite snapshot quick_check failed: {check[:5]}")
                counts = {name: target.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                          for name in ("machines", "ccf_instances")}
        dump(output / "database_snapshot.json", dict(created_at=now(), quick_check="ok", table_rows=counts,
             method="SQLite backup API from read-only source; includes committed WAL state"))
        bundle = staging / "current-source.bundle"
        subprocess.run(["git", "-C", str(ROOT), "bundle", "create", str(bundle), "main"], check=True)
        sources = [(ROOT / name, "source/" + name) for name in git("ls-files").splitlines()]
        sources += [(p, p.relative_to(ROOT).as_posix()) for p in private_assets()]
        sources += [(snapshot, DB.as_posix()), (bundle, "metadata/current-source.bundle")]
        previous = ROOT / ".git/backups/github-main-before-replacement.bundle"
        if previous.is_file():
            sources.append((previous, "metadata/previous-github.bundle"))
        sources += [(output / name, "metadata/" + name) for name in
                    ("asset_audit.json", "experiment_ledger.json", "database_snapshot.json")]
        print(f"ARCHIVE: {len(sources)} files; private data/results/manuscripts stay outside Git", flush=True)
        with tarfile.open(archive_path, "w") as tar:
            for index, (path, name) in enumerate(sources):
                before = path.stat()
                info = tar.gettarinfo(str(path), arcname=name)
                if not info.isfile():
                    raise RuntimeError(f"Only regular files can be archived: {name}")
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with path.open("rb") as handle:
                    reader = HashingReader(handle)
                    tar.addfile(info, reader)
                after = path.stat()
                if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
                    raise RuntimeError(f"Source changed during archival; rerun to a new directory: {name}")
                members.append(dict(path=name, bytes=info.size, sha256=reader.digest.hexdigest()))
                if index % 500 == 0:
                    print(f"ARCHIVE {index + 1}/{len(sources)}", flush=True)
        if git("status", "--porcelain") or git("rev-parse", "HEAD") != report["source_commit"]:
            raise RuntimeError("Source changed while archiving; create a new snapshot")
    dump(output / "package_manifest.json", dict(version=1, created_at=now(),
         source_commit=report["source_commit"], archive=archive_path.name,
         archive_bytes=archive_path.stat().st_size, archive_sha256=sha(archive_path),
         off_device_backup="not_verified", members=members))
    verify(output)


def verify(package):
    package = Path(package).expanduser().resolve()
    marker = package / "VERIFIED.json"
    # A previous successful marker must not survive a later failed verification.
    if marker.exists():
        marker.unlink()
    manifest = json.loads((package / "package_manifest.json").read_text())
    archive_name = manifest["archive"]
    if Path(archive_name).name != archive_name:
        raise ValueError("Archive must be a direct child of the package directory")
    archive_path = package / archive_name
    if archive_path.stat().st_size != manifest["archive_bytes"] or sha(archive_path) != manifest["archive_sha256"]:
        raise RuntimeError("Archive size/hash mismatch")
    expected = {m["path"]: m for m in manifest["members"]}
    if len(expected) != len(manifest["members"]):
        raise RuntimeError("Duplicate members in manifest")
    seen = set()
    with tarfile.open(archive_path, "r|") as tar:
        for member in tar:
            path = Path(member.name)
            if (path.is_absolute() or ".." in path.parts or not member.isfile()
                    or member.name not in expected or member.name in seen):
                raise RuntimeError(f"Unexpected/unsafe archive member: {member.name}")
            entry = expected[member.name]
            digest = hashlib.sha256()
            with tar.extractfile(member) as handle:
                for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                    digest.update(chunk)
            if member.size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Member checksum mismatch: {member.name}")
            seen.add(member.name)
    if seen != set(expected):
        raise RuntimeError("Missing members in archive")
    dump(marker, dict(verified_at=now(), members=len(seen), archive_sha256=manifest["archive_sha256"],
         source_commit=manifest["source_commit"], off_device_backup="not_verified"))
    print(f"VERIFIED: {len(seen)} members, archive and member SHA-256 match; off-device copy still required",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "demo", "archive"):
        commands.add_parser(name).add_argument("--output-dir", required=True)
    commands.add_parser("verify").add_argument("--package", required=True)
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.package)
        return
    output = new_directory(args.output_dir)
    if args.command == "demo":
        demo(output)
    elif args.command == "audit":
        report = write_audit(output)
        print(f"AUDITED: {len(report['experiments'])} historical v3 blocks; reports written to {output}")
    else:
        archive(output)


if __name__ == "__main__":
    main()
