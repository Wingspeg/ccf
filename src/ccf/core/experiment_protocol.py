"""Conservative source, environment and completion provenance for experiments."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def code_hashes(code):
    # Include every local code module and shell launcher, including transitive
    # dependencies. Adding a module also invalidates the old protocol.
    return {p.relative_to(code).as_posix(): digest(p)
            for p in sorted(Path(code).rglob('*'))
            if p.is_file() and p.suffix in ('.py', '.sh') and '__pycache__' not in p.parts}


def source_context(root):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], stderr=subprocess.DEVNULL)
    try:
        commit = git('rev-parse', 'HEAD').decode().strip()
        status = git('status', '--porcelain', '--untracked-files=all')
        diff = git('diff', 'HEAD', '--binary')
        return dict(commit=commit, clean=not bool(status),
                    status_sha256=hashlib.sha256(status).hexdigest(),
                    diff_sha256=hashlib.sha256(diff).hexdigest())
    except subprocess.CalledProcessError:
        return dict(commit=None, clean=False, status_sha256=None, diff_sha256=None)


def environment():
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                machine=platform.machine(), processor=platform.processor(),
                cpu_count=os.cpu_count(),
                packages={d.metadata['Name']: d.version for d in sorted(
                    importlib.metadata.distributions(), key=lambda d: d.metadata['Name'].lower())},
                worker_threads={'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})


def valid_completion(directory, fingerprint):
    directory = Path(directory)
    try:
        stamp = json.loads((directory / 'completed.json').read_text())
        return (stamp['fingerprint'] == fingerprint
                and all(stamp['output_hashes'][name] == digest(directory / name)
                        for name in ('metrics.json', 'assignments.csv')))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def completion(directory, fingerprint):
    return dict(fingerprint=fingerprint,
                output_hashes={name: digest(Path(directory) / name)
                               for name in ('metrics.json', 'assignments.csv')})
