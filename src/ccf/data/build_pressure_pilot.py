#!/usr/bin/env python3
"""Create an immutable 1000-request pilot from a pre-existing trace window."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import module_path_for
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from ccf.scheduling.ccf_replay_v2 import atomic_json, load_csv, write_csv


def build(source, output, window):
    source, output = Path(source).resolve(), Path(output).resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    selected = next(w for w in manifest["windows"] if w["name"] == window)
    rows = load_csv(source / selected["file"])[:1000]
    if len(rows) != 1000:
        raise ValueError("source window must have at least 1000 requests")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("machines.csv", "training.csv"):
        shutil.copyfile(module_path_for(name), output / name)
    write_csv(output / selected["file"], rows)
    pilot_window = dict(selected, rows=len(rows), release_span_s=max(float(r["release"]) for r in rows))
    manifest.update(windows=[pilot_window], pilot_source_window=window,
                    pilot_selection="first 1000 chronological rows of previously viewed development window",
                    pilot_source_sha256=hashlib.sha256((source / selected["file"]).read_bytes()).hexdigest())
    atomic_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--window", default="window_00")
    args = parser.parse_args()
    build(args.source, args.output_dir, args.window)
