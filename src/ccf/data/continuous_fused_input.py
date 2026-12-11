"""Prepare contiguous trace windows as a single event timeline.

This materializes the input; full-scale memory and performance must be tested
before it is used as a formal experiment runner.
"""
import csv
import json
import math
from pathlib import Path

from ccf.scheduling.ccf_replay_v2 import load_csv, prepare_rows


def prepare_continuous(root, scenario="high", seed=0, max_tasks=None,
                       machine_fraction=1.0, arrival_scale=1.0):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    windows = manifest["windows"]
    if not windows or not manifest.get("full_evaluation"):
        raise ValueError("continuous replay requires full evaluation windows")
    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be positive")
    tasks = []
    for index, window in enumerate(windows):
        if index and not math.isclose(float(windows[index - 1]["bin_end"]),
                                      float(window["bin_start"]), abs_tol=1e-6):
            raise ValueError("evaluation windows are not contiguous")
        count = 0
        truncated = False
        with (root / window["file"]).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if max_tasks is not None and len(tasks) >= max_tasks:
                    truncated = True
                    break
                count += 1
                release = float(row["trace_release"])
                if not math.isclose(float(row["release"]) + float(window["trace_origin"]),
                                    release, rel_tol=0, abs_tol=1e-6):
                    raise ValueError("trace and relative release do not agree")
                if release < float(window["bin_start"]) or (release >= float(window["bin_end"])
                        if index + 1 < len(windows) else release > float(window["bin_end"])):
                    raise ValueError("task outside window bounds")
                row["release"] = release - float(windows[0]["bin_start"])
                row["evaluation_window"] = window["name"]
                tasks.append(row)
        if not truncated and count != int(window["rows"]):
            raise ValueError("window row count differs from manifest")
        if truncated or (max_tasks is not None and len(tasks) >= max_tasks):
            break
    return prepare_rows(tasks, load_csv(root / "machines.csv"), scenario, seed,
                        machine_fraction, arrival_scale)
