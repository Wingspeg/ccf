#!/usr/bin/env python3
"""Re-run failed methods on window_07 without timeout."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, module_path_for

import os
import subprocess
import sys
from pathlib import Path


METHODS = ["ours", "secure_load", "secure_random_fit"]


def run_method(method, data_dir, output_dir):
    """Run a single method."""
    print(f"Starting {method}...")
    
    if method in ("rubick", "espresso"):
        script = str(module_path_for("run_sota_baselines.py"))
        cmd = [
            sys.executable, script,
            "--inputs", str(data_dir),
            "--output", str(output_dir),
            "--methods", method,
        ]
    else:
        script = str(module_path_for("run_single_method_parallel.py"))
        cmd = [
            sys.executable, script,
            "--root", str(data_dir),
            "--output", str(output_dir),
            "--method", method,
        ]
    
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    
    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            env=env,
            timeout=None,  # No timeout
        )
        
        if result.returncode != 0:
            print(f"{method} FAILED with code {result.returncode}")
            return False
        
        print(f"{method} completed successfully")
        return True
        
    except Exception as e:
        print(f"{method} ERROR: {e}")
        return False


def main():
    data_dir = Path(os.path.expanduser("~/ccf-paper-v2/data/window_07_only"))
    output_dir = Path(os.path.expanduser("~/ccf-paper-v2/results/multi_window/window_07"))
    
    print("=" * 60)
    print("Re-running failed methods on window_07")
    print("=" * 60)
    
    success_count = 0
    for method in METHODS:
        if run_method(method, data_dir, output_dir):
            success_count += 1
    
    print("\n" + "=" * 60)
    print(f"Completed: {success_count}/{len(METHODS)}")
    print("=" * 60)
    
    return 0 if success_count == len(METHODS) else 1


if __name__ == "__main__":
    sys.exit(main())
