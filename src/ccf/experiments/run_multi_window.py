#!/usr/bin/env python3
"""Run all 7 methods on a single window in parallel."""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

from ccf.core.paths import PROJECT_ROOT, module_path_for

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


METHODS = [
    "ours",
    "secure_load",
    "secure_first_fit",
    "secure_random_fit",
    "secure_locality",
    "rubick",
    "espresso",
]

# A method that dies from a fatal signal leaves no result at all, so the wave
# would permanently lose that column for a reason unrelated to the scheduler.
# The replay is deterministic, so re-running it reproduces the intended output.
SIGNAL_RETRIES = 2


def run_method(method, data_dir, output_dir, window_name, options):
    """Run a single method on the given window."""
    print(f"[{window_name}] Starting {method}...")

    # Determine which script to use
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
    cmd += options

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    # A fatal signal (the interpreter itself faulting) loses whatever is still
    # sitting in the child's stdio buffers, which leaves an empty error string
    # and no traceback to work from. Unbuffered output plus faulthandler makes
    # the next crash diagnosable instead of silent.
    env["PYTHONUNBUFFERED"] = "1"

    try:
        for attempt in range(SIGNAL_RETRIES + 1):
            if attempt:
                # A fatal signal leaves the case directory holding the dead
                # attempt's protocol.json and possibly an error.json. Clear it
                # so the retry can never inherit files from the attempt it
                # replaces.
                shutil.rmtree(output_dir / method, ignore_errors=True)
                print(f"[{window_name}] {method} retry {attempt}/{SIGNAL_RETRIES} "
                      f"after a fatal signal")

            result = subprocess.run(
                # The interpreter options go after the executable, never before
                # it: subprocess.exec treats argv[0] as the program to run.
                [cmd[0], "-X", "faulthandler"] + cmd[1:],
                cwd=PROJECT_ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=14400,  # 4 hours timeout
            )

            if result.returncode == 0:
                print(f"[{window_name}] {method} completed successfully")
                return method, True, None

            # A negative return code is the signal that killed the child; report
            # it explicitly, because the captured streams are empty in that case.
            detail = result.stderr or result.stdout or "(no output captured)"
            if result.returncode > 0:
                # The child exited cleanly, so it reached its own error path and
                # produced a traceback. Retrying would only repeat the failure.
                detail = f"exit code {result.returncode}\n{detail}"
                print(f"[{window_name}] {method} FAILED:")
                print(detail)
                return method, False, detail

            detail = f"killed by signal {-result.returncode}\n{detail}"
            print(f"[{window_name}] {method} died from a signal:")
            print(detail)

        return method, False, f"killed by a signal on all {SIGNAL_RETRIES + 1} attempts\n{detail}"

    except subprocess.TimeoutExpired:
        print(f"[{window_name}] {method} TIMEOUT")
        return method, False, "timeout"
    except Exception as e:
        print(f"[{window_name}] {method} ERROR: {e}")
        return method, False, str(e)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", required=True, help="Window name (e.g., window_03)")
    parser.add_argument("--data-dir", required=True, help="Data directory for this window")
    parser.add_argument("--output-base", required=True, help="Base output directory")
    parser.add_argument("--workers", type=int, default=7, help="Parallel workers")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of tasks (pilot runs only)")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for synthetic security/trust labels and machine subset order")
    parser.add_argument("--scenario", choices=("low", "medium", "high"), default="high",
                        help="sensitive fraction / trusted fraction preset")
    parser.add_argument("--machine-fraction", type=float, default=1.0)
    parser.add_argument("--arrival-scale", type=float, default=1.0)
    parser.add_argument("--failure-seed", type=int)
    parser.add_argument("--failure-fraction", type=float)
    parser.add_argument("--failure-start", type=float)
    parser.add_argument("--failure-end", type=float)
    args = parser.parse_args()

    supplied = [args.failure_seed, args.failure_fraction, args.failure_start, args.failure_end]
    if any(x is not None for x in supplied) and any(x is None for x in supplied):
        raise SystemExit("failure injection needs all four of --failure-seed/-fraction/-start/-end")

    options = ["--seed", str(args.seed), "--scenario", args.scenario,
               "--machine-fraction", str(args.machine_fraction),
               "--arrival-scale", str(args.arrival_scale)]
    if args.limit:
        options += ["--limit", str(args.limit)]
    if all(x is not None for x in supplied):
        options += ["--failure-seed", str(args.failure_seed),
                    "--failure-fraction", str(args.failure_fraction),
                    "--failure-start", str(args.failure_start),
                    "--failure-end", str(args.failure_end)]

    data_dir = Path(args.data_dir)
    output_base = Path(args.output_base)
    output_dir = output_base / args.window
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=" * 60)
    print(f"Running all methods on {args.window}")
    print(f"Data: {data_dir}")
    print(f"Output: {output_dir}")
    print(f"Options: {' '.join(options)}")
    print(f"=" * 60)

    # Run all methods in parallel
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_method, method, data_dir, output_dir, args.window, options): method
            for method in METHODS
        }
        
        for future in as_completed(futures):
            method, success, error = future.result()
            results[method] = {"success": success, "error": error}
    
    # Summary
    print("\n" + "=" * 60)
    print(f"Summary for {args.window}")
    print("=" * 60)
    
    success_count = sum(1 for r in results.values() if r["success"])
    print(f"Successful: {success_count}/{len(METHODS)}")
    
    for method, result in sorted(results.items()):
        status = "✓" if result["success"] else "✗"
        print(f"  {status} {method}")
        if not result["success"]:
            print(f"    Error: {result['error']}")
    
    # Save summary
    summary = {
        "window": args.window,
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "options": options,
        "methods": results,
        "success_count": success_count,
        "total_count": len(METHODS),
    }
    
    summary_file = output_dir / "run_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2))
    print(f"\nSummary saved to {summary_file}")
    
    return 0 if success_count == len(METHODS) else 1


if __name__ == "__main__":
    sys.exit(main())
