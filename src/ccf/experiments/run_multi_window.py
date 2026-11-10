#!/usr/bin/env python3
"""Run all 7 methods on a single window in parallel."""

import argparse
import json
import os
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


def run_method(method, data_dir, output_dir, window_name):
    """Run a single method on the given window."""
    print(f"[{window_name}] Starting {method}...")

    # Determine which script to use
    if method in ("rubick", "espresso"):
        script = "run_sota_baselines.py"
        cmd = [
            sys.executable, "-m", "ccf.experiments." + script.removesuffix(".py"),
            "--inputs", str(data_dir),
            "--output", str(output_dir),
            "--methods", method,
        ]
    else:
        script = "run_single_method_parallel.py"
        cmd = [
            sys.executable, "-m", "ccf.experiments." + script.removesuffix(".py"),
            "--root", str(data_dir),
            "--output", str(output_dir),
            "--method", method,
        ]

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"

    try:
        result = subprocess.run(
            cmd,
            cwd=Path(__file__).parent,
            env=env,
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hours timeout
        )

        if result.returncode != 0:
            print(f"[{window_name}] {method} FAILED:")
            print(result.stderr)
            return method, False, result.stderr

        print(f"[{window_name}] {method} completed successfully")
        return method, True, None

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
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    output_base = Path(args.output_base).resolve()
    output_dir = output_base / args.window
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=" * 60)
    print(f"Running all methods on {args.window}")
    print(f"Data: {data_dir}")
    print(f"Output: {output_dir}")
    print(f"=" * 60)

    # Run all methods in parallel
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_method, method, data_dir, output_dir, args.window): method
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
