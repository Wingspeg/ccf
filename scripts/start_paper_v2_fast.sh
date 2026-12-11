#!/usr/bin/env bash
# Run on the server after syncing code and inputs. No SSH or root required.
set -euo pipefail
if [ "$#" -lt 2 ] || [ "$#" -gt 6 ]; then
  echo "Usage: bash start_paper_v2_fast.sh INPUT_DIRECTORY RESULT_DIRECTORY [WORKERS=4] [MACHINE_FRACTION=1.0] [CABIN_POLICY=legacy_mean] [GUARD_MARGIN=0.05]" >&2
  exit 2
fi
ccf_code_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ccf_input_dir="$1"
ccf_result_dir="$2"
ccf_workers="${3:-4}"
ccf_machine_fraction="${4:-1.0}"
ccf_cabin_policy="${5:-legacy_mean}"
ccf_guard_margin="${6:-0.05}"
ccf_python="${CCF_PYTHON:-python3}"
test -f "$ccf_input_dir/manifest.json"
mkdir -p -- "$ccf_result_dir"
if [ -f "$ccf_result_dir/running.lock" ]; then
  echo "Run lock exists; inspect its PID before resuming: $ccf_result_dir/running.lock" >&2
  exit 1
fi
# This discrete-event simulator is CPU based. These variables reserve no GPUs
# and restrict any future CUDA dependency to the four user-authorized devices.
export CUDA_VISIBLE_DEVICES=4,5,6,7
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ccf_log_file="$ccf_result_dir/console_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup "$ccf_python" -u "$ccf_code_dir/src/ccf/experiments/run_paper_v2_fast.py" \
  --inputs "$ccf_input_dir" --output-dir "$ccf_result_dir" --workers "$ccf_workers" \
  --machine-fraction "$ccf_machine_fraction" \
  --cabin-policy "$ccf_cabin_policy" --guard-margin "$ccf_guard_margin" \
  > "$ccf_log_file" 2>&1 < /dev/null &
ccf_run_pid=$!
echo "Coordinator PID: $ccf_run_pid"
echo "Console log: $ccf_log_file"
echo "Progress: $ccf_result_dir/progress.json"
echo "Results: $ccf_result_dir"
echo "Selected machine fraction: $ccf_machine_fraction"
echo "Cabin policy: $ccf_cabin_policy; guard margin: $ccf_guard_margin"
echo "Initial launch submitted; confirm START in the log and check running.lock."
