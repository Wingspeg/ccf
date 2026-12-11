#!/bin/bash
# Serial queue for the two required follow-up experiments on the 2026-12-07 repro baseline.
#
#   Stage 1  load pilot  : window_00, --limit 20000, four pressure settings.
#                          Purpose is to measure wall-clock cost and utilisation of the
#                          high-pressure settings before committing to full runs.
#   Stage 2  seed variance: windows 00/03/07 x seeds 1,2,3 at the paper settings
#                          (machine_fraction=1.0, arrival_scale=1.0), variant=full.
#                          Seed changes the synthetic security/trust labels and machine
#                          subset order; policy=ours is deterministic, policy_seed stays 0.
#
# Stage 3 (full load sweep) is NOT queued here: its settings depend on the stage 1 pilot.
#
# Serial by design: window_07 previously hit a 7200 s timeout when seven methods ran
# concurrently, so no parallelism and no timeout is applied here.
set -u

CODE=/home/leosue/ccf-code-project/code/src/ccf/experiments/ablation_experiment.py
DATA=/home/leosue/ccf-paper-v2/data
OUT=/home/leosue/ccf-repro-20261208
LOG=/home/leosue/ccf-repro-20261208-logs
mkdir -p "$OUT" "$LOG"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

run_case() {
    local window=$1 name=$2
    shift 2
    local case_dir="$OUT/$window/$name"
    local log="$LOG/${window}-${name}.log"
    if [ -f "$case_dir/complete.json" ]; then
        echo "$(date '+%F %T') SKIP  $window/$name (complete.json present)"
        return 0
    fi
    echo "$(date '+%F %T') START $window/$name $*"
    local started=$SECONDS
    python3 -X faulthandler "$CODE" worker \
        --root "$DATA/window_${window}_only" \
        --output "$case_dir" \
        --variant full "$@" > "$log" 2>&1
    local rc=$?
    echo "$(date '+%F %T') END   $window/$name rc=$rc elapsed=$((SECONDS - started))s"
    return $rc
}

echo "$(date '+%F %T') QUEUE START pid=$$"

# Stage 1: load pilot on a 20,000-task prefix of window_00.
for spec in "mf0.5|--machine-fraction|0.5" \
            "mf0.25|--machine-fraction|0.25" \
            "as0.5|--arrival-scale|0.5" \
            "as0.25|--arrival-scale|0.25"; do
    IFS='|' read -r name flag value <<< "$spec"
    run_case 00 "pilot_${name}" --limit 20000 "$flag" "$value"
done

# Stage 2: seed variance at the paper settings.
for w in 00 03 07; do
    for s in 1 2 3; do
        run_case "$w" "seed${s}_full" --seed "$s"
    done
done

echo "$(date '+%F %T') QUEUE DONE"
