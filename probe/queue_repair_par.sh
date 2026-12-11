#!/bin/bash
# Repair queue: re-run every case the main chain failed to produce, JOBS at a time.
#
# queue_revision.sh runs one wave at a time and gives up on a method that dies
# from a fatal signal. A signal death leaves no result at all, so the wave stays
# permanently short one column for a reason that has nothing to do with the
# scheduler. This queue waits for the chain to finish and then re-runs exactly
# the cases that are missing or whose own records disagree -- driven by what is
# on disk, not by a hard-coded list of failures already seen, so a crash in a
# wave that has not run yet is covered too.
#
# Concurrency: the machine showed intermittent instability under the chain's
# seven-way fan-out, so repairs run JOBS at a time instead of all at once. A
# lower fan-out keeps the CPU off its all-core turbo ceiling and halves peak
# memory traffic, which is the regime the instability appeared in.
#
# It runs after the chain rather than alongside it: each wave already saturates
# the machine, so overlapping would only add contention.
set -u
BASE="${REPAIR_BASE:-$HOME/ccf-repro-20261208}"
DATA="${REPAIR_DATA:-$HOME/ccf-paper-v2/data/window_00_only}"
JOBS="${REPAIR_JOBS:-4}"
# Appended to every case run. Only used to smoke-test this script on a small
# prefix; leave empty for real repairs.
EXTRA="${REPAIR_EXTRA:-}"
WAVES="${REPAIR_WAVES:-m66_05 m66_15 e1_medium e2_seed1 e2_seed2 e3_as05}"
METHODS="${REPAIR_METHODS:-ours secure_load secure_first_fit secure_random_fit secure_locality rubick espresso}"
ATTEMPTS=3
ROUNDS=2

cd "$HOME/ccf-code-project/code" || exit 1

log() { echo "=== $(date +%F_%T) $*"; }

# Every wave starts from the same defaults run_multi_window.py would pass, then
# overrides one axis. argparse keeps the last occurrence, so appending works.
BASE_OPTS="--seed 0 --scenario high --machine-fraction 1.0 --arrival-scale 1.0"
declare -A WAVE_OPTS=(
  [m66_05]="--failure-seed 1 --failure-fraction 0.05 --failure-start 0.3 --failure-end 0.6"
  [m66_15]="--failure-seed 1 --failure-fraction 0.15 --failure-start 0.3 --failure-end 0.6"
  [e1_medium]="--scenario medium"
  [e2_seed1]="--seed 1"
  [e2_seed2]="--seed 2"
  [e3_as05]="--arrival-scale 0.5"
)

usable() { python3 probe/check_case.py "$1" >/dev/null 2>&1; }

# Wait for the chain and for any standalone repair already in flight, so this
# queue never competes with a run that is about to write the very case it wants.
#
# The patterns match the script path, not the bare file name. A bare name also
# matches any unrelated process whose command line merely mentions it -- the
# log monitor that tails these queues is exactly such a process, and a gate
# matching it never opens. Only the path form is specific to a real runner.
if [ "${REPAIR_SKIP_GATE:-0}" != "1" ]; then
  log "waiting for the main chain and any running case to exit"
  while pgrep -f "queue_revision[.]sh" >/dev/null \
     || pgrep -f "queue_repair[.]sh" >/dev/null \
     || pgrep -f "src/ccf/experiments/run_multi_window[.]py" >/dev/null \
     || pgrep -f "src/ccf/experiments/run_single_method_parallel[.]py" >/dev/null \
     || pgrep -f "src/ccf/experiments/run_sota_baselines[.]py" >/dev/null \
     || pgrep -f "src/ccf/experiments/ablation_experiment[.]py" >/dev/null; do
    sleep 60
  done
  log "chain is idle, starting repairs"
fi

run_case() {  # run_case <wave> <method>
  local wave="$1" method="$2"
  local out="$BASE/$wave/window_00"
  local case="$out/$method"
  if [ -z "$wave" ] || [ -z "$method" ] || [ -z "$out" ]; then
    log "REFUSING empty path for $wave/$method"
    return 1
  fi
  local attempt rc
  for attempt in $(seq 1 "$ATTEMPTS"); do
    # A dead attempt leaves a protocol.json and possibly an error.json behind.
    # Clear the case so the retry can never inherit the files it replaces.
    rm -rf "$case"
    log "REPAIR $wave/$method attempt $attempt/$ATTEMPTS"
    if [ "$method" = "rubick" ] || [ "$method" = "espresso" ]; then
      python3 -X faulthandler src/ccf/experiments/run_sota_baselines.py \
        --inputs "$DATA" --output "$out" --methods "$method" \
        $BASE_OPTS ${WAVE_OPTS[$wave]:-} $EXTRA
    else
      python3 -X faulthandler src/ccf/experiments/run_single_method_parallel.py \
        --root "$DATA" --output "$out" --method "$method" \
        $BASE_OPTS ${WAVE_OPTS[$wave]:-} $EXTRA
    fi
    rc=$?
    if [ "$rc" -eq 0 ] && usable "$case"; then
      log "REPAIRED $wave/$method on attempt $attempt"
      return 0
    fi
    log "REPAIR FAILED $wave/$method attempt $attempt rc=$rc"
  done
  log "GAVE UP $wave/$method"
  return 1
}

run_ablation() {  # the protection ablation that belongs to the e1_medium wave
  local case="$BASE/e1_medium/ablation/no_trusted_sharing_protection"
  local attempt rc
  for attempt in $(seq 1 "$ATTEMPTS"); do
    rm -rf "$case"
    log "REPAIR e1_medium/ablation attempt $attempt/$ATTEMPTS"
    # ablation_experiment.py takes no --limit, so $EXTRA is deliberately absent.
    python3 -X faulthandler src/ccf/experiments/ablation_experiment.py worker \
      --root "$DATA" --output "$case" \
      --variant no_trusted_sharing_protection --scenario medium
    rc=$?
    if [ "$rc" -eq 0 ] && usable "$case"; then
      log "REPAIRED e1_medium/ablation on attempt $attempt"
      return 0
    fi
    log "REPAIR FAILED e1_medium/ablation attempt $attempt rc=$rc"
  done
  log "GAVE UP e1_medium/ablation"
  return 1
}

# Block until fewer than JOBS background repairs are alive.
throttle() {
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do
    sleep 5
  done
}

for round in $(seq 1 "$ROUNDS"); do
  log "ROUND $round/$ROUNDS (jobs=$JOBS)"
  started=0
  for wave in $WAVES; do
    for method in $METHODS; do
      if usable "$BASE/$wave/window_00/$method"; then
        continue
      fi
      log "MISSING $wave/$method"
      throttle
      run_case "$wave" "$method" &
      started=$((started + 1))
    done
  done
  wait
  log "ROUND $round launched $started repair(s)"
  if [ "${REPAIR_SKIP_ABLATION:-0}" != "1" ] \
     && ! usable "$BASE/e1_medium/ablation/no_trusted_sharing_protection"; then
    log "MISSING e1_medium/ablation"
    run_ablation
  fi
  [ "$started" -eq 0 ] && break
done

log "FINAL COVERAGE"
missing=0
for wave in $WAVES; do
  for method in $METHODS; do
    if usable "$BASE/$wave/window_00/$method"; then
      echo "OK      $wave/$method"
    else
      echo "MISSING $wave/$method"
      missing=$((missing + 1))
    fi
  done
done
if usable "$BASE/e1_medium/ablation/no_trusted_sharing_protection"; then
  echo "OK      e1_medium/ablation"
else
  echo "MISSING e1_medium/ablation"
  missing=$((missing + 1))
fi
log "REPAIR QUEUE DONE missing=$missing"
exit 0
