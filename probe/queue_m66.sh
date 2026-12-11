#!/bin/bash
# Guarded chain for M66.
#
# 1. Wait for the window_00 `full` verification run to finish.
# 2. Compare its assignments.csv against the 2026-12-07 reproduction hash.
# 3. Only when they are identical, run all seven methods under the
#    pre-registered failure spec.
#
# The verification is the only safety net for the three modules that were
# changed together, so the failure experiment must not start unless it passes.
set -u
VERIFY="$HOME/ccf-repro-20261208/verify_m66/00/full"
EXPECT="d9763d31596e061a935899a196cee0c78fe817c39b0c2b259c50d39311d7ea27"
LOG="$HOME/ccf-repro-20261208/queue_m66.log"
cd "$HOME/ccf-code-project/code" || exit 1

log() { echo "=== $(date +%F_%T) $*"; }

log "waiting for the verification worker to exit"
while pgrep -f "ablation_experiment.py wor""ker" >/dev/null; do sleep 30; done

if [ ! -f "$VERIFY/complete.json" ]; then
  log "STOP: verification produced no complete.json"
  exit 1
fi
if ! grep -q '"audit": "passed"' "$VERIFY/complete.json"; then
  log "STOP: verification audit did not pass"
  exit 1
fi

ACTUAL=$(sha256sum "$VERIFY/assignments.csv" | cut -d' ' -f1)
log "assignments sha256 = $ACTUAL"
if [ "$ACTUAL" != "$EXPECT" ]; then
  log "STOP: hash mismatch, expected $EXPECT"
  exit 1
fi
log "hash matches the reproduction; starting the failure experiment"

python3 src/ccf/experiments/run_multi_window.py \
  --window window_00 \
  --data-dir "$HOME/ccf-paper-v2/data/window_00_only" \
  --output-base "$HOME/ccf-repro-20261208/m66" \
  --failure-seed 1 --failure-fraction 0.05 \
  --failure-start 0.3 --failure-end 0.6
log "failure experiment exit=$?"
log "ALL DONE"
