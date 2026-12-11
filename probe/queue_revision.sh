#!/bin/bash
# Unattended chain for the second major revision, window_00.
#
# Gate: the window_00 `full` run made with the final code must reproduce the
# 2026-12-07 assignments hash. The three modules that changed together have no
# other safety net, so nothing below may start unless the gate passes.
#
# After the gate the waves run one after another. Each wave already saturates
# the machine with seven methods, so overlapping waves would only add
# contention.
set -u
VERIFY="$HOME/ccf-repro-20261208/verify_m66/00/full"
EXPECT="d9763d31596e061a935899a196cee0c78fe817c39b0c2b259c50d39311d7ea27"
DATA="$HOME/ccf-paper-v2/data/window_00_only"
BASE="$HOME/ccf-repro-20261208"
cd "$HOME/ccf-code-project/code" || exit 1

log() { echo "=== $(date +%F_%T) $*"; }

wave() {  # wave <name> <extra options...>
  local name="$1"; shift
  local out="$BASE/$name"
  if [ -e "$out" ]; then
    log "SKIP $name: $out already exists"
    return 0
  fi
  log "START $name"
  python3 src/ccf/experiments/run_multi_window.py \
    --window window_00 --data-dir "$DATA" --output-base "$out" "$@"
  log "END $name exit=$?"
}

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
log "gate passed: the final code reproduces the 2026-12-07 run"

# M66 failure injection, two severities on the same seed so the failing machine
# sets are nested (the harsher level is a superset of the milder one).
wave m66_05 --failure-seed 1 --failure-fraction 0.05 --failure-start 0.3 --failure-end 0.6
wave m66_15 --failure-seed 1 --failure-fraction 0.15 --failure-start 0.3 --failure-end 0.6

# E1 medium scenario, plus the protection ablation at the same scenario.
wave e1_medium --scenario medium
if [ ! -e "$BASE/e1_medium/ablation/no_trusted_sharing_protection" ]; then
  log "START e1_medium ablation"
  python3 -X faulthandler src/ccf/experiments/ablation_experiment.py worker \
    --root "$DATA" \
    --output "$BASE/e1_medium/ablation/no_trusted_sharing_protection" \
    --variant no_trusted_sharing_protection --scenario medium
  log "END e1_medium ablation exit=$?"
fi

# E2 label seeds.
wave e2_seed1 --seed 1
wave e2_seed2 --seed 2

# E3 compressed arrivals.
wave e3_as05 --arrival-scale 0.5

log "ALL DONE"
