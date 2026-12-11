#!/bin/bash
# Smoke test for queue_verify_par.sh.
#
# The verification queue only runs after the repair queue, so nothing in it can
# be debugged while it is live. This exercises the real script against tiny
# 2000-task runs in throwaway trees: one positive case (same parameters must
# come out byte-identical) and one negative control (a changed parameter must
# be detected as a DIFF, which also proves the parameters actually take effect).
set -u
DATA="$HOME/ccf-paper-v2/data/window_00_only"
cd "$HOME/ccf-code-project/code" || exit 1

SMOKE="$HOME/ccf-verify-smoke"
rm -rf "$SMOKE"
mkdir -p "$SMOKE/orig/m66_05/window_00"

log() { echo "=== $(date +%F_%T) $*"; }

BASE_OPTS="--seed 0 --scenario high --machine-fraction 1.0 --arrival-scale 1.0"
WAVE="--failure-seed 1 --failure-fraction 0.05 --failure-start 0.3 --failure-end 0.6"

log "building the stand-in original tree (2000 tasks)"
python3 -X faulthandler src/ccf/experiments/run_single_method_parallel.py \
  --root "$DATA" --output "$SMOKE/orig/m66_05/window_00" --method ours \
  $BASE_OPTS $WAVE --limit 2000 || { log "stand-in ours FAILED"; exit 1; }
python3 -X faulthandler src/ccf/experiments/run_sota_baselines.py \
  --inputs "$DATA" --output "$SMOKE/orig/m66_05/window_00" --methods espresso \
  $BASE_OPTS $WAVE --limit 2000 || { log "stand-in espresso FAILED"; exit 1; }

log "positive arm: identical parameters must PASS"
VERIFY_SKIP_GATE=1 VERIFY_ORIG_BASE="$SMOKE/orig" VERIFY_OUT_BASE="$SMOKE/out" \
VERIFY_WAVES=m66_05 VERIFY_METHODS="ours espresso" VERIFY_SKIP="" \
VERIFY_EXTRA="--limit 2000" bash probe/queue_verify_par.sh

log "negative control: a changed arrival-scale must DIFF"
VERIFY_SKIP_GATE=1 VERIFY_ORIG_BASE="$SMOKE/orig" VERIFY_OUT_BASE="$SMOKE/out2" \
VERIFY_WAVES=m66_05 VERIFY_METHODS="ours" VERIFY_SKIP="" \
VERIFY_EXTRA="--limit 2000 --arrival-scale 0.5" bash probe/queue_verify_par.sh

log "SMOKE DONE"
