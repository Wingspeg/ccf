#!/bin/bash
# Follow-up chain: repair queue -> six SOTA protocol-gap cells -> verify queue.
#
# Stage 1 re-runs the six old SOTA cells whose protocol.json is missing
# (0% rubick/espresso, window_03/07 rubick/espresso) into a NEW tree with the
# paper parameters, then compares hashes against the originals. A match both
# confirms the unrecorded parameters and adds double-run evidence; a mismatch
# leaves both trees on disk. Originals are never overwritten.
#
# Stage 2 hands over to queue_verify_par.sh with its gate skipped (the machine
# is idle at that point) and the five e3_as05 FusedReplay cells excluded: their
# double runs cost ~22 h each and are not worth the deadline. Keeping stage 2
# inside this script serialises the chain on one process, so the two queues
# never fan out together into the eight-way regime that showed instability.
set -u
OUT="${FOLLOWUP_OUT:-$HOME/ccf-followup-20261210}"
JOBS="${FOLLOWUP_JOBS:-4}"
WAIT_PID="${FOLLOWUP_WAIT_PID:-4026260}"
CELLS="${FOLLOWUP_CELLS:-00:rubick 00:espresso 03:rubick 03:espresso 07:rubick 07:espresso}"
SKIP_GATE="${FOLLOWUP_SKIP_GATE:-0}"
SKIP_VERIFY="${FOLLOWUP_SKIP_VERIFY:-0}"
ATTEMPTS=2
cd "$HOME/ccf-code-project/code" || exit 1

log() { echo "=== $(date +%F_%T) $*"; }

BASE_OPTS="--seed 0 --scenario high --machine-fraction 1.0 --arrival-scale 1.0"

if [ "$SKIP_GATE" != "1" ]; then
  log "waiting for repair queue (pid $WAIT_PID) and any running case to exit"
  while { [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; } \
     || pgrep -f "src/ccf/experiments/run_multi_window[.]py" >/dev/null \
     || pgrep -f "src/ccf/experiments/run_single_method_parallel[.]py" >/dev/null \
     || pgrep -f "src/ccf/experiments/run_sota_baselines[.]py" >/dev/null \
     || pgrep -f "src/ccf/experiments/ablation_experiment[.]py" >/dev/null; do
    sleep 60
  done
  log "machine is idle, starting follow-up stage 1"
fi

usable() { python3 probe/check_case.py "$1" >/dev/null 2>&1; }
digest() { python3 probe/case_digest.py "$1"; }

orig_path() {  # orig_path <win> <method>
  if [ "$1" = "00" ]; then
    echo "$HOME/ccf-paper-v2/results/sota_window00/$2/$2"
  else
    echo "$HOME/ccf-paper-v2/results/multi_window/window_$1/$2"
  fi
}

throttle() {
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do
    sleep 5
  done
}

run_cell() {  # run_cell <win> <method>
  local w="$1" m="$2"
  local orig case out od nd attempt rc
  orig="$(orig_path "$w" "$m")"
  out="$OUT/window_$w"
  case="$out/$m"
  if usable "$case"; then
    log "SKIP $w/$m (already present in follow-up tree)"
    return 0
  fi
  od="$(digest "$orig")"
  for attempt in $(seq 1 "$ATTEMPTS"); do
    rm -rf "$case"
    log "GAPFIX $w/$m attempt $attempt/$ATTEMPTS"
    python3 -X faulthandler src/ccf/experiments/run_sota_baselines.py \
      --inputs "$HOME/ccf-paper-v2/data/window_${w}_only" --output "$out" \
      --methods "$m" $BASE_OPTS
    rc=$?
    if [ "$rc" -eq 0 ] && usable "$case"; then
      nd="$(digest "$case")"
      {
        echo "# Provenance note"
        echo "Original: $orig (protocol.json missing; parameters unrecorded)"
        echo "Re-run: $(date +%F_%T) with $BASE_OPTS into $case"
        if [ "$nd" = "$od" ]; then
          echo "Result: byte-identical to original ($nd)."
          echo "The match confirms the original used these parameters."
        else
          echo "Result: DIFF orig=[$od] new=[$nd]. Both trees kept."
        fi
      } > "$case/PROVENANCE.md"
      if [ "$nd" = "$od" ]; then
        log "GAPFIX PASS $w/$m $nd"
      else
        log "GAPFIX DIFF $w/$m orig=[$od] new=[$nd]"
      fi
      return 0
    fi
    log "GAPFIX FAILED $w/$m attempt $attempt rc=$rc"
  done
  log "GAVE UP $w/$m"
  return 1
}

for pair in $CELLS; do
  throttle
  run_cell "${pair%%:*}" "${pair##*:}" &
done
wait
log "FOLLOWUP STAGE 1 DONE"

if [ "$SKIP_VERIFY" != "1" ]; then
  log "handing over to verify queue (e3 FusedReplay excluded)"
  VERIFY_SKIP_GATE=1 \
  VERIFY_SKIP="m66_05/ours e1_medium/secure_first_fit e3_as05/ours e3_as05/secure_load e3_as05/secure_first_fit e3_as05/secure_random_fit e3_as05/secure_locality" \
    bash probe/queue_verify_par.sh >> "$HOME/ccf-verify-20261209.log" 2>&1
  log "FOLLOWUP CHAIN DONE"
fi
exit 0