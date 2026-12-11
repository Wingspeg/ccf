#!/bin/bash
# Verification queue: run every finished cell a second time and require the
# assignments to come out byte-identical.
#
# check_case.py only proves a cell is self-consistent: complete.json records a
# hash and assignments.csv matches it. A bit flip that happens mid-run, before
# anything is written, corrupts both together and passes that check. The only
# real proof is a second independent run producing the same bytes.
#
# Two rules keep a mismatch interpretable:
#   * the second run writes to its own tree, so the original result is never
#     overwritten -- a DIFF has to leave both sides on disk to be examined;
#   * only cells that carry a protocol.json are eligible, because without a
#     parameter record a mismatch could just as well be a different config.
#     This is also why the six old SOTA cells stay out: re-running them would
#     overwrite results whose exact parameters nobody recorded.
set -u
ORIG="${VERIFY_ORIG_BASE:-$HOME/ccf-repro-20261208}"
OUT="${VERIFY_OUT_BASE:-$HOME/ccf-verify-20261209}"
DATA="${VERIFY_DATA:-$HOME/ccf-paper-v2/data/window_00_only}"
JOBS="${VERIFY_JOBS:-4}"
EXTRA="${VERIFY_EXTRA:-}"
WAVES="${VERIFY_WAVES:-m66_05 m66_15 e1_medium e2_seed1 e2_seed2 e3_as05}"
METHODS="${VERIFY_METHODS:-ours secure_load secure_first_fit secure_random_fit secure_locality rubick espresso}"
# Cells already proven by an earlier double run; re-running them buys nothing.
# Note the plain `-`: with `:-` an explicitly empty value would fall back to the
# default and the smoke test could never clear the list, which is exactly how the
# FusedReplay arm got skipped unnoticed.
SKIP="${VERIFY_SKIP-m66_05/ours}"
ATTEMPTS=3
cd "$HOME/ccf-code-project/code" || exit 1

log() { echo "=== $(date +%F_%T) $*"; }

BASE_OPTS="--seed 0 --scenario high --machine-fraction 1.0 --arrival-scale 1.0"
declare -A WAVE_OPTS=(
  [m66_05]="--failure-seed 1 --failure-fraction 0.05 --failure-start 0.3 --failure-end 0.6"
  [m66_15]="--failure-seed 1 --failure-fraction 0.15 --failure-start 0.3 --failure-end 0.6"
  [e1_medium]="--scenario medium"
  [e2_seed1]="--seed 1"
  [e2_seed2]="--seed 2"
  [e3_as05]="--arrival-scale 0.5"
)

# Match the runner script path, never the bare file name: a bare name also
# matches any process that merely mentions it, including the log monitor that
# tails these queues, and a gate that matches its own monitor never opens.
# The repair queue is awaited by PID for the same reason -- its script name
# appears in the monitor's own command line.
WAIT_PID="${VERIFY_WAIT_PID:-}"
if [ "${VERIFY_SKIP_GATE:-0}" != "1" ]; then
  log "waiting for the repair queue (pid ${WAIT_PID:-none}) and any running case to exit"
  while { [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; } \
     || pgrep -f "src/ccf/experiments/run_multi_window[.]py" >/dev/null \
     || pgrep -f "src/ccf/experiments/run_single_method_parallel[.]py" >/dev/null \
     || pgrep -f "src/ccf/experiments/run_sota_baselines[.]py" >/dev/null \
     || pgrep -f "src/ccf/experiments/ablation_experiment[.]py" >/dev/null; do
    sleep 60
  done
  log "machine is idle, starting verification"
fi

usable() { python3 probe/check_case.py "$1" >/dev/null 2>&1; }

# sha <case> -> "<recorded> <actual> <rejected>"
sha_of() {
  python3 probe/case_digest.py "$1"
}

throttle() {
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do
    sleep 5
  done
}

verify_case() {  # verify_case <wave> <method>
  local wave="$1" method="$2"
  local orig="$ORIG/$wave/window_00/$method"
  local out="$OUT/$wave/window_00"
  local case="$out/$method"
  if [ -z "$wave" ] || [ -z "$method" ] || [ -z "$out" ]; then
    log "REFUSING empty path for $wave/$method"
    return 1
  fi
  local orig_digest attempt rc new_digest
  orig_digest="$(sha_of "$orig")"
  if [ -z "$orig_digest" ]; then
    log "NO DIGEST $wave/$method (original unreadable)"
    return 1
  fi
  for attempt in $(seq 1 "$ATTEMPTS"); do
    # A dead attempt leaves a protocol.json and maybe an error.json behind;
    # clearing the case keeps the retry from inheriting what it replaces.
    rm -rf "$case"
    log "VERIFY $wave/$method attempt $attempt/$ATTEMPTS"
    if [ "$method" = "rubick" ] || [ "$method" = "espresso" ]; then
      python3 -X faulthandler src/ccf/experiments/run_sota_baselines.py \
        --inputs "$DATA" --output "$out" --methods "$method" \
        $BASE_OPTS ${WAVE_OPTS[$wave]} $EXTRA
    else
      python3 -X faulthandler src/ccf/experiments/run_single_method_parallel.py \
        --root "$DATA" --output "$out" --method "$method" \
        $BASE_OPTS ${WAVE_OPTS[$wave]} $EXTRA
    fi
    rc=$?
    if [ "$rc" -ne 0 ] || ! usable "$case"; then
      log "VERIFY RUN FAILED $wave/$method attempt $attempt rc=$rc"
      continue
    fi
    new_digest="$(sha_of "$case")"
    if [ "$new_digest" = "$orig_digest" ]; then
      log "PASS $wave/$method $new_digest"
      return 0
    fi
    # A mismatch is the finding this queue exists for -- keep both trees and say so.
    log "DIFF $wave/$method orig=[$orig_digest] new=[$new_digest]"
    return 2
  done
  log "GAVE UP $wave/$method"
  return 1
}

# Cheap cells first: the two SOTA methods finish in minutes, so a broken
# invocation or a genuinely non-deterministic method shows up within the hour
# instead of after a day of FusedReplay runs. Both phases still honour
# VERIFY_METHODS -- a filter that quietly widened the scope would run cells the
# caller never asked for.
ORDERED=""
for wave in $WAVES; do
  for method in rubick espresso; do
    case " $METHODS " in
      *" $method "*) ORDERED="$ORDERED $wave/$method" ;;
    esac
  done
done
for wave in $WAVES; do
  for method in $METHODS; do
    case "$method" in
      rubick|espresso) continue ;;
    esac
    ORDERED="$ORDERED $wave/$method"
  done
done

log "scope: $ORIG -> $OUT, jobs=$JOBS, extra='$EXTRA'"
for pair in $ORDERED; do
  wave="${pair%%/*}"
  method="${pair##*/}"
  case " $SKIP " in
    *" $wave/$method "*) log "SKIP (already proven) $wave/$method"; continue ;;
  esac
  if ! usable "$ORIG/$wave/window_00/$method"; then
    log "NOT ELIGIBLE $wave/$method (original missing or not self-consistent)"
    continue
  fi
  if [ ! -f "$ORIG/$wave/window_00/$method/protocol.json" ]; then
    log "NOT ELIGIBLE $wave/$method (no protocol.json, parameters unrecorded)"
    continue
  fi
  throttle
  verify_case "$wave" "$method" &
done
wait

log "FINAL VERIFICATION"
pass=0; diff=0; bad=0
for pair in $ORDERED; do
  wave="${pair%%/*}"
  method="${pair##*/}"
  case " $SKIP " in
    *" $wave/$method "*) continue ;;
  esac
  orig="$ORIG/$wave/window_00/$method"
  case="$OUT/$wave/window_00/$method"
  if [ ! -f "$orig/protocol.json" ] || ! usable "$orig"; then
    continue
  fi
  if ! usable "$case"; then
    echo "MISSING $wave/$method"
    bad=$((bad + 1))
    continue
  fi
  if [ "$(sha_of "$case")" = "$(sha_of "$orig")" ]; then
    echo "PASS    $wave/$method"
    pass=$((pass + 1))
  else
    echo "DIFF    $wave/$method"
    diff=$((diff + 1))
  fi
done
log "VERIFY QUEUE DONE pass=$pass diff=$diff missing=$bad"
exit 0
