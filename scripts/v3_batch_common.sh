#!/usr/bin/env bash
# Shared launch mechanics only. Replay code and recorded protocol hashes stay
# unchanged. Let the matrix runner validate protocols and completion stamps;
# an old inspection.json alone is never sufficient evidence for reuse.

PY="${CCF_PYTHON:-python3}"
WORKERS="${CCF_WORKERS-2}"
DRY_RUN=0

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }

validate_workers() {
    case "$WORKERS" in
        ''|*[!0-9]*|0*)
            printf 'CCF_WORKERS must be a positive integer (default: 2).\n' >&2
            return 2 ;;
    esac
}

run_block() {
    local name="$1"; shift
    local out="$RESULTS/$name"
    local logfile="$LOGDIR/$name.log"
    if [ "$DRY_RUN" -eq 1 ]; then
        printf 'PLAN %s\n  ' "$name"
        printf '%q ' nice -n 10 "$PY" -u "$CODE/src/ccf/experiments/run_paper_v3.py" "$@"
        printf '\n'
        return 0
    fi
    mkdir -p "$LOGDIR" || return $?
    log "START $name -> $out (workers=$WORKERS; protocol validation enabled)"
    # Do not bypass the runner based on a stale inspection report. The runner
    # checks current code/input hashes and reuses only matching case stamps.
    ( cd "$CODE" && nice -n 10 "$PY" -u src/ccf/experiments/run_paper_v3.py "$@" ) > "$logfile" 2>&1
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        log "FAIL  $name (exit $rc); see $logfile"
        return "$rc"
    fi
    log "DONE  $name"
    tail -n 20 "$logfile" | sed 's/^/      /'
}
