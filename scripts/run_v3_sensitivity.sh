#!/usr/bin/env bash
# run_v3_sensitivity.sh
# ====================
# Sensitivity of the cabin route to its two stated assumptions.
#
#   G  guard margin  -- how much primary cost the framework is willing to pay
#                       for aggregation, i.e. the interior optimum of the trade-off
#   H  inter-cabin bandwidth -- the relative cross-cabin penalty; the model is
#                       normalised, so a penalty of zero must reproduce the
#                       cabin-free placement exactly
#
# Each configuration writes to its own output directory with its own immutable
# protocol.json, so assumptions can never be mixed.  Blocks are resumable.
#
# Usage: bash paper_v2/code/run_v3_sensitivity.sh [--dry-run] g|h|i [block ...]

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CODE="$ROOT/code"
RESULTS="$ROOT/paper_v2/results"
DEV="$ROOT/data/ccf_v2020/paper_v2_fast_inputs"
LOGDIR="${TMPDIR:-/tmp}/ccf_v3_sens"
source "$(dirname "${BASH_SOURCE[0]}")/v3_batch_common.sh"

COMM_BYTES=1073741824
INTRA_BPS=1000000000
MARGIN=0.01
METHODS="ccf_full no_cabin"

block_g() {
    local m
    for m in 0.0 0.02 0.05 0.1; do
        run_block "replay_v3_margin_$m" \
            --inputs "$DEV" --output-dir "$RESULTS/replay_v3_margin_$m" \
            --privacy high --factors 1.0 --machine-fraction 0.25 \
            --methods $METHODS \
            --cabin-policy comm_guard --guard-margin "$m" \
            --comm-bytes $COMM_BYTES --comm-weights 0 \
            --intra-bps $INTRA_BPS --inter-bps 100000000 --workers "$WORKERS" || return $?
    done
}

block_h() {
    local bps
    for bps in 1000000000 500000000 10000000; do
        run_block "replay_v3_interbps_$bps" \
            --inputs "$DEV" --output-dir "$RESULTS/replay_v3_interbps_$bps" \
            --privacy high --factors 1.0 --machine-fraction 0.25 \
            --methods $METHODS \
            --cabin-policy comm_guard --guard-margin "$MARGIN" \
            --comm-bytes $COMM_BYTES --comm-weights 0 \
            --intra-bps $INTRA_BPS --inter-bps "$bps" --workers "$WORKERS" || return $?
    done
}

block_i() {
    # Temporal expansion: the arrival timestamps are multiplied by 2, so the
    # same workload arrives over twice the period and the load per unit time
    # is halved.  This is a second pressure axis, independent of the machine
    # fraction, and it probes the low-load end of the trade-off.
    # (An earlier comment in this block called it "compression" and had the
    # direction backwards; the implementation multiplies the release time.)
    run_block "replay_v3_arrivalscale2_commguard" \
        --inputs "$DEV" --output-dir "$RESULTS/replay_v3_arrivalscale2_commguard" \
        --privacy high --factors 1.0 --machine-fraction 0.25 --arrival-scale 2.0 \
        --methods $METHODS \
        --cabin-policy comm_guard --guard-margin "$MARGIN" \
        --comm-bytes $COMM_BYTES --comm-weights 0 \
        --intra-bps $INTRA_BPS --inter-bps 100000000 --workers "$WORKERS" || return $?
    run_block "replay_v3_arrivalscale2_legacy" \
        --inputs "$DEV" --output-dir "$RESULTS/replay_v3_arrivalscale2_legacy" \
        --privacy high --factors 1.0 --machine-fraction 0.25 --arrival-scale 2.0 \
        --methods $METHODS \
        --cabin-policy legacy_mean --guard-margin "$MARGIN" \
        --comm-bytes $COMM_BYTES --comm-weights 0 \
        --intra-bps $INTRA_BPS --inter-bps 100000000 --workers "$WORKERS"
}

usage() {
    printf 'Usage: bash %s [--dry-run] g|h|i [block ...]\n' "$0"
    printf 'Default: 2 workers, nice 10. CCF_WORKERS overrides workers.\n'
    printf 'Dry run prints commands only; it does not validate data or run experiments.\n'
}
if [ "$#" -eq 0 ] || [ "${1:-}" = '--help' ]; then usage; exit 0; fi
if [ "$1" = '--dry-run' ]; then DRY_RUN=1; shift; fi
if [ "$#" -eq 0 ]; then usage >&2; exit 2; fi
validate_workers || exit $?
blocks=("$@")
for block in "${blocks[@]}"; do
    case "$block" in g|h|i) ;; *) log "unknown block: $block"; exit 2 ;; esac
done
for block in "${blocks[@]}"; do
    case "$block" in
        g) block_g ;;
        h) block_h ;;
        i) block_i ;;
        *) log "unknown block: $block"; exit 2 ;;
    esac
    rc=$?
    if [ "$rc" -ne 0 ]; then exit "$rc"; fi
done
if [ "$DRY_RUN" -eq 1 ]; then log "plan finished (no experiments run)"; else log "sensitivity suite finished"; fi
