#!/usr/bin/env bash
# run_v3_suite.sh
# ==============
# Sequential driver for the remaining v3 experiment blocks of the CCF paper.
#
# Each block writes to its own output directory and records its own immutable
# protocol.json (input hashes + code hashes + communication assumptions), so
# blocks can never be silently mixed.  Every block is resumable: re-running
# the script reuses completed cases whose fingerprint still matches.
#
# The blocks follow the development -> confirmation order required by the
# handover protocol:
#   B  legacy_mean  -- the previous default cabin policy, same protocol,
#                      same communication assumptions (isolates the policy change)
#   C  zero-comm    -- the same matrix with comm_bytes = 0 (control: any cabin
#                      benefit must vanish when communication is free)
#   D  full machines-- 100% of the 1897 machines (original scale, no shrink)
#   E  wait cap     -- sensitivity to the 2x runtime admission cap
#   F  holdout      -- the reserved 25,000-task set, algorithm already frozen
#
# Usage: bash paper_v2/code/run_v3_suite.sh [block ...]
#        --dry-run b c  (print commands without running or writing anything)
#        No arguments prints usage; choose blocks explicitly.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CODE="$ROOT/code"
RESULTS="$ROOT/paper_v2/results"
DEV="$ROOT/data/ccf_v2020/paper_v2_fast_inputs"
HOLD="$ROOT/data/ccf_v2020/paper_v22_holdout_reserved"
LOGDIR="${TMPDIR:-/tmp}/ccf_v3_suite"
source "$(dirname "${BASH_SOURCE[0]}")/v3_batch_common.sh"

# Communication assumptions of the frozen default algorithm.
COMM_BYTES=1073741824      # 1 GiB per same-job instance pair  (assumption)
INTRA_BPS=1000000000       # 1 GB/s inside a cabin              (assumption)
INTER_BPS=100000000        # 100 MB/s across cabins            (assumption)
MARGIN=0.01                # primary-cost protection window     (frozen on dev set)

METHODS_FULL="ccf_full no_graph no_behavior no_cabin no_privacy"
METHODS_PAIR="ccf_full no_cabin"

block_b() {
    run_block replay_v3_main_legacy_mean \
        --inputs "$DEV" --output-dir "$RESULTS/replay_v3_main_legacy_mean" \
        --privacy low medium high --factors 0.8 1.0 1.2 --machine-fraction 0.25 \
        --methods $METHODS_FULL \
        --cabin-policy legacy_mean --guard-margin "$MARGIN" \
        --comm-bytes $COMM_BYTES --comm-weights 0 \
        --intra-bps $INTRA_BPS --inter-bps $INTER_BPS --workers "$WORKERS"
}

block_c() {
    run_block replay_v3_main_zero_comm \
        --inputs "$DEV" --output-dir "$RESULTS/replay_v3_main_zero_comm" \
        --privacy low medium high --factors 0.8 1.0 1.2 --machine-fraction 0.25 \
        --methods $METHODS_FULL \
        --cabin-policy comm_guard --guard-margin "$MARGIN" \
        --comm-bytes 0 --comm-weights 0 \
        --intra-bps $INTRA_BPS --inter-bps $INTER_BPS --workers "$WORKERS"
}

block_d() {
    run_block replay_v3_main_full_machines \
        --inputs "$DEV" --output-dir "$RESULTS/replay_v3_main_full_machines" \
        --privacy low medium high --factors 0.8 1.0 1.2 --machine-fraction 1.0 \
        --methods $METHODS_FULL \
        --cabin-policy comm_guard --guard-margin "$MARGIN" \
        --comm-bytes $COMM_BYTES --comm-weights 0 \
        --intra-bps $INTRA_BPS --inter-bps $INTER_BPS --workers "$WORKERS"
}

block_e() {
    local wf
    for wf in 1.0 4.0 8.0; do
        run_block "replay_v3_waitfactor_$wf" \
            --inputs "$DEV" --output-dir "$RESULTS/replay_v3_waitfactor_$wf" \
            --privacy high --factors 1.0 --machine-fraction 0.25 \
            --methods $METHODS_PAIR \
            --cabin-policy comm_guard --guard-margin "$MARGIN" \
            --comm-bytes $COMM_BYTES --comm-weights 0 \
            --intra-bps $INTRA_BPS --inter-bps $INTER_BPS \
            --max-wait-factor "$wf" --workers "$WORKERS" || return $?
    done
}

block_f() {
    run_block replay_v3_holdout_commguard_m001 \
        --inputs "$HOLD" --output-dir "$RESULTS/replay_v3_holdout_commguard_m001" \
        --privacy low medium high --factors 1.0 --machine-fraction 0.25 \
        --methods $METHODS_PAIR \
        --cabin-policy comm_guard --guard-margin "$MARGIN" \
        --comm-bytes $COMM_BYTES --comm-weights 0 \
        --intra-bps $INTRA_BPS --inter-bps $INTER_BPS --workers "$WORKERS" || return $?
    run_block replay_v3_holdout_legacy_mean \
        --inputs "$HOLD" --output-dir "$RESULTS/replay_v3_holdout_legacy_mean" \
        --privacy low medium high --factors 1.0 --machine-fraction 0.25 \
        --methods $METHODS_PAIR \
        --cabin-policy legacy_mean --guard-margin "$MARGIN" \
        --comm-bytes $COMM_BYTES --comm-weights 0 \
        --intra-bps $INTRA_BPS --inter-bps $INTER_BPS --workers "$WORKERS" || return $?
    run_block replay_v3_holdout_zero_comm \
        --inputs "$HOLD" --output-dir "$RESULTS/replay_v3_holdout_zero_comm" \
        --privacy low medium high --factors 1.0 --machine-fraction 0.25 \
        --methods $METHODS_PAIR \
        --cabin-policy comm_guard --guard-margin "$MARGIN" \
        --comm-bytes 0 --comm-weights 0 \
        --intra-bps $INTRA_BPS --inter-bps $INTER_BPS --workers "$WORKERS"
}

usage() {
    printf 'Usage: bash %s [--dry-run] b|c|d|e|f [block ...]\n' "$0"
    printf 'Default: 2 workers, nice 10. CCF_WORKERS overrides workers.\n'
    printf 'Dry run prints commands only; it does not validate data or run experiments.\n'
}
if [ "$#" -eq 0 ] || [ "${1:-}" = '--help' ]; then usage; exit 0; fi
if [ "$1" = '--dry-run' ]; then DRY_RUN=1; shift; fi
if [ "$#" -eq 0 ]; then usage >&2; exit 2; fi
validate_workers || exit $?
blocks=("$@")
# Validate the entire request before starting even its first block.
for block in "${blocks[@]}"; do
    case "$block" in b|c|d|e|f) ;; *) log "unknown or unplanned block: $block"; exit 2 ;; esac
done
for block in "${blocks[@]}"; do
    case "$block" in
        b) block_b ;;
        c) block_c ;;
        d) block_d ;;
        e) block_e ;;
        f) block_f ;;
        *) log "unknown block: $block"; exit 2 ;;
    esac
    rc=$?
    if [ "$rc" -ne 0 ]; then exit "$rc"; fi
done
if [ "$DRY_RUN" -eq 1 ]; then log "plan finished (no experiments run)"; else log "suite finished"; fi
