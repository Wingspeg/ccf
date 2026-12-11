#!/usr/bin/env bash
# Frozen GNN route. This is deliberately separate from the archived median
# results: changing behavior_model changes the causal replay and its protocol.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CODE="$ROOT/code"
RESULTS="$ROOT/paper_v2/results"
DEV="$ROOT/data/ccf_v2020/paper_v2_fast_inputs"
LOGDIR="${TMPDIR:-/tmp}/ccf_v3_gnn"
source "$(dirname "${BASH_SOURCE[0]}")/v3_batch_common.sh"

COMM_BYTES=1073741824
INTRA_BPS=1000000000
INTER_BPS=100000000
MARGIN=0.01
METHODS="ccf_full no_behavior no_cabin"

usage() {
    printf 'Usage: bash %s [--dry-run] smoke|main\n' "$0"
    printf 'Default: 2 workers, nice 10. Output is kept separate from median results.\n'
}

if [ "$#" -eq 0 ] || [ "${1:-}" = '--help' ]; then usage; exit 0; fi
if [ "$1" = '--dry-run' ]; then DRY_RUN=1; shift; fi
if [ "$#" -ne 1 ]; then usage >&2; exit 2; fi
validate_workers || exit $?

case "$1" in
    smoke)
        run_block replay_v3_gnn_smoke \
            --inputs "$DEV" --output-dir "$RESULTS/replay_v3_gnn_smoke" \
            --window-limit 1 --privacy high --factors 1.0 --machine-fraction 0.01 \
            --methods ccf_full --cabin-policy comm_guard --guard-margin "$MARGIN" \
            --comm-bytes 0 --comm-weights 0 --intra-bps "$INTRA_BPS" \
            --inter-bps "$INTER_BPS" --behavior-model gnn --workers "$WORKERS" ;;
    main)
        run_block replay_v3_gnn_main \
            --inputs "$DEV" --output-dir "$RESULTS/replay_v3_gnn_main" \
            --privacy low medium high --factors 0.8 1.0 1.2 --machine-fraction 0.25 \
            --methods $METHODS --cabin-policy comm_guard --guard-margin "$MARGIN" \
            --comm-bytes "$COMM_BYTES" --comm-weights 0 --intra-bps "$INTRA_BPS" \
            --inter-bps "$INTER_BPS" --behavior-model gnn --workers "$WORKERS" ;;
    *) log "unknown mode: $1"; exit 2 ;;
esac
