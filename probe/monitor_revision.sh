#!/bin/bash
# Watch the revision experiment chain and report only state changes.
#
# Emits one line per event so a line-driven monitor stays quiet while nothing
# is wrong. Exits when the queue process is gone.
set -u
BASE="$HOME/ccf-repro-20261208"
QLOG="$BASE/queue_revision.log"

seen_lines=0
declare -A reported
declare -A cputime
declare -A cputime_since
last_stage=""
last_beat=$(date +%s)

emit() { echo "$*"; }

while true; do
  now=$(date +%s)

  # 1. New lines from the queue log.
  if [ -f "$QLOG" ]; then
    cur=$(wc -l < "$QLOG")
    if [ "$cur" -gt "$seen_lines" ]; then
      sed -n "$((seen_lines + 1)),${cur}p" "$QLOG"
      seen_lines=$cur
    fi
  fi

  # 2. The queue itself.
  if ! pgrep -f "queue_revi""sion.sh" >/dev/null; then
    emit "QUEUE_PROCESS_GONE"
    break
  fi

  # 3. Failure markers anywhere under the output tree.
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    if [ -z "${reported[$f]:-}" ]; then
      reported[$f]=1
      emit "FAILURE_FILE $f"
      head -c 1200 "$f" 2>/dev/null | sed 's/^/    | /'
    fi
  done < <(find "$BASE" -maxdepth 5 \( -name error.json -o -name error.log \) 2>/dev/null)

  # 4. A wave that finished with fewer than seven methods.
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    if [ -z "${reported[$f]:-}" ]; then
      reported[$f]=1
      summary=$(python3 - "$f" <<'PY' 2>/dev/null
import json, sys
data = json.load(open(sys.argv[1]))
methods = data.get("methods", {})
bad = [m for m, r in methods.items() if not r.get("success")]
print(data.get("success_count"), "/", data.get("total_count"), "failed:", ",".join(bad) or "none")
PY
)
      emit "WAVE_SUMMARY $f -> $summary"
    fi
  done < <(find "$BASE" -maxdepth 3 -name run_summary.json 2>/dev/null)

  # 5. Stage of the newest replay that is still reporting progress. The wave
  #    runners write no progress.json at all, so the newest file on disk is
  #    usually a finished run from an earlier wave; reporting its stage reads
  #    as "the chain is complete" while the chain is still working. Only a
  #    file that was touched in the last few minutes counts as live.
  stage=""
  prog=$(find "$BASE" -maxdepth 5 -name progress.json -printf '%T@ %p\n' 2>/dev/null |
         sort -rn | head -1 | cut -d' ' -f2-)
  if [ -n "$prog" ] && [ -f "$prog" ] \
     && [ $((now - $(stat -c %Y "$prog" 2>/dev/null || echo 0))) -lt 300 ]; then
    read -r stage decided total < <(python3 - "$prog" <<'PY' 2>/dev/null
import json, sys
p = json.load(open(sys.argv[1]))
print(p.get("stage", "?"), p.get("decided", 0), p.get("total", 0))
PY
)
    if [ "$stage" != "$last_stage" ]; then
      emit "STAGE ${last_stage:-none} -> $stage ($prog decided ${decided:-0}/${total:-0})"
      last_stage="$stage"
    fi
  fi

  # 6. A runner that is alive but no longer burning CPU. The runners write
  #    nothing while they work, so a frozen CPU time is the only stall signal.
  #    Shell wrappers that merely wait on a nohup'd child are skipped: their
  #    CPU time is legitimately zero.
  alive=""
  while IFS= read -r pid; do
    [ -n "$pid" ] || continue
    case "$(ps -o comm= -p "$pid" 2>/dev/null)" in python*) ;; *) continue ;; esac
    t=$(ps -o cputimes= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$t" ] || continue
    alive="$alive $pid"
    if [ "${cputime[$pid]:-}" != "$t" ]; then
      cputime[$pid]="$t"
      cputime_since[$pid]=$now
    elif [ $((now - ${cputime_since[$pid]:-$now})) -gt 1200 ] \
         && [ -z "${reported[stall$pid]:-}" ]; then
      reported[stall$pid]=1
      emit "STALL pid=$pid cputime=${t}s unchanged for $(( (now - cputime_since[$pid]) / 60 )) min: $(ps -o args= -p "$pid" | cut -c1-160)"
    fi
  done < <(pgrep -f "run_single_method_par""allel.py|run_sota_base""lines.py|ablation_experiment.py wor""ker" 2>/dev/null)
  for pid in "${!cputime[@]}"; do
    case " $alive " in *" $pid "*) ;; *) unset "cputime[$pid]"; unset "cputime_since[$pid]"; ;; esac
  done

  # 7. Disk headroom.
  use=$(df --output=pcent "$HOME" 2>/dev/null | tail -1 | tr -dc '0-9')
  if [ -n "$use" ] && [ "$use" -ge 92 ] && [ -z "${reported[disk$use]:-}" ]; then
    reported[disk$use]=1
    emit "DISK ${use}% used on $HOME"
  fi

  # 8. Heartbeat so a silent monitor is distinguishable from a dead one.
  if [ $((now - last_beat)) -ge 1800 ]; then
    emit "HEARTBEAT $(date +%F_%T) stage=${stage:-none} runners=$(echo $alive | wc -w)"
    last_beat=$now
  fi

  sleep 60
done
