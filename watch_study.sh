#!/usr/bin/env bash
# Live terminal view of a long run: active stage, latest progress bar, results so far.
# Usage: ./watch_study.sh [--once] [LOG] [FILTER]   (Ctrl-C to quit; refreshes every 20 s)
#        --once prints a single snapshot (e.g. `! ./watch_study.sh --once` from the Claude Code prompt)
cd "$(dirname "$0")"
ONCE=0; [ "${1:-}" = "--once" ] && { ONCE=1; shift; }
LOG="${1:-reports/label_efficiency.log}"
FILTER="${2:-patch_transformer}"

while true; do
  [ "$ONCE" = 1 ] || clear
  echo "=== $(date '+%H:%M:%S') | $LOG ==="
  if pgrep -f "run_label_efficiency.sh|run_benchmark.sh" >/dev/null; then echo "Status: RUNNING"; else echo "Status: NOT RUNNING"; fi
  echo
  echo "Stages started: $(grep -c '^=====' "$LOG")   (pretraining + 36 training runs + done line)"
  grep '^=====' "$LOG" | tail -3
  echo
  echo "Latest progress:"
  tr '\r' '\n' < "$LOG" | grep -E "Epoch [0-9]+:" | tail -1 | cut -c1-170
  tr '\r' '\n' < "$LOG" | grep -oE "Traceback.*|[A-Za-z]*Error:.*" | tail -3
  echo
  echo "Results so far (test macro F1):"
  .venv/bin/python summarize_results.py --filter "$FILTER" 2>/dev/null
  [ "$ONCE" = 1 ] && break
  sleep 20
done
