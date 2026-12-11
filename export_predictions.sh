#!/usr/bin/env bash
# Re-evaluate every test checkpoint logged in reports/results.jsonl and save per-window
# predictions to reports/preds/ for bootstrap_ci.py. Does not append to results.jsonl.
# Usage: nohup ./export_predictions.sh > reports/export_predictions.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
PY=".venv/bin/python -u"
.venv/bin/python - <<'PYEOF' > reports/preds_todo.txt
import json, os
seen = {}
for line in open("reports/results.jsonl"):
    r = json.loads(line)
    if r.get("checkpoint") and r["split"] == "test":
        seen[r["checkpoint"]] = (r["k"], r["stocks"])
for c, (k, stocks) in seen.items():
    out = f"reports/preds/{c[:-5]}-test.npz"
    if os.path.exists("checkpoints/" + c) and not os.path.exists(out):
        print(c, k, stocks)
PYEOF
echo "$(wc -l < reports/preds_todo.txt) checkpoints to export | $(date)"
while read -r CKPT K STOCKS; do
  $PY evaluate_sequential.py --checkpoint "checkpoints/$CKPT" --k "$K" --stocks "$STOCKS" \
    --split test --save_preds reports/preds --no_append < /dev/null > reports/export_last.log 2>&1
  grep -m1 "macro F1" reports/export_last.log; grep "^-> predictions" reports/export_last.log
done < reports/preds_todo.txt
echo "================ done $(date) ================"
