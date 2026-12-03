#!/usr/bin/env bash
# Leakage ablation (records/2026-12-02_leakage_ablation.md): train each model under a
# deliberately leaky train/val protocol and evaluate on the leak-free test split.
# Compare val vs test with: summarize_results.py --show_val --filter leak
#
# Usage: nohup ./run_leakage_ablation.sh > reports/leakage_ablation.log 2>&1 &
# Env overrides: PROTOCOLS="shuffle_rows random_window_split" SEEDS="0"
#                MODELS="deeplob transformer transformer:mean patch_transformer" EPOCHS=10
#                PARQUET=src/data/LOBSTER_sequential.parquet K=20
#                RUN_TAG="" (e.g. -noisy for the float-noise-label parquet from make_noisy_label_parquet.py)
# PROTOCOLS may include "none" (leak-free reference run).
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python -u"
PARQUET="${PARQUET:-src/data/LOBSTER_sequential.parquet}"
K="${K:-20}"
RUN_TAG="${RUN_TAG:-}"
STOCKS="AAPL,AMZN,GOOG"
TAG="${STOCKS//,/}"
PROTOCOLS="${PROTOCOLS:-shuffle_rows random_window_split}"
SEEDS="${SEEDS:-0}"
MODELS="${MODELS:-deeplob transformer transformer:mean patch_transformer}"
EPOCHS="${EPOCHS:-10}"

for SEED in $SEEDS; do
  for PROTO in $PROTOCOLS; do
    for SPEC in $MODELS; do
      MODEL="${SPEC%%:*}"; POOL="last"; [ "$SPEC" != "$MODEL" ] && POOL="${SPEC#*:}"
      PTAG=""; [ "$POOL" = "mean" ] && PTAG="-mean"
      LTAG=""
      case "$PROTO" in
        shuffle_rows) LTAG="-leakshuf" ;;
        random_window_split) LTAG="-leakrws" ;;
      esac
      echo "================ $MODEL ($POOL) | $PROTO | seed=$SEED | $(date) ================"
      $PY train.py --model_type "$MODEL" --dataset_type parquet --file_path "$PARQUET" \
        --k "$K" --stocks "$STOCKS" --pooling "$POOL" --patch_len 5 \
        --batch_size 256 --epochs "$EPOCHS" --lr 1e-4 --weight_decay 0.01 --dropout 0.2 \
        --loss_type weighted_ce --seed "$SEED" --leak_protocol "$PROTO" --run_tag="$RUN_TAG"

      CKPT=$(ls -t checkpoints/enhanced-parquet-"$MODEL"-k"$K"-"$TAG""$LTAG""$PTAG""$RUN_TAG"-s"$SEED"-best-*.ckpt | head -1)
      echo "-> Evaluating $CKPT"
      $PY evaluate_sequential.py --checkpoint "$CKPT" --k "$K" --stocks "$STOCKS" --split test
    done
  done
done
echo "================ done $(date) ================"
