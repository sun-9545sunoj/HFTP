#!/usr/bin/env bash
# Patch Transformer study (records/2026-10-18_patch_transformer_and_masked_pretraining.md):
#   E2  masked pretraining (skipped if PRETRAIN_CKPT is given)
#   E1+E3  {scratch, finetune, probe} x label fractions x seeds, each evaluated on test.
# Results are appended to reports/results.jsonl; summarise with summarize_results.py.
#
# Usage: nohup ./run_label_efficiency.sh [PRETRAIN_CKPT] > reports/label_efficiency.log 2>&1 &
# Env overrides: FRACTIONS="1 0.25 0.05 0.01" SEEDS="0 1 2" REGIMES="scratch finetune probe"
#                PRETRAIN_SEED=0 (seed of the pretraining run; non-zero seeds tag checkpoints -ps<seed>)
#                RUN_TAG=-pt3 (explicit checkpoint tag, e.g. for a different pretraining set; scratch runs are skipped)
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python -u"
PARQUET="src/data/LOBSTER_sequential.parquet"
K=20
STOCKS="AAPL,AMZN,GOOG"
TAG="${STOCKS//,/}"
FRACTIONS="${FRACTIONS:-1 0.25 0.05 0.01}"
SEEDS="${SEEDS:-0 1 2}"
REGIMES="${REGIMES:-scratch finetune probe}"
PRETRAIN_SEED="${PRETRAIN_SEED:-0}"
RUN_TAG="${RUN_TAG:-}"; [ -z "$RUN_TAG" ] && [ "$PRETRAIN_SEED" != "0" ] && RUN_TAG="-ps$PRETRAIN_SEED"

PRETRAIN_CKPT="${1:-}"
if [ -z "$PRETRAIN_CKPT" ]; then
  echo "================ E2 pretraining | $(date) ================"
  $PY pretrain.py --stocks AAPL,AMZN,GOOG,MSFT,INTC --epochs 10 --seed "$PRETRAIN_SEED"
  PRETRAIN_CKPT=$(ls -t checkpoints/pretrain-p5-m0.4-AAPLAMZNGOOGMSFTINTC-s"$PRETRAIN_SEED"-*.ckpt | head -1)
fi
echo "-> Pretrained encoder: $PRETRAIN_CKPT"

max_epochs() {  # scale epochs so small-label runs get comparable optimizer steps
  case "$1" in 1) echo 15 ;; 0.25) echo 30 ;; 0.05) echo 60 ;; *) echo 100 ;; esac
}

for F in $FRACTIONS; do
  for SEED in $SEEDS; do
    for REGIME in $REGIMES; do
      EXTRA=(); LR=1e-4; RTAG=""
      case "$REGIME" in
        scratch)  [ -n "$RUN_TAG" ] && continue ;;  # scratch runs don't depend on the pretraining seed
        finetune) EXTRA=(--init_encoder "$PRETRAIN_CKPT"); RTAG="-pt" ;;
        probe)    EXTRA=(--init_encoder "$PRETRAIN_CKPT" --freeze_encoder); LR=1e-3; RTAG="-pt-frz" ;;
      esac
      FTAG=""; [ "$F" != "1" ] && FTAG="-f$F"
      echo "================ $REGIME | f=$F | seed=$SEED | $(date) ================"
      $PY train.py --model_type patch_transformer --dataset_type parquet --file_path "$PARQUET" \
        --k "$K" --stocks "$STOCKS" --pooling last --patch_len 5 \
        --batch_size 256 --epochs "$(max_epochs "$F")" --lr "$LR" --weight_decay 0.01 --dropout 0.2 \
        --loss_type weighted_ce --seed "$SEED" --label_fraction "$F" --run_tag="$RUN_TAG" ${EXTRA[@]+"${EXTRA[@]}"}

      CKPT=$(ls -t checkpoints/enhanced-parquet-patch_transformer-k"$K"-"$TAG""$RTAG""$FTAG""$RUN_TAG"-s"$SEED"-best-*.ckpt | head -1)
      echo "-> Evaluating $CKPT"
      $PY evaluate_sequential.py --checkpoint "$CKPT" --k "$K" --stocks "$STOCKS" --split test
    done
  done
done
echo "================ done $(date) ================"
