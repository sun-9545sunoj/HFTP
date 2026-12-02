#!/usr/bin/env bash
# QRD plan D1: repeat masked pretraining with seeds 1 and 2, then fine-tune and
# linear-probe at 100% and 5% labels (fine-tune seeds 0-2) from each encoder.
# Reuses an existing pretraining checkpoint for a seed if one is present.
# Usage: nohup ./run_robustness.sh > reports/robustness.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
for PS in 1 2; do
  CKPT=$(ls -t checkpoints/pretrain-p5-m0.4-AAPLAMZNGOOGMSFTINTC-s"$PS"-*.ckpt 2>/dev/null | head -1 || true)
  PRETRAIN_SEED=$PS FRACTIONS="1 0.05" REGIMES="finetune probe" ./run_label_efficiency.sh ${CKPT:+"$CKPT"}
done
