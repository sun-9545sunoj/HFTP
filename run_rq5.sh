#!/usr/bin/env bash
# RQ5 (records/2026-11-20_qrd2027_paper_plan.md, 11-12 Dec): pretrain on the 3 small-tick
# stocks only, then fine-tune / probe at f in {1, 0.05} x seeds 0-2 (checkpoint tag -pt3).
set -euo pipefail
cd "$(dirname "$0")"
echo "================ RQ5 pretraining (AAPL,AMZN,GOOG) | $(date) ================"
.venv/bin/python -u pretrain.py --stocks AAPL,AMZN,GOOG --epochs 10 --seed 0
CKPT=$(ls -t checkpoints/pretrain-p5-m0.4-AAPLAMZNGOOG-s0-*.ckpt | head -1)
RUN_TAG=-pt3 FRACTIONS="1 0.05" REGIMES="finetune probe" ./run_label_efficiency.sh "$CKPT"
