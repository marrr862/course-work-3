#!/bin/bash
# After the ATE-2-large queue: RoBERTa on PolitiFact 2007-2024 (statement + speaker + context), then the comparison
# with the deployed LIAR model on July 2025 .. today. Results: reports/politifact2026/results.csv
cd "$(dirname "$0")/.."
while pgrep -f "tools/(train_ate2_large|after_training)" >/dev/null; do sleep 60; done
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONUNBUFFERED=1
.venv/bin/python -m fakenews.train_transformer --dataset politifact2026 --input liar_meta --model roberta-base --tag rb_meta \
    --max-len 128 --report-dir reports/politifact2026 --model-dir models/politifact2026 > reports/politifact2026_train.log 2>&1
.venv/bin/python -m fakenews.politifact2026 evaluate > reports/politifact2026_evaluate.log 2>&1
