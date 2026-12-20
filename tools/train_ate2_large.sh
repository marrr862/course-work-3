#!/bin/bash
# ATE-2-large (Metric-AI/armenian-text-embeddings-2-large, multilingual-e5-large base, MIT) on English + Armenian
# headlines, like ate2_mix; then the Armenian evaluation and the translation + model combination.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONUNBUFFERED=1
PY=.venv/bin/python
T="--freeze-embeddings --report-dir reports/armenian --model-dir models/armenian"
$PY -m fakenews.train_transformer --model Metric-AI/armenian-text-embeddings-2-large --input title_mix --tag ate2l_mix --batch 16 $T \
    > reports/armenian_train_ate2l_mix.log 2>&1 \
  || $PY -m fakenews.train_transformer --model Metric-AI/armenian-text-embeddings-2-large --input title_mix --tag ate2l_mix --batch 8 $T \
    > reports/armenian_train_ate2l_mix_b8.log 2>&1   # retry with a smaller batch if MPS ran out of memory
$PY -m fakenews.armenian evaluate > reports/armenian_eval_large.log 2>&1
$PY -m fakenews.armenian combine > reports/armenian_combine_large.log 2>&1
