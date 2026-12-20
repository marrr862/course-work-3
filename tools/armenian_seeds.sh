#!/bin/bash
# Two more seeds of the XLM-R mix model (≈1 h each on an M4), then the seed check of the Armenian combination:
#   reports/armenian/armenian_combine_seeds.csv
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONUNBUFFERED=1
PY=.venv/bin/python
for s in 7 2026; do
  [ -d models/armenian_seeds/fakenewsnet_xlmr_mix_s$s ] && continue
  $PY -m fakenews.train_transformer --model FacebookAI/xlm-roberta-base --input title_mix --tag xlmr_mix_s$s --seed $s \
      --batch 16 --freeze-embeddings --report-dir reports/armenian_seeds --model-dir models/armenian_seeds \
      > reports/armenian_train_xlmr_mix_s$s.log 2>&1
done
$PY -m fakenews.armenian combine-seeds > reports/armenian_combine_seeds.log 2>&1
