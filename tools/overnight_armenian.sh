#!/bin/bash
# Night queue for the Armenian track; runs after the back-translate -> evaluate chain, one heavy job at a time.
#   1) ATE-2 on English + Armenian (title_mix)  -> main Armenian model
#   2) ATE-2 on Armenian only (title_hy)        -> does adding English training data help?
#   3) plain XLM-R base on title_mix            -> does the Armenian-specific ATE-2 beat the generic multilingual model?
#   4) evaluate, so reports/armenian/armenian_test.csv has every model in models/armenian
# Word embeddings are frozen (--freeze-embeddings): with them trainable XLM-R ran out of MPS memory in epoch 2.
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONUNBUFFERED=1
# wait for the whole earlier chain (its shell command line mentions armenian_eval.log), not just the current step
while pgrep -f "armenian_eval\.log" >/dev/null || pgrep -f "fakenews\.(train_transformer|armenian)" >/dev/null; do sleep 30; done
T="--batch 16 --freeze-embeddings --report-dir reports/armenian --model-dir models/armenian"
ATE=Metric-AI/armenian-text-embeddings-2-base
.venv/bin/python -m fakenews.train_transformer --model $ATE --input title_mix --tag ate2_mix $T > reports/armenian_train.log 2>&1
.venv/bin/python -m fakenews.train_transformer --model $ATE --input title_hy --tag ate2_hy $T > reports/armenian_train_ate2_hy.log 2>&1
.venv/bin/python -m fakenews.train_transformer --model FacebookAI/xlm-roberta-base --input title_mix --tag xlmr_mix $T > reports/armenian_train_xlmr_mix.log 2>&1
.venv/bin/python -m fakenews.armenian evaluate > reports/armenian_eval_all.log 2>&1
echo "done $(date)"
