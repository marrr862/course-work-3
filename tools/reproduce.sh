#!/bin/bash
# One command for the whole FakeNewsNet / LIAR pipeline.
#
#   tools/reproduce.sh            # analysis only: re-computes every report from saved predictions (~1-2 h, CPU)
#   tools/reproduce.sh full       # full training of stages 1-6, Armenian and CoAID first, then the analysis (~20 h on an M4)
#   tools/reproduce.sh tests      # only the test suite
#
# Raw data are found by fakenews.train itself (data/raw/ first).
# Every step logs to reports/reproduce/<step>.log and the script stops at the first failure.
set -euo pipefail
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6  # keep MPS from swapping
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=reports/reproduce; mkdir -p "$LOG"

step() {  # step <name> <python -m args...>
  local name=$1; shift
  echo "=== $(date '+%H:%M') $name"
  if ! "$PY" -m "$@" > "$LOG/$name.log" 2>&1; then
    echo "!!! $name failed, see $LOG/$name.log"; tail -20 "$LOG/$name.log"; exit 1
  fi
}

train() {
  step 1_stage1        fakenews.train   # raw data: data/raw/ or ../dataset and ~/Desktop/liar_dataset
  step 1_encoder       fakenews.setup_encoder
  step 1_optimize      fakenews.optimize
  step 1_activate      fakenews.activate_optimized
  step 2_stacking      fakenews.improve_v2
  step 3_roberta       fakenews.train_large --dataset fakenewsnet --model roberta-base
  step 4_electra       fakenews.train_transformer --dataset fakenewsnet --model google/electra-base-discriminator --tag electra
  step 4_rb_url        fakenews.train_transformer --dataset fakenewsnet --model roberta-base --input url_title --tag rb_url
  step 4_liar_rb_meta  fakenews.train_transformer --dataset liar --model roberta-base --input liar_meta --tag rb_meta --max-len 128
  step 4_stack         fakenews.stack_v4 --build
  step 5_social        fakenews.social
  step evidence        fakenews.build_evidence
  step verifier        fakenews.setup_verifier
  step translate       fakenews.translate --download
  for s in 7 2026; do
    step seed_electra_$s fakenews.train_transformer --dataset fakenewsnet --model google/electra-base-discriminator \
         --tag electra_s$s --seed $s --report-dir reports/seeds --model-dir models/seeds
    step seed_rb_url_$s  fakenews.train_transformer --dataset fakenewsnet --model roberta-base --input url_title \
         --tag rb_url_s$s --seed $s --report-dir reports/seeds --model-dir models/seeds
  done
  # stage 6: DeBERTa-v3 as an extra stack component (negative result, stage 4 stays deployed)
  step 6_deberta       fakenews.train_transformer --dataset fakenewsnet --model microsoft/deberta-v3-base --tag deberta \
       --batch 16 --report-dir reports/v6 --model-dir models/v6
  step 6_deberta_url   fakenews.train_transformer --dataset fakenewsnet --model microsoft/deberta-v3-base --input url_title \
       --tag deberta_url --batch 16 --report-dir reports/v6 --model-dir models/v6
  # Armenian: NLLB EN->HY for every headline, HY->EN for valid/test (~4 h on CPU), then direct Armenian models.
  # --freeze-embeddings: XLM-R's 250k-word vocabulary does not fit in MPS memory otherwise.
  step hy_translate    fakenews.armenian translate
  step hy_back_test    fakenews.armenian back-translate --split test
  step hy_back_valid   fakenews.armenian back-translate --split valid
  local T="--batch 16 --freeze-embeddings --report-dir reports/armenian --model-dir models/armenian"
  local ATE=Metric-AI/armenian-text-embeddings-2-base
  step hy_ate2_mix     fakenews.train_transformer --model $ATE --input title_mix --tag ate2_mix $T
  step hy_ate2_hy      fakenews.train_transformer --model $ATE --input title_hy --tag ate2_hy $T
  step hy_xlmr_mix     fakenews.train_transformer --model FacebookAI/xlm-roberta-base --input title_mix --tag xlmr_mix $T
  step hy_ate2l_mix    fakenews.train_transformer --model Metric-AI/armenian-text-embeddings-2-large --input title_mix --tag ate2l_mix $T  # ~4 h
  for s in 7 2026; do
    step hy_xlmr_mix_s$s fakenews.train_transformer --model FacebookAI/xlm-roberta-base --input title_mix --tag xlmr_mix_s$s \
         --seed $s --batch 16 --freeze-embeddings --report-dir reports/armenian_seeds --model-dir models/armenian_seeds
  done
  # health topic: CoAID (data/raw/coaid/*_News*COVID-19.csv from github.com/cuilimeng/CoAID)
  step coaid_prepare   fakenews.coaid prepare
  step coaid_rb_both   fakenews.train_transformer --dataset fnn_coaid --model roberta-base --tag rb_title \
       --report-dir reports/coaid --model-dir models/coaid
  step coaid_rb_fnn    fakenews.train_transformer --dataset fnn_coaid_fnntrain --model roberta-base --tag rb_title \
       --report-dir reports/coaid --model-dir models/coaid
  step coaid_rb_plain  fakenews.train_transformer --dataset fnn_coaid_plain --model roberta-base --tag rb_title \
       --report-dir reports/coaid --model-dir models/coaid
  # politics up to today: PolitiFact 2007-2026 (LIAR2 + own crawl; collect ~45 min of network, build is offline)
  [ -f data/raw/politifact2026/politifact_2023_2026.csv ] || step pf26_collect fakenews.politifact2026 collect
  step pf26_build      fakenews.politifact2026 build
  step pf26_rb_meta    fakenews.train_transformer --dataset politifact2026 --input liar_meta --model roberta-base --tag rb_meta \
       --max-len 128 --report-dir reports/politifact2026 --model-dir models/politifact2026
  # Ayb (Metric-AI, gated licence CC-BY-NC-4.0, ~9 GB) is not part of the pipeline: tools/run_ayb.sh
}

analysis() {
  step error_analysis   fakenews.error_analysis
  step social_audit     fakenews.social_audit
  step llm_baseline     fakenews.llm_baseline          # uses the jsonl cache in reports/llm; needs Ollama only for new items
  step significance     fakenews.significance
  step seed_variance    fakenews.seed_variance
  step extra            fakenews.extra_experiments
  step translation_eval fakenews.eval_translation
  step uncertainty      fakenews.uncertainty      # 'model is not sure' band for the web app
  step leakage          fakenews.leakage          # near-duplicates between train and test
  step explain_check    fakenews.explain_check    # are the word explanations faithful? (deletion test)
  step fresh            fakenews.fresh evaluate   # 2025-2026 PolitiFact claims (data/raw/fresh; cached predictions)
  if [ -f reports/politifact2026/politifact2026_rb_meta_test.npy ]; then
    step pf26_evaluate fakenews.politifact2026 evaluate   # LIAR 2007-2016 model vs models trained on 2007-2024
  else echo "=== skip politifact2026 evaluate (no RoBERTa predictions; tools/reproduce.sh full trains it)"; fi
  step stage6           fakenews.stage6
  if [ -d models/armenian ]; then   # these read the Armenian checkpoints, which the handoff archive leaves out
    step hy_evaluate      fakenews.armenian evaluate
    step hy_combine       fakenews.armenian combine
    step hy_combine_seeds fakenews.armenian combine-seeds
    step hy_build_combine fakenews.armenian build-combine   # models/armenian_combine.joblib (site's Armenian mode)
  else echo "=== skip Armenian checkpoint steps (no models/armenian; tools/reproduce.sh full trains them)"; fi
  step coaid_zero_shot  fakenews.coaid zero-shot
  step coaid_by_topic   fakenews.coaid by-topic
  if [ -d models/coaid ]; then step coaid_style fakenews.coaid style-check
  else echo "=== skip coaid style-check (no models/coaid)"; fi
}

case "${1:-analysis}" in
  full)     train; analysis ;;
  analysis) analysis ;;
  tests)    ;;
  *) echo "usage: $0 [analysis|full|tests]"; exit 2 ;;
esac
echo "=== $(date '+%H:%M') tests"
"$PY" -m pytest -q
echo "=== done; logs in $LOG/"
