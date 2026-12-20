#!/bin/bash
# Ayb 4B (Metric AI): zero-shot fake/real on Armenian headlines, then HY->EN translation of the round-trip sample.
# Waits until the validation back-translation + combine chain and the weight download are finished.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6
while pgrep -f "armenian_combine\.log" >/dev/null || pgrep -f "snapshot_download" >/dev/null \
      || pgrep -f "python -m fakenews\.armenian" >/dev/null; do sleep 30; done
AYB=${1:-Metric-AI/Ayb-0.5-4B}
.venv/bin/python -m fakenews.armenian ayb-classify --ayb $AYB > reports/ayb_classify.log 2>&1
.venv/bin/python -m fakenews.armenian ayb-translate --ayb $AYB > reports/ayb_translate.log 2>&1
echo "done $(date)"
