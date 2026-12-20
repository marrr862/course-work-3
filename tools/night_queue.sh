#!/bin/bash
# Night queue: wait for tools/armenian_seeds.sh, then re-run the whole analysis (tools/reproduce.sh) and compare
# every regenerated report with a snapshot taken just before. Summary: reports/reproduce/night_compare.txt
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "armenian_seeds\.sh" >/dev/null || pgrep -f "fakenews\.(train_transformer|armenian)" >/dev/null; do sleep 60; done
SNAP=reports_snapshot_before_reproduce
rm -rf "$SNAP"; mkdir -p "$SNAP"
rsync -a --include='*/' --include='*.csv' --include='*.json' --exclude='*' reports/ "$SNAP"/
echo "=== $(date '+%F %H:%M') reproduce.sh analysis" > reports/reproduce/night.log
tools/reproduce.sh >> reports/reproduce/night.log 2>&1; status=$?
{
  echo "reproduce.sh exit code: $status (0 = all steps and tests passed)"
  echo "finished: $(date '+%F %H:%M')"
  echo; echo "Reports that changed compared with the snapshot (csv/json):"
  diff -rq "$SNAP" reports --exclude=reproduce 2>&1 | grep -v "^Only in reports" || echo "none"
} > reports/reproduce/night_compare.txt
