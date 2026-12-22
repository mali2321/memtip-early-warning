#!/usr/bin/env bash
# Consistency fixes before submission.
#  1. MemTip verdict thresholds are now abstention-aware (comparators.verdict_thresholds), so the verdict
#     shares agree with the alarm rates computed from the same rows. Only the summaries are recomputed:
#     every *_raw.csv is reused, so no model is refitted.
#  2. Holm-adjusted p-values are NA where a p-value could not be computed (siena_match.py), for both the
#     pre-registered analysis (output/) and the winsorized sensitivity analysis (output_v2/).
#  3. Corollary 1 check: se(b1) with b0 estimated jointly (information-weighted centring), tables only.
#  4. Figures (panel 7f now shows the pre-registered Siena analysis) and the submission package.
# Run with the virtual environment active.
set -euo pipefail
cd "$(dirname "$0")"
STAMP=$(date '+%Y%m%d_%H%M')
cp -R output_v2 "output_v2_backup_$STAMP"
cp output/siena_replication.csv "output/siena_replication_backup_$STAMP.csv"
echo "backup: output_v2_backup_$STAMP"

for s in 01_sim_compare 02_sim_noise 03_offmodel 04_vitaldb 06_semisynth 16_siena_match 18_figures; do
    rm -f "output_v2/.done/$s"
done
bash run_v2.sh

echo "== pre-registered Siena tests (output/), Holm NA fix"
MEMTIP_CLIP_K=0 python siena_match.py work_siena output/siena_windows.csv output/siena output/siena_levels.csv

echo "== Corollary 1 tables"
python fisher_trend.py output_v2/fisher_trend --summary

echo "== submission package"
python prepare_submission.py
python submission/replication_package/check_package.py
echo "all done ($(date '+%H:%M'))"
