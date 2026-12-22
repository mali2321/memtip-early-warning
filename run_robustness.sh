#!/usr/bin/env bash
# Robustness analyses of the Supplementary Material: winsorizing constant (k = 3, 6 against k = 4; Table S21),
# Monte Carlo uncertainty of the power comparisons with fixed thresholds (Table S22), numerical check of
# Corollary 1 (Table S23) and the power comparison with thresholds re-estimated in every bootstrap draw
# (post hoc, Table S24). Run after run_v2.sh with the virtual environment active. Results go to output_v2/.
# To recompute the tables from stored results only, without new simulations:
#     bash run_robustness.sh --summary
set -euo pipefail
cd "$(dirname "$0")"
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")
if [ "${1:-}" = "--summary" ]; then
    python fisher_trend.py output_v2/fisher_trend --summary
else
    echo "== fisher_trend ($(date '+%H:%M'))"
    python fisher_trend.py output_v2/fisher_trend 200 "$NW"
    echo "== winsorizing constant ($(date '+%H:%M'))"
    MEMTIP_CLIP_K=0 python sim_robust_tails.py output_v2/clipk 500 "$NW" clip3,clip6
fi
echo "== power_ci ($(date '+%H:%M'))"
python gate_sensitivity.py
python participant_checks.py
python validation_checks.py
python power_ci.py output_v2 2000
echo "== power_sensitivity ($(date '+%H:%M'))"
python power_sensitivity.py output_v2 output_v2/power_sensitivity
echo "done ($(date '+%H:%M'))"
