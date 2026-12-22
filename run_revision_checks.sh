#!/usr/bin/env bash
# Additional checks before submission: trend information bound (Corollary 1), Monte Carlo uncertainty of the
# power comparisons, and sensitivity of the winsorizing constant (k = 3, 6 against k = 4).
# Run with the virtual environment active. Results go to output_v2/.
set -euo pipefail
cd "$(dirname "$0")"
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")
echo "== 1/3 fisher_trend ($(date '+%H:%M'))"
python fisher_trend.py output_v2/fisher_trend 200 "$NW"
echo "== 2/3 power_ci ($(date '+%H:%M'))"
python power_ci.py output_v2 2000
echo "== 3/3 winsorizing constant ($(date '+%H:%M'))"
python sim_robust_tails.py output_v2/clipk 500 "$NW" clip3,clip6
echo "done ($(date '+%H:%M'))"
