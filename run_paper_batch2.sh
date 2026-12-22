#!/usr/bin/env bash
# Paper analyses, batch 2 (no new data): robustness simulation and empirical check of the Fisher law.
set -euo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=0   # version 1 analyses: no winsorizing (version 2 is run_v2.sh)
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")
echo "== 1/2 Robustness: window length, misspecification, gated rule (21 cells x 300)"
python sim_robustness.py output/sim_robust 300 "$NW"
echo "== 2/2 Fisher law in its own setting (12 cells x 200)"
python fisher_known.py output/fisher_known 200 "$NW"
echo "done"
