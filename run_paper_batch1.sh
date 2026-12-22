#!/usr/bin/env bash
# Paper analyses, batch 1 (no new data): detrending check, simulation study, identifiability grid.
# Run after run_all.sh, with the virtual environment active.
set -euo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=0   # version 1 analyses: no winsorizing (version 2 is run_v2.sh)
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")

echo "== 1/3 Detrending check (slowing down vs mean drift), 30 min windows"
python detrend_windows.py work/windows30.npz work/windows30_detrended.npz
python run_windows.py work/windows30_detrended.npz work/res30_detrended.csv 128 "$NW"
python analyze_pilot.py work/res30_detrended.csv work/vitaldb_pilot_cohort.csv 30 output/detrend30

echo "== 2/3 Simulation study: 10 scenarios x 2 models x 300 replicates"
python sim_study.py output/sim_study 300 "$NW"

echo "== 3/3 Identifiability grid: 12 cells x 200 replicates"
python fisher_grid.py output/fisher_grid 200 "$NW"
echo "done"
