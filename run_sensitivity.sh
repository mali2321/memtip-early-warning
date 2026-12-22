#!/usr/bin/env bash
# Sensitivity analysis A (30 min windows): extended H range and low-frequency cut-off.
# Run after run_all.sh, with the virtual environment active.
set -euo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=0   # version 1 analyses: no winsorizing (version 2 is run_v2.sh)
WORK=work
OUT=output
COH="$WORK/vitaldb_pilot_cohort.csv"
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")

echo "== Simulation check, main model (adds S8: stable process with drifting forcing)"
python simulate_check.py "$OUT/simcheck_h098_j1.csv" 100 "$NW" 0.98 1
echo "== Simulation check, extended model (H up to 1.45, lowest 2 frequencies dropped)"
python simulate_check.py "$OUT/simcheck_h145_j3.csv" 100 "$NW" 1.45 3

for cfg in "1.45 1" "0.98 3" "1.45 3"; do
  set -- $cfg
  tag="h${1/./}_j$2"
  echo "== VitalDB 30 min, HMAX=$1 JMIN=$2"
  python run_sensitivity.py "$WORK/windows30.npz" "$WORK/sens30_$tag.csv" "$1" "$2" 128 "$NW"
  python analyze_pilot.py "$WORK/sens30_$tag.csv" "$COH" 30 "$OUT/sens30_$tag"
done
echo "done: results in $(pwd)/$OUT (simcheck_*.csv, sens30_*)"
