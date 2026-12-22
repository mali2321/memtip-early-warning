#!/usr/bin/env bash
# Full MemTip VitalDB pilot. Run from ~/ilk with the virtual environment active.
# Data: ~/ilk/vitaldb_data (written by download_vitaldb.py)
set -euo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=0   # version 1 analyses: no winsorizing (version 2 is run_v2.sh)
DATA=../vitaldb_data
WORK=work
OUT=output
mkdir -p "$WORK" "$OUT"

echo "== Step 1-2: clean MAP and build windows"
python build_cohort.py "$DATA" "$WORK"

echo "== Step 3-5: window analyses, 30 min"
python run_windows.py "$WORK/windows30.npz" "$WORK/res30.csv" 128

echo "== Step 6: comparison, 30 min"
python analyze_pilot.py "$WORK/res30.csv" "$WORK/vitaldb_pilot_cohort.csv" 30 "$OUT/pilot30"

echo "== Step 3-6: sensitivity analysis, 60 min"
python run_windows.py "$WORK/windows60.npz" "$WORK/res60.csv" 128
python analyze_pilot.py "$WORK/res60.csv" "$WORK/vitaldb_pilot_cohort.csv" 60 "$OUT/pilot60"

echo "== Step 7: simulation check"
python simulate_check.py "$OUT/simulation_check.csv" 100

echo "== Step 8: figures"
python make_figures.py "$OUT"
cp "$WORK/vitaldb_pilot_cohort.csv" "$OUT/"
echo "done: results in $(pwd)/$OUT"
