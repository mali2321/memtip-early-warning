#!/usr/bin/env bash
# Version 1 of the analyses: no winsorizing. Used in the paper for Tables S11, S12 and S13. The CHB-MIT part is the
# discovery analysis on which PREREGISTRATION_siena.md is based; the pre-registered Siena analysis is run_siena.sh.
# Results go to output/.
# Run after run_prepare.sh with the virtual environment active. Resumable: existing *_raw.csv files are reused.
set -euo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=0
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")
REPS=${REPS:-500}
OUT=output
mkdir -p "$OUT"
python sim_compare.py "$OUT/compare" "$REPS" "$NW"
python sim_noise.py "$OUT/sim_noise" "$REPS" "$NW"
python sim_offmodel.py "$OUT/offmodel" "$REPS" "$NW" "$OUT/compare_thresholds.csv"
python sim_robust_tails.py "$OUT/robtails" "$REPS" "$NW"
python vitaldb_compare.py work/windows30.npz work/vitaldb_pilot_cohort.csv "$OUT" "$NW"
python semisynth.py work/windows30.npz work/vitaldb_pilot_cohort.csv "$OUT" 500 "$NW"
python eeg_build.py ../chbmit_data work "$NW"
python eeg_analyze.py work work/eeg_res.csv "$NW" 1 45 5-15
python eeg_compare.py work work/eeg_res.csv "$OUT/eeg"
python eeg_levels.py work "$OUT/eeg_levels.csv"
python eeg_clock_match.py ../chbmit_data "$OUT/eeg_windows.csv" "$OUT/eeg" 2 "$OUT/eeg_levels.csv"
python ngrip_analyze.py ../ngrip_data "$OUT/ngrip" "$NW"
echo "done ($(date '+%H:%M'))"
