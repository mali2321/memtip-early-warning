#!/usr/bin/env bash
# Pre-specified replication on the Siena Scalp EEG Database (see PREREGISTRATION_siena.md).
set -euo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=0   # version 1 analyses: no winsorizing (version 2 is run_v2.sh)
DATA=../siena_data
WORK=work_siena
OUT=output
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")
mkdir -p "$WORK"
echo "== 1/4 Windows"
python siena_build.py "$DATA" "$WORK" "$NW"
echo "== 2/4 Window analyses (1-45 Hz without 5-15 Hz)"
python eeg_analyze.py "$WORK" "$WORK/eeg_res.csv" "$NW" 1 45 5-15
echo "== 3/4 Trend comparison and window medians"
python eeg_compare.py "$WORK" "$WORK/eeg_res.csv" "$OUT/siena"
python eeg_levels.py "$WORK" "$OUT/siena_levels.csv"
echo "== 4/4 Pre-specified tests"
python siena_match.py "$WORK" "$OUT/siena_windows.csv" "$OUT/siena" "$OUT/siena_levels.csv"
echo "done"
