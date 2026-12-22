#!/usr/bin/env bash
# EEG application (CHB-MIT). Run after download_chbmit.py has finished, with the virtual environment active.
set -euo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=0   # version 1 analyses: no winsorizing (version 2 is run_v2.sh)
DATA=../chbmit_data
WORK=work
OUT=output
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")

echo "== 1/3 Pre-ictal and interictal windows"
python eeg_build.py "$DATA" "$WORK" "$NW"

echo "== 2/3 Window analyses (1-45 Hz without 5-15 Hz)"
python eeg_analyze.py "$WORK" "$WORK/eeg_res.csv" "$NW" 1 45 5-15

echo "== 3/3 Comparison"
python eeg_compare.py "$WORK" "$WORK/eeg_res.csv" "$OUT/eeg"
echo "done"
