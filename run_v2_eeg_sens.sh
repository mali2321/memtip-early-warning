#!/usr/bin/env bash
# Version 2 EEG sensitivity analyses (CHB-MIT, winsorized channels from run_v2.sh):
#   eeg30hz  band 1-30 Hz, 5-15 Hz excluded
#   eeg_noexcl  band 1-45 Hz, no band exclusion
# Each: per-window fits, method comparison, clock-time matching. Run after run_v2.sh, venv active.
set -euo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=4
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")
W=work_v2_chbmit
OUT=output_v2

run_one() {  # run_one NAME FMIN FMAX EXCLUDE
    local name=$1 fmin=$2 fmax=$3 ex=$4
    echo "== $name: band $fmin-$fmax Hz, excluded $ex ($(date '+%H:%M'))"
    python eeg_analyze.py "$W" "$W/res_$name.csv" "$NW" "$fmin" "$fmax" "$ex"
    python eeg_compare.py "$W" "$W/res_$name.csv" "$OUT/$name"
    python eeg_clock_match.py ../chbmit_data "$OUT/${name}_windows.csv" "$OUT/$name" 2 "$OUT/eeg_levels.csv"
}

run_one eeg30hz 1 30 5-15
run_one eeg_noexcl 1 45 none
echo "done ($(date '+%H:%M'))"
