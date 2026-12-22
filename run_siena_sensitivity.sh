#!/usr/bin/env bash
# Pre-specified sensitivity analyses of the Siena replication (PREREGISTRATION_siena.md, section Sensitivity):
#   siena30hz     fit band 1-30 Hz, 5-15 Hz excluded
#   siena_noexcl  fit band 1-45 Hz, no band exclusion
# The unmatched comparison is part of every siena_match.py table. Windows and pre-processing are those of the
# pre-registered analysis (work_siena/, no winsorizing). Run after run_siena.sh, virtual environment active.
# Resumable: finished windows are skipped.
set -euo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=0
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")
W=work_siena
OUT=output

run_one() {  # run_one NAME FMIN FMAX EXCLUDE
    local name=$1 fmin=$2 fmax=$3 ex=$4
    echo "== $name: band $fmin-$fmax Hz, excluded $ex ($(date '+%H:%M'))"
    python eeg_analyze.py "$W" "$W/res_$name.csv" "$NW" "$fmin" "$fmax" "$ex"
    python eeg_compare.py "$W" "$W/res_$name.csv" "$OUT/$name"
    python siena_match.py "$W" "$OUT/${name}_windows.csv" "$OUT/$name" "$OUT/siena_levels.csv"
}

run_one siena30hz 1 30 5-15
run_one siena_noexcl 1 45 none
echo "done ($(date '+%H:%M'))"
