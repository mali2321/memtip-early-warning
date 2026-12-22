#!/usr/bin/env bash
# Paper analyses, batch 3: memory-aware competitors, size-adjusted comparison, NGRIP application, new figures.
# Resumable: if interrupted, run the same command again (sim_compare.py keeps finished cells).
set -uo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=0   # version 1 analyses: no winsorizing (version 2 is run_v2.sh)
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")
REPS=${REPS:-500}
mkdir -p output

echo "== 1/4 NGRIP data (download and description of the files)"
python download_ngrip.py ../ngrip_data output/ngrip_inspect.txt || echo "!! NGRIP download failed"

echo "== 2/4 NGRIP analysis (main: 5-year grid, segments of 64; sensitivity: segments of 128; 10-year grid)"
python ngrip_analyze.py ../ngrip_data output/ngrip "$NW" \
    || echo "!! NGRIP analysis failed: send the lines above and output/ngrip_inspect.txt"

echo "== 3/4 Size-adjusted comparison (44 cells x $REPS replicates)"
python sim_compare.py output/compare "$REPS" "$NW" || { echo "!! comparison failed"; exit 1; }

echo "== 4/4 Figures"
python make_paper_figures2.py output
echo "done"
