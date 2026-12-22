#!/usr/bin/env bash
# Inputs shared by both versions of the analysis: VitalDB windows, NGRIP download, the abstention simulation of
# Fig. 4 and the propofol feasibility table (S20). Run first, with the virtual environment active, after
# download_vitaldb.py has written ../vitaldb_data.
set -euo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=0
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")
mkdir -p work output
echo "== VitalDB windows"
python build_cohort.py ../vitaldb_data work
echo "== NGRIP data"
python download_ngrip.py ../ngrip_data output/ngrip_inspect.txt
echo "== abstention against t_c/T (Fig. 4)"
python fisher_grid.py output/fisher_grid 200 "$NW"
echo "== check of Theorem 1 (memory known)"
python fisher_known.py output/fisher_known 200 "$NW"
echo "== propofol feasibility (Table S20)"
python propofol_feasibility.py ../vitaldb_data ../vitaldb_eeg output/propofol_feasibility.csv 30
echo "done"
