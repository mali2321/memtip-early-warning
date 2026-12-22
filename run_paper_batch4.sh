#!/usr/bin/env bash
# Paper analyses, batch 4: measurement-noise variant, real-data audit, real-background benchmark,
# propofol feasibility (timing and data quality only), new figures. Resumable: rerun the same command.
set -uo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=0   # version 1 analyses: no winsorizing (version 2 is run_v2.sh)
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")
mkdir -p output

echo "== 1/5 MemTip full + measurement noise: simulations (10 cells x 500)"
python sim_noise.py output/sim_noise 500 "$NW" || { echo "!! sim_noise failed"; exit 1; }

echo "== 2/5 Real-data audit on VitalDB windows (simulation thresholds)"
python vitaldb_compare.py work/windows30.npz work/vitaldb_pilot_cohort.csv output "$NW" \
    || echo "!! vitaldb_compare failed"

echo "== 3/5 Real-background benchmark (500 backgrounds x 4 arms)"
python semisynth.py work/windows30.npz work/vitaldb_pilot_cohort.csv output 500 "$NW" \
    || echo "!! semisynth failed"

echo "== 4/5 Propofol feasibility (30 cases; downloads EEG, BIS and Ce tracks)"
python propofol_feasibility.py ../vitaldb_data ../vitaldb_eeg output/propofol_feasibility.csv 30 \
    || echo "!! propofol feasibility failed"

echo "== 5/5 Figures"
python make_paper_figures3.py output
echo "done"
