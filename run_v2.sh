#!/usr/bin/env bash
# Version 2 of every analysis in the paper: MemTip and all competitors on series winsorized at
# median +- 4 MAD (comparators.CLIP_K, eeg_build.CLIP_K). Results go to output_v2/ (version 1 stays in output/).
# Run with the virtual environment active. Resumable: rerun the same command after an interruption;
# finished steps are skipped (marker files in output_v2/.done/). Set REPS=300 for a shorter run.
set -uo pipefail
cd "$(dirname "$0")"
export MEMTIP_CLIP_K=4
NW=$(python -c "import os; print(max(1, (os.cpu_count() or 2) - 1))")
REPS=${REPS:-500}
OUT=output_v2
mkdir -p "$OUT/.done"
cp -n output/fisher_grid_summary.csv "$OUT/" 2>/dev/null || true   # theory check (known memory), unchanged

step() {  # step NAME COMMAND...: run once, mark done; stop the whole run if it fails
    local name=$1; shift
    if [ -f "$OUT/.done/$name" ]; then echo "== $name: already done"; return 0; fi
    echo "== $name ($(date '+%H:%M'))"
    if "$@"; then touch "$OUT/.done/$name"; else echo "!! $name failed"; exit 1; fi
}

step 01_sim_compare  python sim_compare.py "$OUT/compare" "$REPS" "$NW"
step 02_sim_noise    python sim_noise.py "$OUT/sim_noise" "$REPS" "$NW"
step 03_offmodel     python sim_offmodel.py "$OUT/offmodel" "$REPS" "$NW" "$OUT/compare_thresholds.csv"
step 04_vitaldb      python vitaldb_compare.py work/windows30.npz work/vitaldb_pilot_cohort.csv "$OUT" "$NW"
step 05_abstention   python vitaldb_abstention.py "$OUT/vitaldb_compare_raw.csv" work/vitaldb_pilot_cohort.csv \
                         "$OUT/adaptive30_abstention_by_T_over_tc.csv"
step 06_semisynth    python semisynth.py work/windows30.npz work/vitaldb_pilot_cohort.csv "$OUT" 500 "$NW"

# CHB-MIT (discovery): new windows with clipped channels
W1=work_v2_chbmit
step 07_eeg_build    python eeg_build.py ../chbmit_data "$W1" "$NW"
step 08_eeg_analyze  python eeg_analyze.py "$W1" "$W1/eeg_res.csv" "$NW" 1 45 5-15
step 09_eeg_compare  python eeg_compare.py "$W1" "$W1/eeg_res.csv" "$OUT/eeg"
step 10_eeg_levels   python eeg_levels.py "$W1" "$OUT/eeg_levels.csv"
step 11_eeg_clock    python eeg_clock_match.py ../chbmit_data "$OUT/eeg_windows.csv" "$OUT/eeg" 2 "$OUT/eeg_levels.csv"

# Siena (pre-registered with version 1; version 2 is reported as a sensitivity analysis)
W2=work_v2_siena
step 12_siena_build  python siena_build.py ../siena_data "$W2" "$NW"
step 13_siena_analyze python eeg_analyze.py "$W2" "$W2/eeg_res.csv" "$NW" 1 45 5-15
step 14_siena_compare python eeg_compare.py "$W2" "$W2/eeg_res.csv" "$OUT/siena"
step 15_siena_levels python eeg_levels.py "$W2" "$OUT/siena_levels.csv"
step 16_siena_match  python siena_match.py "$W2" "$OUT/siena_windows.csv" "$OUT/siena" "$OUT/siena_levels.csv"

# NGRIP (supplementary material)
step 17_ngrip        python ngrip_analyze.py ../ngrip_data "$OUT/ngrip" "$NW"

# Participant bootstrap for CHB-MIT and paired MAP counts
step 17b_checks python participant_checks.py
step 17c_validation python validation_checks.py work/vitaldb_pilot_cohort.csv
# Figures
step 18_figures      bash -c "python make_paper_figures2.py $OUT && python make_paper_figures3.py $OUT && \
                         python -c \"import make_paper_figures as m; m.fig_abstention('$OUT')\""
echo "done ($(date '+%H:%M'))"
