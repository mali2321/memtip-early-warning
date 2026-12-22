# Memory or tipping point? Replication package

Code and result tables for: M. A. BALCI, "Memory or tipping point? Identifiability limits of early-warning
signals under fractional dynamics" (submitted to Chaos). Author: Mehmet Ali BALCI, Department of Mathematics,
Faculty of Science, Mugla Sitki Kocman University, Mugla, Turkiye (mehmetalibalci@mu.edu.tr,
ORCID 0000-0003-1465-7153). License: MIT (code). Data are not redistributed; download scripts are included.

## Reproducing the paper

1. `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
2. Download the data next to this folder: `python ../download_vitaldb.py` (VitalDB),
   `python download_chbmit.py ../chbmit_data`, `python download_siena.py ../siena_data` and
   `python download_ngrip.py ../ngrip_data output/ngrip_inspect.txt`. `download_vitaldb.py` is included
   in this package; place it one folder above this one, as in the original layout.
3. Build the VitalDB windows (`bash run_all.sh`, first steps) and run `bash run_v2.sh`, then
   `bash run_v2_eeg_sens.sh`. Every number in the paper is in `output_v2/`.
4. `bash run_revision_checks.sh` adds the checks of Tables S21-S24: winsorizing constant
   (`sim_robust_tails.py`, k = 3 and 6), Monte Carlo intervals with fixed thresholds (`power_ci.py`), the numerical
   check of Corollary 1 (`fisher_trend.py`) and the power comparison with thresholds re-estimated in every bootstrap
   draw (`power_sensitivity.py`, post hoc). `bash run_revision_checks.sh --summary` recomputes these tables from
   the stored results without new simulations.
5. `python prepare_submission.py` writes the figures in manuscript order, the supplementary tables (S1-S24) and
   this package. `python revision_numbers.py` prints every number quoted in the text from the result files.

Quick check that the code runs (about a minute, no data needed): `python check_package.py`.

Two ways to reproduce. From raw data: steps 1-5 (several hours; every `*_raw.csv` is rebuilt). From the stored
results in this package: every script reuses an existing `*_raw.csv` and only recomputes summaries, so
`bash run_fix_verdicts.sh` (or deleting the step markers in `output_v2/.done/` and rerunning `run_v2.sh`)
regenerates all tables and figures in minutes. Use a fresh output folder when you want a clean rerun from data.

MemTip verdicts. The thresholds of the five-way verdict are abstention-aware
(`comparators.verdict_thresholds`): a record with se(b1) > 1 counts as no signal, exactly as in the alarm
statistic, so the share of 'stability-loss warning' plus 'mixed mechanism' verdicts equals the reported alarm rate.

Version 1. Every version-1 script (`run_all.sh`, `run_eeg.sh`, `run_siena.sh`, `run_paper_batch*.sh`,
`run_sensitivity.sh`) sets `MEMTIP_CLIP_K=0` explicitly. Panel 7f shows the pre-registered Siena analysis
(version 1, `output/siena_methods.csv`); set `SIENA_PREREG_DIR` to read it from elsewhere.

Figures in the paper: Fig. 1 `fig1_twin_series.png`, Fig. 2 `fig6_honesty_plane.png`, Fig. 3
`fig7_verdict_waffle.png`, Fig. 4 `fig3_abstention_identifiability.png`, Fig. 5 `fig10_vitaldb_audit.png`,
Fig. 6 `fig9_real_background_benchmark.png`, Fig. 7 `fig5_eeg_levels_and_auroc.png`; Fig. S1
`figS2_verdict_waffle_3600.png`, Fig. S2 `fig8_ngrip_atlas.png`.

Version 2 (reported) winsorizes every series at median +- 4 MAD before all methods; `MEMTIP_CLIP_K=0`
reproduces version 1 (`output/`). The Siena analysis was pre-registered (PREREGISTRATION_siena.md) with
version 1.

## Development history (VitalDB pilot)

Question: does a trend in the critical time scale of mean arterial pressure (MAP),
estimated with a fractional spectral model that allows memory and noise to drift
(MemTip), anticipate intraoperative hypotension (IOH) better than classical
early-warning indicators?

## Data

VitalDB open dataset (https://vitaldb.net, CC BY 4.0). Download with
`../download_vitaldb.py`, which writes `../vitaldb_data/` (cases with an arterial
line: MAP, systolic, diastolic, heart rate and vasoactive infusion rates).

## Setup

    cd ~/ilk
    python3 -m venv .venv            # once
    source .venv/bin/activate
    pip install -r analysis/requirements.txt

## Run everything

    bash analysis/run_all.sh

or step by step from `~/ilk/analysis`:

| Step | Command | Output |
| --- | --- | --- |
| 1-2 Cohort | `python build_cohort.py ../vitaldb_data work` | `work/clean/`, `work/windows30.npz`, `work/windows60.npz`, `work/vitaldb_pilot_cohort.csv` |
| 3-5 Methods, 30 min | `python run_windows.py work/windows30.npz work/res30.csv 128` | `work/res30.csv` (one row per window) |
| 6 Comparison, 30 min | `python analyze_pilot.py work/res30.csv work/vitaldb_pilot_cohort.csv 30 output/pilot30` | `output/pilot30_*.csv`, `output/pilot30_memory_summary.json` |
| Sensitivity, 60 min | same two commands with `60` | `output/pilot60_*` |
| 7 Simulation check | `python simulate_check.py output/simulation_check.csv 100` | recovery and alarm rates on known truth |
| 8 Figures | `python make_figures.py output` | `fig_memory_parameters.png`, `fig_method_comparison.png` |

Sensitivity analysis (extended model, 30 min windows): `bash run_sensitivity.sh`.
It refits with H allowed up to 1.45 (non-stationary forcing, spectrum |w|^(1-2H) with
sigma^2 absorbing the constant) and/or with the two lowest Fourier frequencies of each
segment dropped (band-limited Whittle), and repeats the simulation check with scenario S8
(stable process, H = 1.2). Outputs: `output/simcheck_*.csv`, `output/sens30_*`.

Paper analyses, batch 1 (no new data): `bash run_paper_batch1.sh` runs
`detrend_windows.py` (classical signal vs mean drift), `sim_study.py` (size and power of all
methods at N1-calibrated thresholds, 10 scenarios, main and extended models) and
`fisher_grid.py` (precision of t_c and abstention against t_c/T, compared with the Fisher limit).

EEG application data: `python download_chbmit.py ../chbmit_data 4 3` fetches the CHB-MIT
seizure records, their preceding records and 3 interictal records per case, with checksums.

EEG application (after the download): `bash run_eeg.sh` runs `eeg_build.py` (leading seizures,
30 min pre-ictal windows ending 60 s before onset, interictal windows >= 2 h from any seizure,
18 bipolar channels, artefact rejection), `eeg_analyze.py` (adaptive MemTip, Morr-Boers and
classical indicators on 1 min blocks of 2 s periodograms, 1-45 Hz without 5-15 Hz) and
`eeg_compare.py` (leave-one-case-out thresholds, case-bootstrap AUROC, verdicts, memory parameters).

Paper analyses, batch 3: `bash run_paper_batch3.sh` runs `download_ngrip.py` (NGRIP 5 cm d18O and
Rasmussen et al. 2014 Table 2 from the Niels Bohr Institute), `ngrip_analyze.py` (stadials before
Dansgaard-Oeschger warmings, parametric-bootstrap tests for every method), `sim_compare.py` (MemTip against
classical and memory-aware competitors from `comparators.py`: DFA and power-spectrum exponents, time-varying OU,
time-varying fGn; N1-calibrated and worst-case calibrated thresholds) and `make_paper_figures2.py`
(Figs. 1, 5 revised, 6, 7, 8 and S2). Set `REPS=300` before the command for a shorter run.

Off-model check: `python sim_offmodel.py output/offmodel 500` (after `sim_compare.py`) generates series from
mechanisms other than the fractional OU model (ARFIMA filters, a nonlinear quartic well, the saddle-node normal
form, Student-t noise) and applies the thresholds of `output/compare_thresholds.csv` unchanged.
`python sim_robust_tails.py output/robtails 500` repeats in-model and off-model scenarios after MAD clipping
or rank-based normal scores, with thresholds recalibrated on the transformed series.

Version 2 (the version reported in the paper): `bash run_v2.sh` repeats every analysis with 4-MAD
winsorizing as the standard pre-processing for MemTip and all competitors (`comparators.CLIP_K`,
`eeg_build.CLIP_K`) and writes to `output_v2/`; version 1 results stay in `output/`. `MEMTIP_CLIP_K=0`
reproduces version 1. The Siena replication was pre-registered with version 1; its version 2 run is a
sensitivity analysis. The run is resumable (step markers in `output_v2/.done/`).

`run_windows.py` is resumable: if interrupted, run the same command again.
Worker count defaults to (CPU cores - 1); pass it as the last argument to change it.

## Definitions

- MAP cleaning: 20-200 mmHg, jumps > 40 mmHg from the last kept value removed, 2 s grid, gaps > 10 s missing.
- IOH: MAP < 65 mmHg for >= 60 s; first episode only.
- Window: 30 min (sensitivity 60 min) ending 1 min before onset; first 15 min of the record excluded.
- Controls: no IOH; window end drawn from the IOH onset-time distribution (seed 2026).
- Exclusions: > 5% missing samples in the window; any vasoactive infusion rate > 0 in the window.
- Methods: rolling variance and lag-1 autocorrelation (Kendall tau, 99 AR(1) surrogates);
  Morr and Boers (2024) OU red-noise spectrum fitted per segment, trend of log lambda;
  MemTip basic, noise-robust and full (locally stationary Whittle, segments of 128 samples).
- Calibration: controls split in half (seed 2026); each method's threshold is the 95th
  percentile of its statistic in the calibration half; false alarms are measured in the other half.
- Five-way verdict (MemTip full): unidentifiable if se(b1) > 1; otherwise stability-loss warning,
  mixed mechanism, memory-driven change or stable, from the b1 and memory-drift tests.

## Files

| File | Role |
| --- | --- |
| `memtip_core.py` | model spectra, Whittle fits, MemTip, Morr-Boers, classical EWS, simulation, cleaning |
| `build_cohort.py` | cleaning, IOH detection, windows, exclusions |
| `run_windows.py` | parallel per-window analysis |
| `analyze_pilot.py` | calibration, detection, AUROC, verdicts, memory summary |
| `simulate_check.py` | pipeline check on simulated windows |
| `make_figures.py` | figures |
| `comparators.py` | competitor methods and the shared per-series analysis of batch 3 |
| `sim_compare.py` | size-adjusted simulation comparison |
| `download_ngrip.py`, `ngrip_analyze.py` | NGRIP data and application |
| `make_paper_figures2.py` | figures of batch 3 |
| `sim_offmodel.py` | off-model simulation (ARFIMA, nonlinear SDEs, saddle-node, heavy tails) with transferred thresholds |
| `prepare_submission.py`, `run_v2_eeg_sens.sh` | submission figures, supplementary tables and package; EEG sensitivity analyses (version 2) |
| `run_v2.sh`, `vitaldb_abstention.py` | version 2 pipeline (all analyses with clipping) and the abstention table of Fig. 4 |
| `sim_robust_tails.py` | robust pre-processing (MAD clipping, normal scores) against heavy tails, recalibrated thresholds |
| `fisher_trend.py`, `fisher_known.py` | numerical check of Theorem 1 and Corollary 1 (Table S23) |
| `power_ci.py`, `power_sensitivity.py` | power comparisons with fixed thresholds (Table S22) and with recalibrated thresholds (Table S24) |
| `run_revision_checks.sh`, `run_fix_verdicts.sh` | revision checks; recomputation of all summaries from stored results |
| `revision_numbers.py` | prints every number quoted in the manuscript text from the result files |
| `PREREGISTRATION_siena.md` | Siena pre-registration (committed before the Siena analysis) |
