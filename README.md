# Memory or tipping point? Replication package

Code and result tables for: M. A. BALCI, "Memory or tipping point? Identifiability limits of early-warning
signals under fractional dynamics". Author: Mehmet Ali BALCI, Department of Mathematics, Faculty of Science,
Mugla Sitki Kocman University, Mugla, Turkiye (mehmetalibalci@mu.edu.tr, ORCID 0000-0003-1465-7153).
License: MIT (code). Data are not redistributed; download scripts are included.

## Quick check

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python check_package.py

This takes about a minute and needs no data. It runs every method on two short series and checks that the result
tables are present.

## Reproducing the paper from raw data

Run every command from this folder; the data folders are written beside it.

| Step | Command | Writes |
| --- | --- | --- |
| 1 | `python download_vitaldb.py ../vitaldb_data`, `python download_chbmit.py ../chbmit_data`, `python download_siena.py ../siena_data` | raw data |
| 2 | `bash run_prepare.sh` | VitalDB windows (`work/`), NGRIP data, Fig. 4 simulation, check of Theorem 1, Table S20 |
| 3 | `bash run_v2.sh` | all winsorized analyses and figures (`output_v2/`), the version reported in the paper |
| 4 | `bash run_v2_eeg_sens.sh` | CHB-MIT sensitivity analyses (Table S16) |
| 5 | `bash run_v1.sh` | the analyses without winsorizing (`output/`; Tables S11-S13 and the discovery analysis behind the pre-registration) |
| 6 | `bash run_siena.sh`, `bash run_siena_sensitivity.sh` | pre-registered Siena analysis and its sensitivity analyses (Fig. 7f, Tables S17, S25) |
| 7 | `bash run_robustness.sh` | Tables S21-S24 |
| 8 | `python prepare_submission.py` | figures in manuscript order, supplementary tables, this package |

Panel f of Fig. 7 is read from `output/siena_methods.csv`: rerun step 18 of `run_v2.sh` (delete
`output_v2/.done/18_figures` and run it again) after step 6 when starting from raw data.
`python manuscript_numbers.py` prints the numbers quoted in the text from the stored result files. It needs only the
tables in this package, as does `bash run_robustness.sh --summary`. The other steps need the data of step 1.

## Two versions of the pre-processing

- Version 2 (`output_v2/`, reported in the paper): every series is winsorized at its median +- 4 x 1.4826 x MAD
  before every method.
- Version 1 (`output/`): no winsorizing (`MEMTIP_CLIP_K=0`, set inside the scripts). The Siena analysis was
  pre-registered with version 1 (`PREREGISTRATION_siena.md`); its winsorized run is a sensitivity analysis.

## Definitions

- MAP cleaning: 20-200 mmHg, jumps > 40 mmHg from the last kept value removed, 2 s grid, gaps > 10 s missing.
- IOH: MAP < 65 mmHg for >= 60 s, first episode only. Window: 30 min ending 1 min before onset; first 15 min of the
  record excluded. Controls: no IOH, window end drawn from the IOH onset-time distribution (seed 2026).
  Exclusions: > 5% missing samples or any vasoactive infusion in the window.
- MemTip verdict: unidentifiable if se(b1) > 1 or not finite; otherwise stability-loss warning, mixed mechanism,
  memory-driven change or stable, from the b1 and memory-drift tests. In the simulations, the VitalDB analysis and the
  real-background benchmark the verdict thresholds (`comparators.verdict_thresholds`) count abstentions as no signal,
  so that warning plus mixed verdicts equal the alarm rate.
- `gamma` in the code is 2(alpha + H - 1)/alpha, the variance exponent with respect to 1/lambda; the paper's gamma,
  with respect to t_c, is 2(alpha + H - 1).

## Files

| File | Role |
| --- | --- |
| `memtip_core.py` | model spectra, Whittle fits, MemTip, Morr-Boers, classical indicators, simulation, cleaning |
| `comparators.py` | competitor methods, winsorizing, shared per-series analysis, verdict rule |
| `build_cohort.py` | VitalDB cleaning, IOH detection, windows, exclusions |
| `sim_compare.py`, `sim_noise.py`, `sim_robustness.py` | in-model simulations, measurement-noise variant, contaminations |
| `sim_offmodel.py`, `sim_robust_tails.py` | off-model simulations; robust pre-processing |
| `vitaldb_compare.py`, `vitaldb_abstention.py`, `analyze_pilot.py` | VitalDB audit |
| `semisynth.py` | real-background benchmark |
| `propofol_feasibility.py` | propofol induction timing |
| `eeg_build.py`, `eeg_analyze.py`, `eeg_compare.py`, `eeg_levels.py`, `eeg_clock_match.py` | CHB-MIT analysis |
| `siena_build.py`, `siena_match.py` | Siena windows and pre-specified tests |
| `ngrip_analyze.py` | NGRIP stadials |
| `fisher_grid.py`, `fisher_known.py`, `fisher_trend.py` | Fig. 4 simulation; numerical checks of Theorem 1 and Corollary 1 |
| `power_ci.py`, `power_sensitivity.py` | power comparisons with fixed and with re-estimated thresholds |
| `make_paper_figures.py`, `make_paper_figures2.py`, `make_paper_figures3.py` | figures |
| `prepare_submission.py`, `manuscript_numbers.py`, `check_package.py` | submission files, quoted numbers, smoke test |
| `download_*.py` | data downloads |

Figure files: Fig. 1 `fig1_twin_series.png`, Fig. 2 `fig6_honesty_plane.png`, Fig. 3 `fig7_verdict_waffle.png`,
Fig. 4 `fig3_abstention_identifiability.png`, Fig. 5 `fig10_vitaldb_audit.png`, Fig. 6
`fig9_real_background_benchmark.png`, Fig. 7 `fig5_eeg_levels_and_auroc.png`, Fig. S1
`figS2_verdict_waffle_3600.png`, Fig. S2 `fig8_ngrip_atlas.png`.
