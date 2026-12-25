# Memory or tipping point? Replication package

Code and result tables for: M. A. BALCI, "Which kinds of memory can be told from critical slowing down in a short record?". Author: Mehmet Ali BALCI, Department of Mathematics, Faculty of Science,
Mugla Sitki Kocman University, Mugla, Turkiye (mehmetalibalci@mu.edu.tr, ORCID 0000-0003-1465-7153).
The MIT license covers the code. The package contains derived scores, coded window identifiers, summary tables, figures and processed ice-core segments. It contains no raw clinical waveforms.

## Data sources and scope

The pressure and EEG analyses use existing, publicly released, de-identified recordings. No new clinical recordings were obtained. The semisynthetic experiment adds filters to real pressure backgrounds. Cite the original providers and follow their terms when using these resources.

- [VitalDB](https://physionet.org/content/vitaldb/1.0.0/), CC BY 4.0. The scripts use the [VitalDB API](https://vitaldb.net/).
- [CHB-MIT](https://physionet.org/content/chbmit/1.0.0/), Open Data Commons Attribution License 1.0.
- [Siena](https://physionet.org/content/siena-scalp-eeg/1.0.0/), CC BY 4.0.
- [Optical tweezers tutorial](https://github.com/softmatterlab/OpticalTweezersTutorial), commit `5954c09` (Gieseler et al. 2021). Downloaded by `optical_trap_control.py`; not redistributed here.
- [NGRIP and Greenland chronology](https://nbi.ku.dk/english/research/pice/centre-for-ice-and-climate/data/). See the manuscript for source publications.

The original Siena protocol is preserved at commit `946d325`. Its background counts CHB-MIT case codes. The final analysis groups two recordings of the same individual for participant-level resampling. The Siena matched analysis did not reach the protocol minimum of six people.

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
| 3 | `bash run_v1.sh` | the analyses without winsorizing (`output/`; Tables S11-S13 and the discovery analysis behind the Siena protocol) |
| 4 | `bash run_siena.sh`, `bash run_siena_sensitivity.sh` | prespecified Siena analysis and its sensitivity analyses (Fig. 7f, Tables S17, S25) |
| 5 | `bash run_v2.sh` | all winsorized analyses and figures (`output_v2/`), the version reported in the paper |
| 6 | `bash run_v2_eeg_sens.sh` | CHB-MIT sensitivity analyses (Table S16) |
| 7 | `bash run_robustness.sh` | Tables S21-S24, S26 and S27 |
| 8 | `python prepare_submission.py` | figures in manuscript order, supplementary tables, this package |

Run in a clean directory without the distributed output folders to force new fits. To redraw only the figures from the supplied outputs, use

    python participant_checks.py
    python make_paper_figures.py output_v2
    python make_paper_figures2.py output_v2
    python make_paper_figures3.py output_v2

The CHB-MIT panel uses 22 participant clusters, pooling chb01 and chb21. The original 23-case results remain in eeg_methods.csv. The added script also checks the linked pairs in Table V. Figure labels use slowing for the simulation class called tipping in the code.
Panel f of Fig. 7 is read from `output/siena_methods.csv`: rerun step 18 of `run_v2.sh` (delete
`output_v2/.done/18_figures` and run it again) after step 4 if the primary Siena outputs change.
`python manuscript_numbers.py` prints key numbers quoted in the text from the stored result files. It needs only the
tables in this package, as does `bash run_robustness.sh --summary`. The other steps need the data of step 1.

## Two versions of the pre-processing

- Version 2 (`output_v2/`, reported in the paper): every series is winsorized at its median +- 4 x 1.4826 x MAD
  before every method.
- Version 1 (`output/`): no winsorizing (`MEMTIP_CLIP_K=0`, set inside the scripts). The Siena analysis was
  specified in advance with version 1 (`PREREGISTRATION_siena.md`); its winsorized run is a sensitivity analysis.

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
| `exact_information.py`, `check_theorem2.py` | Fig. 1, Tables S28 and S29 (exact Gaussian likelihood); numerical check of Theorem 2 and Corollary 2 |
| `PROTOCOL_optical_trap.md`, `optical_trap_control.py`, `make_trap_figure.py` | optical-trap positive control: protocol, analysis, Fig. 5 (both controls) and Tables S30-S33 |
| `PROTOCOL_optical_trap_memory.md`, `optical_trap_memory.py` | same recordings with the memory of the measured force changed at fixed stiffness: protocol and analysis (Tables S34, S35) |
| `PROTOCOL_optical_trap_color.md`, `optical_trap_color.py` | same recordings with kinds of memory that MemTip does not model: protocol and analysis (Table III, Tables S36, S37) |
| `robustness_checks.py` | role of abstention, intervals by recording, dependence between segments (Tables S43-S45); uses stored results |
| `trials/` | trials on simulated data made before the trap protocols were fixed |
| `viscoelastic_spectrum.py` | spectrum of the open recording in a viscoelastic fluid: not described by the fractional model (Limitations) |
| `check_corollary2_drift.py` | Corollary 2 when H itself drifts, and the effect of the assumed amplitude law |
| `check_independence.py` | linear independence of the matrices in Theorem 3 at n = 6 (Lemma 2; needs mpmath) |
| `PROTOCOL_optical_trap_short.md`, `optical_trap_short.py`, `optical_trap_short_posthoc.py`, `short_records.py` | trap recordings cut into pieces as long as the recovery time: protocol and analysis; post hoc diagnosis; simulation check of Theorem 3 (Tables S41, S42) |
| `power_ci.py`, `power_sensitivity.py` | power comparisons with fixed and with re-estimated thresholds |
| `make_paper_figures.py`, `make_paper_figures2.py`, `make_paper_figures3.py` | figures |
| `make_manuscript_figures.py` | Figs. 2-4 with the method names used in the paper |
| `prepare_submission.py`, `manuscript_numbers.py`, `check_package.py` | submission files, quoted numbers, smoke test |
| `download_*.py` | data downloads |

Figure files: Fig. 1 `fig_memory_price.png`, Fig. 2 `fig3_abstention_identifiability.png`, Fig. 3 `fig1_twin_series.png`,
Fig. 4 `fig6_honesty_plane.png`, Fig. 5 `fig_trap.png`, Fig. S6 `fig10_vitaldb_audit.png`, Fig. S1 `fig7_verdict_waffle.png`, Fig. S2
`figS2_verdict_waffle_3600.png`, Fig. S3 `fig9_real_background_benchmark.png`, Fig. S4 `fig5_eeg_levels_and_auroc.png`,
Fig. S5 `fig8_ngrip_atlas.png`. Other text in this file and `prepare_submission.py` use the figure numbers of an earlier
version of the manuscript.

## Additional reproducibility notes

The optical-trap protocol was made public in commit `53806f8` before the script was run. To repeat it, run `python optical_trap_control.py ../optical_trap_data output_v2`, `python optical_trap_memory.py ../optical_trap_data output_v2` (protocol public in commit `6084e3c` before the run), `python optical_trap_color.py ../optical_trap_data output_v2` (commit `639a896`) and then `python make_trap_figure.py ../optical_trap_data output_v2`.

Run `python validation_checks.py` after `python participant_checks.py` to reproduce Table S27 and the exact paired test using the distributed files. Each simulated record is tested once, with thresholds learned on the other four folds. The file `output_v2/crossfit_cells.csv` contains counts for each scenario. To recompute the two pressure AUROCs from the locally built cohort, run `python validation_checks.py work/vitaldb_pilot_cohort.csv` after steps 2 and 5. The package includes the aggregate comparison in `output_v2/pressure_auc_sensitivity.csv`. It does not include the local cohort file.

Run python gate_sensitivity.py for the post hoc cutoff analysis (Table S26). The 0.5 cutoff at n=450 leaves fewer than 5% of each null eligible. That threshold is undefined as a finite calibrated score and is omitted. Table S26 and the main analysis are based on the same records. The comparison is descriptive. The robustness script disables the automatic second clipping step for the explicit clip3 and clip6 transformations. This preserves the intended k values on fresh runs. Stored model scores were unchanged. Run python participant_checks.py before recreating figures. Refer to the Supplementary Material for formatted tables. Generated Markdown contains intermediate results, including variants not shown in the article.
