# Pre-specified replication analysis: Siena Scalp EEG Database

Written before any Siena EEG signal was analysed (only file headers and seizure lists were read).
Commit this file to the public repository before running the replication, so that its time stamp
precedes the results.

## Background

In the CHB-MIT discovery cohort (23 paediatric patients, 76 pre-ictal and 163 interictal 30 min
windows), no method detected a within-window trend before seizures, but exploratory comparisons of
fitted parameters showed lower forcing persistence H, a flatter aperiodic exponent chi = 2H + 2alpha - 1
and a longer intrinsic timescale t_c in pre-ictal than in clock-matched interictal windows.

## Hypotheses (one-sided, direction fixed by the discovery cohort)

- H1: H is lower in pre-ictal than in matched interictal windows.
- H2: log t_c is higher in pre-ictal than in matched interictal windows.
- H3 (secondary): chi is lower in pre-ictal than in matched interictal windows.
- H4 (negative control, two-sided): no method detects a within-window trend (AUROC of the trend
  statistics, variance and autocorrelation Kendall tau, Morr-Boers, MemTip, includes 0.5).

## Data and windows (identical to the discovery cohort unless stated)

- 18 bipolar double-banana derivations built from the monopolar 10-20 channels
  (old T3/T4/T5/T6 = new T7/T8/P7/P8); data resampled from 512 Hz to 256 Hz after anti-alias filtering.
- Leading seizures only (>= 90 min after the end of the previous seizure); pre-ictal window 30 min ending
  60 s before the earliest annotated onset (clinical or electrical).
- Interictal windows: 30 min, every sample >= 2 h from any seizure, all non-overlapping windows.
- The EDF header dates are anonymised, so the order of the recording files is unknown. Seizure
  distances (leading-seizure rule, interictal distance) are therefore computed within each file, from the
  header start time and the clock times of the seizure list; a pre-ictal window must lie inside its file.
- Segments of 2 s, 1 min blocks, artefact rules, fit band 1-45 Hz without 5-15 Hz, adaptive MemTip.

## Primary analysis

Clock-matched comparison (interictal windows of the same patient within 2 h of clock time), case mean of
(pre-ictal minus matched interictal), one-sided Wilcoxon signed-rank test across patients, alpha = 0.05
for H1 and H2, Holm correction across H1-H2. H3 and H4 are reported without correction.
If fewer than 6 patients have matched windows, the replication is declared underpowered and the
unmatched patient-level comparison is reported as descriptive only.

## Sensitivity

Fit band 1-30 Hz; no band exclusion; unmatched comparison.
