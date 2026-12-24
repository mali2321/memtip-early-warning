# Protocol: positive control with an optically trapped particle

Written before any trend statistic was computed on these recordings. Commit this file, together with
`optical_trap_control.py`, to the public repository before running the script, so that its time stamp
precedes the results.

## What was looked at before writing this protocol

Only the format of the files, the standard deviation of each recording, its power spectrum and the fitted
corner frequency. The spectra are close to those of an Ornstein-Uhlenbeck process (fitted alpha 0.97-1.02,
H 0.48-0.53). Mean corner frequencies were 116, 300 and 481 Hz at 2.3, 6.0 and 9.2 mW, that is t_c = 137, 53
and 33 samples of 10 us. No early-warning statistic, trend or verdict was computed.

## Data

Gieseler et al., Adv. Opt. Photon. 13, 74 (2021), repository github.com/softmatterlab/OpticalTweezersTutorial,
commit 5954c09, files sec_3_calibration/data/Data_x_positions_Exp_I, II, III.mat. One bead of radius 1.03 um,
three laser powers, five recordings of 10^6 positions per power, sampling interval 10 us. The files are
downloaded from the source and are not redistributed here.

## Why this is a positive control

The restoring force is set by the laser power. The recovery time is drag / stiffness, so lowering the power
slows recovery while the fluid, and with it the memory of the forcing, stays the same. The direction and size of
the change are known from the experiment and not from the methods under test.

## Records

- Every 7th sample is kept (one phase only), so that t_c is about 4.7, 7.6 and 19.6 samples, as in scenario A1.
- The mean of each full recording is subtracted. Nothing else is removed.
- A record of n samples consists of three stages cut at multiples of 128 samples (n = 900: 2, 2 and 3 segments;
  1800: 5, 4 and 5; 3600: 9, 9 and 10; the remainder goes to the last stage). Each stage is a contiguous excerpt
  of one recording. Within an arm no sample is used twice.
- Arms: `slowing` 9.2 -> 6.0 -> 2.3 mW; `speeding` 2.3 -> 6.0 -> 9.2 mW; `constant` arms at each of the three
  powers, with the same cuts and splices.
- Recording index r (1-5) is the same in all stages of a record, so each arm has five blocks.
- Up to 500 records per arm and length, split equally over the five blocks. The constant arms draw all three
  stages from the same recording, which limits them to 39 records per block (195 per arm) at n = 3600.

## Analysis

`comparators.analyze_all` with segments of 128, unchanged. Thresholds are those of the simulations
(`output_v2/compare_thresholds.csv`), N1 and worst case, unchanged. An abstention counts as no alarm.

## Outcomes and decision rule (n = 3600, N1 thresholds)

1. Detection: MemTip's alarm rate in `slowing` exceeds that in each `constant` arm, with non-overlapping 95%
   Wilson intervals, and does so in at least four of the five blocks.
2. Attribution: among MemTip verdicts in `slowing`, "Stability-loss warning" is more frequent than
   "Memory-driven change".
3. Size: the upper 95% Wilson limit of MemTip's alarm rate is below 0.10 in the three `constant` arms pooled
   (585 records). The arms are pooled because 195 records are too few to show this for a true rate of 5%.

The control is called passed if 1-3 hold, partly passed if only 1 holds, and failed otherwise. The result is
reported in the paper in every case. Other lengths, the worst-case thresholds, `speeding` and the seven other
methods are secondary and descriptive.

## Limits known in advance

One particle and fifteen recordings: the intervals describe excerpts of these recordings and not a population of
particles. The change is in three steps and not a continuous ramp, and the trap is softened but not lost. Stages
are spliced; the constant arms carry the same splices.
