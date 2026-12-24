# Protocol: the price of unknown memory in short trap records

Written after the first three controls and before any estimate was computed on the records described here. Commit this
file, `optical_trap_short.py` and `short_records.py` to the public repository before running the script on the recordings.

## Purpose

In the first three controls the recovery time t_c was short compared with the segments. Theorems 2 and 3 concern the
opposite case. Here the recordings are used at their full sampling rate and cut into pieces about as long as t_c.

One such piece says almost nothing about t_c. The information of many independent pieces adds, so the theorems can be
read off the spread of estimates that each use many pieces.

## What was known before writing this protocol

The mean corner frequencies (116, 300, 481 Hz) and full-rate spectra of the recordings, as stated in the first protocol,
and the results of the first three controls. The method was developed on simulated data only. There, pooled
maximum-likelihood estimates had the predicted spread for t_c/T = 1, 10 and 30 (interquartile range over prediction 0.89
to 1.16), but at alpha = 1 they had rare extreme values, and with groups as small as those available here they often ran
away. The control therefore uses one Fisher-scoring step from the calibrated values, which is linear in the data. The
criteria below were set after these simulations. The script gives "passed" on simulated trap data.

## Records

Sampling interval 10 us. Pieces of n = 128 samples at 2.3 mW, 64 at 6.0 mW and 32 at 9.2 mW, so that t_c/T = 1.07, 0.83
and 1.03. Second differences are taken in each piece, which removes its mean and linear trend. All complete pieces are
used: 7812, 15625 and 31250 per recording. In each of the 15 recordings they are divided into 40 groups; group g holds
every 40th piece.

## Analysis

For each group, log t_c is estimated in the exact Gaussian likelihood of the second differences with (a) alpha = 1,
H = 1/2 and sigma known, (b) H and sigma unknown, (c) alpha, H and sigma unknown. The starting point is t_c from the
corner frequency, alpha = 1, H = 1/2 and the noise level of the recording. The spread is the root mean square deviation
of the groups from the mean of their recording, divided by the standard error predicted by the Fisher information.

## Decision rule (all powers together)

1. The spread divided by the prediction is between 0.8 and 1.25 for each of (a), (b) and (c).
2. At each power the observed price (spread relative to (a)) is below 2 for (b) and above 2.5 for (c). The predicted
   prices are 1.16, 1.28 and 1.45 for (b) and 3.4, 3.9 and 5.1 for (c).

Passed if both hold, partly passed if one holds, failed otherwise. The result is reported in the paper in every case.
Secondary: the maximum-likelihood estimate from all pieces of one power, compared with the calibration.

## Limits known in advance

- The trap has alpha = 1, so the price of unknown alpha is a constant and its logarithmic growth is not tested. That is
  checked by simulation only (`short_records.py`).
- t_c/T is about 1 and not much larger. At larger ratios the recordings are too short for the unknown-alpha case.
- The spread tests whether measured records carry the information that the theory assigns to them. It does not test the
  mean of the estimates, which also depends on the calibration and on deviations of the detector from the model.
- Neighbouring pieces are not independent; the second differences and the grouping reduce the dependence.
