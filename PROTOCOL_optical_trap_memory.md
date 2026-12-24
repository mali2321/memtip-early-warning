# Protocol: changing the memory of the forcing at fixed trap stiffness

Written after the first control (`PROTOCOL_optical_trap.md`) had been run and before any statistic was computed on
the records described here. Commit this file and `optical_trap_memory.py` to the public repository before running
the script on the recordings.

## What was known before writing this protocol

The results of the first control on the same recordings: unchanged records at constant power, and records in which
the power falls. The recordings are therefore not new. What is new is the change of memory. The script was tried on
a simulated Ornstein-Uhlenbeck process with the three measured recovery times (`--simulate`), to check the code and
the size of the samples. The criteria were set before that trial. Criterion 2 was then changed, as stated below.

In the trial (50 records per arm, n = 3600, N1 thresholds) MemTip alarmed in 9% of the `memory` records and rolling
variance, lag-1 autocorrelation, Morr-Boers and the lambda-only model in 95%, 99%, 98% and 67%. MemTip's verdict was
memory-driven change in 49% and warning in 8% of the `memory` records, and 4% and 84% in `slowing`. Since the trap is
close to an Ornstein-Uhlenbeck process, similar values are expected on the recordings.

## Purpose

In the first control the trap softened and the memory of the forcing did not change. Here the memory of the forcing
changes and the trap does not. A test that separates the two must not report slowing.

## Construction

Sampled at a fixed interval, the trapped particle obeys x_t = phi x_{t-1} + F_t, with phi = exp(-1/t_c) and t_c
given by the corner frequency at each laser power (481, 300 and 116 Hz; stated in the first protocol).

1. F_t is computed from the measured positions. It contains the thermal force, detector noise and any drift.
2. F_t is passed through a fractional filter of order d_t, with weights psi_k(d) = prod_{j<=k} (j-1+d)/j, lags up to
   1000 samples, scaled so that white input keeps its variance at every time. The order goes linearly from 0 to 0.35,
   which takes the Hurst index of the forcing from 0.5 to 0.85. The value 0.35 is the one used for arterial pressure
   (`semisynth.py`) and was not tuned.
3. The filtered force drives the same relaxation, with the same phi.

With d = 0 the measured record is returned. The change of memory is imposed by computation on a measured force; the
stiffness and the force come from the experiment. It is not a physical change of the bath.

## Records

Every 7th sample, lengths 900, 1800 and 3600 and stage lengths as in the first protocol. The 1000 samples before each
record supply the past of the filter. No sample is used twice within an arm. Arms with the same laser powers use the
same excerpts. Five blocks (recording index 1-5), up to 100 records per block. At n = 3600 this gives 31 records per
block at constant power (465 over the three powers) and up to 66 per block with falling power.

Arms: `unchanged` and `memory` (d from 0 to 0.35) at each of the three powers; `slowing` (power falls, d = 0);
`slowing, memory rises` (d from 0 to 0.35); `slowing, memory falls` (d from 0.35 to 0). Unlike in the first control,
the trajectory is continuous where the power changes.

## Analysis

As in the first protocol: `comparators.analyze_all`, segments of 128, thresholds of `output_v2/compare_thresholds.csv`
unchanged. An abstention counts as no alarm.

## Decision rule (n = 3600, N1 thresholds)

0. Informative: at least two of rolling variance, lag-1 autocorrelation, Morr-Boers and the lambda-only model alarm in
   more than 50% of the `memory` records. Otherwise the change was not a confound and the control says nothing.
1. Not misled: the upper 95% Wilson limit of MemTip's alarm rate in the pooled `memory` records is below 0.15. (The
   simulated rate for a drift in H, scenario N3, was 0.078. The simulated trial, with 150 records in place of
   465, gave 0.093 with an upper limit of 0.151 and so missed this criterion by its size. The limit was kept.)
2. Attribution: in the pooled `memory` records "memory-driven change" is more frequent than "stability-loss warning",
   and in the `slowing` records the reverse holds, each with non-overlapping 95% Wilson intervals.
   (First version: each verdict in more than 50% of its records. In the simulated trial the first share was 49%, because
   MemTip abstained in half of the records at 2.3 mW. Abstention is an allowed answer, so the criterion was replaced by
   the comparison used in the first protocol, before any run on the recordings.)

Passed if 0, 1 and 2 hold; partly passed if 0 and one of 1 and 2 hold; failed if 0 holds and neither does. The result
is reported in the paper in every case. Other lengths, the worst-case thresholds, single powers and the two arms in
which stiffness and memory change together are secondary.

## Limits known in advance

The fractional filter is of the family that MemTip fits, so this is a test on measured forces and not a test against an
unknown kind of memory. A change of intrinsic memory (alpha) is not tested. One particle and fifteen recordings.
