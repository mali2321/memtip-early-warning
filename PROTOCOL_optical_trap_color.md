# Protocol: kinds of memory that MemTip does not model

Written after the first two controls had been run and before any statistic was computed on the records described here.
Commit this file and `optical_trap_color.py` to the public repository before running the script on the recordings.

## Purpose

In the second control the memory of the forcing was changed by a fractional filter, which belongs to the family that
MemTip fits. Here the change is of a kind that MemTip does not fit. The aim is to measure how far the test is misled.
The trap is not softened in any arm, so every alarm is a false alarm.

## What was known before writing this protocol

A trial on a simulated Ornstein-Uhlenbeck process with the three measured recovery times (50 records per power, n = 3600,
N1 thresholds) gave these MemTip alarm rates: 0.28 when the correlation time of the forcing rose to 0.25 t_c, 0.59
when it rose to 0.5 t_c, and 0.05 when the order of relaxation fell from 1 to 0.7. We therefore expect the test to be
misled by exponentially correlated forcing. A final check of
the script on 10 simulated records per power also included a rising order and gave 0.17 (5 of 30). The reading rule below
was written after the first trial and before that check. No threshold was changed after the
trial.

There is a reason to expect this. A particle with recovery time t_c under a force with correlation time tau has the
spectrum s / [(1 + (w t_c)^2)(1 + (w tau)^2)], which does not change when t_c and tau are exchanged. A spectrum alone
cannot say which of the two times has grown.

## Records

Constant laser power (9.2, 6.0, 2.3 mW), n = 3600, the same excerpts as the `unchanged` arms of the second control: 31
per block, five blocks, 465 records per arm. The force F_t is computed as in the second control.

- `color 0.25`, `color 0.5`: F_t passes an AR(1) filter at unit gain in variance; its correlation time rises linearly
  from 0 to 0.25 t_c or 0.5 t_c. The filtered force drives the measured relaxation.
- `order falls`, `order rises`: F_t is unchanged and drives a relaxation of order alpha, from 1 to 0.7 or from 0.7 to 1,
  with t_c fixed.

## Analysis and reading of the result

`comparators.analyze_all`, segments of 128, thresholds of `output_v2/compare_thresholds.csv`, unchanged. For each arm,
pooled over the powers, at N1 thresholds: MemTip is called misled if the lower 95% Wilson limit of its alarm rate is
above 0.10, not misled if the upper limit is below 0.15 (the limit of the second control), and undecided otherwise. If
both conditions hold the rate is reported and called misled. All arms, methods, powers and both sets of thresholds are
reported in the paper whatever the result.
