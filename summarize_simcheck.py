"""Reprint the simulation-check summary from its CSV (no refitting).

Usage:
    python summarize_simcheck.py output/simulation_check.csv
"""
import sys

import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1])
zc = 1.645
summ = d.groupby("scenario").agg(
    n=("st_alpha", "size"),
    alpha_median=("st_alpha", "median"), H_median=("st_H", "median"),
    tc_median=("st_tc", "median"),
    b1_full_median=("b1_full", "median"),
    alarm_basic=("z_basic", lambda z: (z > zc).mean()),
    alarm_noise_robust=("z_noise_robust", lambda z: (z > zc).mean()),
    alarm_full=("z_full", lambda z: (z > zc).mean()),
    alarm_var_surrogate=("p_var", lambda p: (p < 0.05).mean()),
    alarm_ac1_surrogate=("p_ac1", lambda p: (p < 0.05).mean()),
    abstain_full=("se_b1_full", lambda s: ((s > 1) | ~np.isfinite(s)).mean()))
pd.set_option("display.width", 220)
print(summ.round(3).to_string())
print("truth: t_c = 5 samples and b1 = 0 in S1, S5, S8 (H 0.5 / 0.55->0.90 / 1.2); S7 b1 = 1.386")
