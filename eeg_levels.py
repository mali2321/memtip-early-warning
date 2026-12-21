"""EEG: window-level (not trend) classical indicators, for comparison with the fitted memory parameters.

Usage:
    python eeg_levels.py WORK_DIR OUT_CSV

Per window: median over usable channels of the median lag-8 (31 ms) autocorrelation and of the
log median variance of good 2 s segments.
"""
import os
import sys

import numpy as np
import pandas as pd

work, out_csv = sys.argv[1], sys.argv[2]
idx = pd.read_csv(os.path.join(work, "eeg_windows.csv"))
rows = []
for key in idx[idx.ok].key:
    Z = np.load(os.path.join(work, "eeg_windows", key + ".npz"))
    ac, lv = [], []
    for c in range(len(Z["chans"])):
        if not Z["chan_ok"][c]:
            continue
        g = Z["good"][c]
        ac.append(np.median(Z["segac"][c][g]))
        lv.append(np.log(np.median(Z["segvar"][c][g])))
    rows.append(dict(key=key, ac1_level=float(np.median(ac)), logvar_level=float(np.median(lv))))
pd.DataFrame(rows).to_csv(out_csv, index=False)
print(f"{len(rows)} windows -> {out_csv}")
