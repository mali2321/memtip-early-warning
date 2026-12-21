"""EEG sensitivity: pre-ictal vs interictal comparison matched on time of day and on recording time.

Usage:
    python eeg_clock_match.py DATA_DIR WINDOWS_CSV OUT_PREFIX [MAX_CLOCK_DIFF_H=2] [LEVELS_CSV]

WINDOWS_CSV is the per-window file written by eeg_compare.py (e.g. output/eeg_windows.csv);
LEVELS_CSV (optional) is written by eeg_levels.py and adds window-level autocorrelation and variance.
Clock time and elapsed recording time of each window start are recovered from the summary files.
Matching A: interictal windows of the same case within MAX_CLOCK_DIFF_H hours of clock time (circular).
Matching B: as A, and additionally within 24 h of elapsed recording time (guards against changes over
the monitoring stay, such as medication withdrawal).
For each matching, the case difference is the mean over its pre-ictal windows of (pre-ictal value minus
mean of the matched interictal values); Wilcoxon signed-rank test across cases.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eeg_build as eb  # noqa: E402

PARAMS = ["st_H", "st_alpha", "st_chi", "log_tc", "z_full", "z_memdrift", "tau_var", "tau_ac1", "mb_stat",
          "ac1_level", "logvar_level"]


def clock_table(data_dir):
    rows = []
    for case in sorted(d for d in os.listdir(data_dir) if d.startswith("chb")):
        sp = os.path.join(data_dir, case, f"{case}-summary.txt")
        if not os.path.exists(sp):
            continue
        files = eb.parse_summary(sp)
        if not files:
            continue
        t0 = files[0]["abs_s"]
        allsz = sorted(z for f in files for z in f["abs_sz"])
        for k, (on, _) in enumerate(allsz):
            s = on - eb.LEAD_S - eb.WIN_S
            rows.append(dict(key=f"{case}_pre{k:02d}", start=s, elapsed_h=(s - t0) / 3600))
        for f in files:
            for j in range(2):
                s = f["abs_s"] + j * eb.WIN_S
                rows.append(dict(key=f"{case}_int_{f['name'][:-4]}_{j}", start=s, elapsed_h=(s - t0) / 3600))
    t = pd.DataFrame(rows)
    t["clock_h"] = (t.start % 86400) / 3600.0
    return t[["key", "clock_h", "elapsed_h"]]


def matched(d, col, maxd, max_elapsed):
    diffs = {}
    for case, dc in d.groupby("case"):
        pre = dc[dc.group == "preictal"]; inter = dc[dc.group == "interictal"]
        per = []
        for _, p in pre.iterrows():
            dh = np.abs(inter.clock_h - p.clock_h); dh = np.minimum(dh, 24 - dh)
            ok = dh <= maxd
            if max_elapsed is not None:
                ok &= np.abs(inter.elapsed_h - p.elapsed_h) <= max_elapsed
            m = inter[ok]
            if len(m):
                per.append(p[col] - m[col].mean())
        if per:
            diffs[case] = float(np.mean(per))
    s = pd.Series(diffs, dtype=float)
    pval = wilcoxon(s).pvalue if len(s) >= 5 and (s != 0).any() else np.nan
    return dict(parameter=col, n_cases=len(s), median_case_difference=float(s.median()) if len(s) else np.nan,
                cases_higher_preictal=int((s > 0).sum()), wilcoxon_p=pval)


def main():
    data_dir, win_csv, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
    maxd = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
    d = pd.read_csv(win_csv).merge(clock_table(data_dir), on="key", how="left")
    if len(sys.argv) > 5:
        d = d.merge(pd.read_csv(sys.argv[5]), on="key", how="left")
    cols = [c for c in PARAMS if c in d.columns]
    d["night"] = (d.clock_h >= 22) | (d.clock_h < 8)
    print("night share by group:", d.groupby("group").night.mean().round(3).to_dict())
    print("clock time (h) median by group:", d.groupby("group").clock_h.median().round(1).to_dict())
    print("elapsed recording time (h) median by group:", d.groupby("group").elapsed_h.median().round(1).to_dict())
    pd.set_option("display.width", 200)
    for label, me in (("A_clock", None), ("B_clock_and_elapsed24h", 24.0)):
        out = pd.DataFrame([matched(d, c, maxd, me) for c in cols])
        out.to_csv(prefix + f"_matched_{label}.csv", index=False)
        print(f"\n[{label}] pre-ictal minus matched interictal (clock within {maxd} h"
              + ("" if me is None else ", elapsed within 24 h") + "), case means:")
        print(out.round(3).to_string(index=False))
    d.to_csv(prefix + "_windows_with_clock.csv", index=False)


if __name__ == "__main__":
    main()
