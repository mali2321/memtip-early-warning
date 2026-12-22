"""Replication cohort: pre-specified tests (see PREREGISTRATION_siena.md).

Usage:
    python siena_match.py WORK_DIR WINDOWS_CSV OUT_PREFIX [LEVELS_CSV]

WINDOWS_CSV is written by eeg_compare.py on WORK_DIR; clock times come from WORK_DIR/eeg_windows.csv.
Primary: case mean of (pre-ictal minus clock-matched interictal, within 2 h), one-sided Wilcoxon
signed-rank tests, H1 (H lower) and H2 (log t_c higher) with Holm correction; H3 (chi lower) uncorrected.
If fewer than 6 cases have matched windows, the replication is declared underpowered and the
unmatched case-level comparison is printed as descriptive.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TESTS = [("H1", "st_H", "less"), ("H2", "log_tc", "greater"), ("H3", "st_chi", "less")]
DESCR = ["st_alpha", "z_full", "z_memdrift", "tau_var", "tau_ac1", "mb_stat", "ac1_level", "logvar_level"]


def case_diffs(d, col, maxd):
    out = {}
    for case, dc in d.groupby("case"):
        pre = dc[dc.group == "preictal"]; inter = dc[dc.group == "interictal"]
        per = []
        for _, p in pre.iterrows():
            if maxd is None:
                m = inter
            else:
                dh = np.abs(inter.clock_h - p.clock_h); dh = np.minimum(dh, 24 - dh)
                m = inter[dh <= maxd]
            if len(m):
                per.append(p[col] - m[col].mean())
        if per:
            out[case] = float(np.mean(per))
    return pd.Series(out, dtype=float)


def run(d, maxd, label):
    rows = []
    for name, col, alt in TESTS + [(c, c, "two-sided") for c in DESCR if c in d.columns]:
        s = case_diffs(d, col, maxd)
        p = wilcoxon(s, alternative=alt).pvalue if len(s) >= 5 and (s != 0).any() else np.nan
        rows.append(dict(test=name, parameter=col, alternative=alt, n_cases=len(s),
                         median_case_difference=float(s.median()) if len(s) else np.nan,
                         cases_higher_preictal=int((s > 0).sum()), p=p))
    r = pd.DataFrame(rows)
    prim = r.test.isin(["H1", "H2"])
    ps = r.loc[prim, "p"].values.astype(float)
    holm = np.full_like(ps, np.nan)  # NA where a p-value could not be computed (fewer than 5 cases)
    fin = np.flatnonzero(np.isfinite(ps))
    order = fin[np.argsort(ps[fin])]
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(order) - rank) * ps[i]))
        holm[i] = run_max
    r["p_holm"] = np.nan
    r.loc[prim, "p_holm"] = holm
    r.insert(0, "comparison", label)
    return r


def main():
    work, win_csv, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
    idx = pd.read_csv(os.path.join(work, "eeg_windows.csv"))[["key", "clock_h"]]
    d = pd.read_csv(win_csv).merge(idx, on="key", how="left")
    if len(sys.argv) > 4:
        d = d.merge(pd.read_csv(sys.argv[4]), on="key", how="left")
    print("windows:", d.group.value_counts().to_dict(), "cases:", d.case.nunique())
    print("cases with both groups:", int(d.groupby("case").group.nunique().eq(2).sum()))
    a = run(d, 2.0, "primary: clock-matched within 2 h")
    n_matched = int(a.loc[a.test == "H1", "n_cases"].iloc[0])
    b = run(d, None, "unmatched (descriptive / sensitivity)")
    out = pd.concat([a, b], ignore_index=True)
    out.to_csv(prefix + "_replication.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(4).to_string(index=False))
    if n_matched < 6:
        print(f"\nONLY {n_matched} CASES HAVE CLOCK-MATCHED WINDOWS: replication declared underpowered "
              "(pre-specified rule); the unmatched comparison is descriptive.")


if __name__ == "__main__":
    main()
