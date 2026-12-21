"""EEG application, step 3: pre-ictal versus interictal comparison.

Usage:
    python eeg_compare.py WORK_DIR RESULTS_CSV OUT_PREFIX

Per window, each statistic is the median over its usable channels. Thresholds are leave-one-case-out:
for windows of case c, the 95th percentile of the interictal windows of all other cases.
AUROC confidence intervals resample cases (2000 bootstrap draws, seed 2026).
Memory parameters: pre-ictal minus interictal difference of case means (cases with both groups),
Wilcoxon signed-rank test across cases.
Writes OUT_PREFIX_windows.csv, _methods.csv, _verdicts.csv, _memory.csv and prints them.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

METHODS = [("tau_var", "Variance trend (Kendall tau)"), ("tau_ac1", "Autocorrelation trend (Kendall tau)"),
           ("mb_stat", "Morr-Boers"), ("z_basic", "MemTip basic"), ("z_noise_robust", "MemTip noise-robust"),
           ("z_full", "MemTip full")]
AGG = ["tau_var", "tau_ac1", "mb_stat", "z_basic", "z_noise_robust", "z_full", "b1_full", "se_b1_full",
       "z_memdrift", "h1_full", "st_alpha", "st_H", "st_tc", "st_chi", "st_gamma"]


def auc(pos, neg):
    pos = np.asarray(pos); neg = np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    r = pd.Series(allv).rank().values
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n; z = norm.ppf(0.975)
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def loco_threshold(d, col, absval=False):
    thr = pd.Series(np.nan, index=d.index)
    for c in d.case.unique():
        ref = d[(d.group == "interictal") & (d.case != c)][col]
        ref = ref.abs() if absval else ref
        thr[d.case == c] = np.nanquantile(ref, 0.95)
    return thr


def main():
    work, res_csv, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
    idx = pd.read_csv(os.path.join(work, "eeg_windows.csv"))
    r = pd.read_csv(res_csv)
    r = r[r.ok.astype(str).eq("True")].copy()
    r["adaptive_switched"] = r.adaptive_switched.astype(str).eq("True")
    r["st_tc"] = np.log(r.st_tc.astype(float))  # median of log t_c
    g = r.groupby("key")
    d = g[AGG].median()
    d["n_channels"] = g.size()
    d["switched_share"] = g.adaptive_switched.mean()
    d = d.reset_index().merge(idx[["key", "case", "group"]], on="key")
    d = d.rename(columns={"st_tc": "log_tc"})
    d.to_csv(prefix + "_windows.csv", index=False)
    print("windows:", d.group.value_counts().to_dict(), "cases:", d.case.nunique())

    rng = np.random.default_rng(2026)
    cases = d.case.unique()
    rows = []
    for col, lab in METHODS:
        x = d[col].astype(float)
        thr = loco_threshold(d, col)
        alarm = x > thr
        pre = d.group == "preictal"; inter = d.group == "interictal"
        det = wilson(int(alarm[pre].sum()), int(pre.sum()))
        fa = wilson(int(alarm[inter].sum()), int(inter.sum()))
        a = auc(x[pre].dropna(), x[inter].dropna())
        boots = []
        for _ in range(2000):
            cs = rng.choice(cases, len(cases), replace=True)
            dd = pd.concat([d[d.case == c] for c in cs])
            boots.append(auc(dd[dd.group == "preictal"][col].dropna(), dd[dd.group == "interictal"][col].dropna()))
        lo, hi = np.nanquantile(boots, [0.025, 0.975])
        rows.append(dict(method=lab, detection=det[0], detection_lo=det[1], detection_hi=det[2],
                         false_alarm=fa[0], false_alarm_lo=fa[1], false_alarm_hi=fa[2],
                         auroc=a, auroc_lo=lo, auroc_hi=hi, n_preictal=int(pre.sum()), n_interictal=int(inter.sum())))
    m = pd.DataFrame(rows)
    m.to_csv(prefix + "_methods.csv", index=False)

    thr_b = loco_threshold(d, "z_full"); thr_m = loco_threshold(d, "z_memdrift", absval=True)
    se = d.se_b1_full.astype(float)
    b_sig = d.z_full > thr_b; m_sig = d.z_memdrift.abs() > thr_m
    v = np.where((se > 1) | ~np.isfinite(se), "Unidentifiable",
                 np.where(b_sig & ~m_sig, "Stability-loss warning",
                          np.where(b_sig & m_sig, "Mixed mechanism",
                                   np.where(m_sig, "Memory-driven change", "Stable"))))
    d["verdict"] = v
    vt = pd.crosstab(d.group, d.verdict)
    vt.to_csv(prefix + "_verdicts.csv")

    mem = []
    for col in ["st_H", "st_alpha", "st_chi", "log_tc", "h1_full", "z_memdrift", "b1_full"]:
        cm = d.groupby(["case", "group"])[col].mean().unstack()
        cm = cm.dropna()
        diff = cm["preictal"] - cm["interictal"]
        p = wilcoxon(diff).pvalue if len(diff) >= 5 else np.nan
        mem.append(dict(parameter=col, n_cases=len(diff), median_preictal=float(d[d.group == "preictal"][col].median()),
                        median_interictal=float(d[d.group == "interictal"][col].median()),
                        median_case_difference=float(diff.median()), cases_higher_preictal=int((diff > 0).sum()),
                        wilcoxon_p=p))
    mm = pd.DataFrame(mem)
    mm.to_csv(prefix + "_memory.csv", index=False)

    pd.set_option("display.width", 220)
    print(m.round(3).to_string(index=False))
    print("\nverdicts:\n", vt.to_string())
    print("\nmemory parameters (pre-ictal minus interictal, case means):\n", mm.round(3).to_string(index=False))
    print("\nshare of channel fits switched to the extended model:", round(float(d.switched_share.mean()), 3))


if __name__ == "__main__":
    main()
