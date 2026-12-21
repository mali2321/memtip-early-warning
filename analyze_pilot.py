"""Step 6: calibration, detection, AUROC, verdicts and memory parameters.

Usage:
    python analyze_pilot.py RES_CSV COHORT_CSV WINDOW_MIN OUT_PREFIX

Writes OUT_PREFIX_method_comparison.csv, OUT_PREFIX_results.csv,
OUT_PREFIX_verdicts.csv, OUT_PREFIX_abstention_by_T_over_tc.csv and
OUT_PREFIX_memory_summary.json, and prints the main tables.
Controls are split in half (seed 2026): one half sets each method's 95th-percentile
threshold, the other half measures false alarms.
"""
import json
import sys
import numpy as np
import pandas as pd

METHODS = {
    "Rolling variance (Kendall tau)": "tau_var",
    "Lag-1 autocorrelation (Kendall tau)": "tau_ac1",
    "Morr-Boers OU red-noise fit": "mb_stat",
    "MemTip basic": "z_basic",
    "MemTip noise-robust": "z_noise_robust",
    "MemTip full": "z_full",
}
SEED = 2026


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def auroc(pos, neg):
    """Mann-Whitney AUROC: P(stat_pos > stat_neg), ties counted half."""
    pos = np.asarray(pos); neg = np.asarray(neg)
    allv = np.concatenate([pos, neg])
    r = pd.Series(allv).rank().values
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def load(res_csv, cohort_csv, window_min):
    res = pd.read_csv(res_csv)
    coh = pd.read_csv(cohort_csv)
    coh = coh[(coh.window_min == window_min) & coh.group.isin(["IOH", "control"])]
    d = coh.merge(res, left_on="caseid", right_on="key", how="inner")
    d = d[d.ok == True].copy()  # noqa: E712
    rng = np.random.default_rng(SEED)
    ctl = d.index[d.group == "control"].values
    calib = rng.permutation(ctl)[: len(ctl) // 2]
    d["split"] = np.where(d.group == "IOH", "IOH", np.where(d.index.isin(calib), "control_calib", "control_test"))
    return d


def compare(d, n_boot=2000):
    rng = np.random.default_rng(SEED + 1)
    rows = []
    cal = d[d.split == "control_calib"]; tst = d[d.split == "control_test"]; ioh = d[d.split == "IOH"]
    for name, col in METHODS.items():
        thr = np.nanquantile(cal[col], 0.95)
        k_det = int((ioh[col] > thr).sum()); k_fa = int((tst[col] > thr).sum())
        p_det, lo_det, hi_det = wilson(k_det, ioh[col].notna().sum())
        p_fa, lo_fa, hi_fa = wilson(k_fa, tst[col].notna().sum())
        a = auroc(ioh[col].dropna(), tst[col].dropna())
        bs = []
        pi = ioh[col].dropna().values; ni = tst[col].dropna().values
        for _ in range(n_boot):
            bs.append(auroc(rng.choice(pi, len(pi)), rng.choice(ni, len(ni))))
        rows.append(dict(method=name, statistic=col, threshold=thr,
                         detection=p_det, detection_lo=lo_det, detection_hi=hi_det,
                         false_alarm=p_fa, false_alarm_lo=lo_fa, false_alarm_hi=hi_fa,
                         auroc=a, auroc_lo=np.quantile(bs, 0.025), auroc_hi=np.quantile(bs, 0.975),
                         n_ioh=len(pi), n_control_test=len(ni)))
    # classical EWS as usually practised: AR(1)-surrogate p < 0.05, no calibration
    for name, col in (("Rolling variance, surrogate p<0.05", "p_var"), ("Lag-1 autocorrelation, surrogate p<0.05", "p_ac1")):
        allc = d[d.group == "control"]
        p_det, lo_det, hi_det = wilson(int((ioh[col] < 0.05).sum()), len(ioh))
        p_fa, lo_fa, hi_fa = wilson(int((allc[col] < 0.05).sum()), len(allc))
        rows.append(dict(method=name, statistic=col, threshold=0.05, detection=p_det, detection_lo=lo_det,
                         detection_hi=hi_det, false_alarm=p_fa, false_alarm_lo=lo_fa, false_alarm_hi=hi_fa,
                         auroc=np.nan, auroc_lo=np.nan, auroc_hi=np.nan, n_ioh=len(ioh), n_control_test=len(allc)))
    return pd.DataFrame(rows)


def verdicts(d, se_max=1.0):
    cal = d[d.split == "control_calib"]
    thr_b = np.nanquantile(cal.z_full, 0.95)
    thr_m = np.nanquantile(cal.z_memdrift, 0.95)
    se = d.se_b1_full.replace([np.inf], np.nan)
    stab = d.z_full > thr_b
    mem = d.z_memdrift > thr_m
    v = np.where(se.isna() | (se > se_max), "Unidentifiable",
         np.where(stab & ~mem, "Stability-loss warning",
          np.where(stab & mem, "Mixed mechanism",
           np.where(~stab & mem, "Memory-driven change", "Stable"))))
    return pd.Series(v, index=d.index), thr_b, thr_m


def memory_summary(d):
    c = d[d.group == "control"]
    out = dict(n=len(c),
               alpha_median=c.st_alpha.median(), alpha_q1=c.st_alpha.quantile(0.25), alpha_q3=c.st_alpha.quantile(0.75),
               H_median=c.st_H.median(), H_q1=c.st_H.quantile(0.25), H_q3=c.st_H.quantile(0.75),
               gamma_median=c.st_gamma.median(),
               tc_seconds_median=2 * c.st_tc.median(), tc_seconds_q1=2 * c.st_tc.quantile(0.25),
               tc_seconds_q3=2 * c.st_tc.quantile(0.75),
               T_over_tc_median=c.st_T_over_tc.median(),
               share_alpha_lt_0_9=(c.st_alpha < 0.9).mean(), share_H_gt_0_6=(c.st_H > 0.6).mean(),
               share_H_at_upper_bound=(c.st_H >= 0.975).mean(), share_alpha_at_1=(c.st_alpha >= 0.995).mean(),
               share_tc_at_upper_bound=(c.st_tc >= 9900).mean(),
               share_T_over_tc_lt_10=(c.st_T_over_tc < 10).mean())
    return out


def main():
    res_csv, cohort_csv, wmin, prefix = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    pd.set_option("display.width", 220)
    d = load(res_csv, cohort_csv, wmin)
    print("windows analysed:", d.split.value_counts().to_dict())
    d["verdict"], thr_b, thr_m = verdicts(d)
    cmp_ = compare(d)
    cmp_.to_csv(prefix + "_method_comparison.csv", index=False)
    d.to_csv(prefix + "_results.csv", index=False)
    vt = pd.crosstab(d.group, d.verdict)
    vt.to_csv(prefix + "_verdicts.csv")
    d["T_over_tc_tertile"] = pd.qcut(d.st_T_over_tc, 3, labels=["low", "middle", "high"])
    ab = d.groupby("T_over_tc_tertile", observed=True).agg(
        n=("verdict", "size"),
        T_over_tc_median=("st_T_over_tc", "median"),
        abstention=("verdict", lambda s: (s == "Unidentifiable").mean()))
    ab.to_csv(prefix + "_abstention_by_T_over_tc.csv")
    ms = memory_summary(d)
    with open(prefix + "_memory_summary.json", "w") as f:
        json.dump({k: float(v) for k, v in ms.items()}, f, indent=1)
    cols = ["method", "threshold", "detection", "detection_lo", "detection_hi", "false_alarm",
            "false_alarm_lo", "false_alarm_hi", "auroc", "auroc_lo", "auroc_hi", "n_ioh", "n_control_test"]
    print(cmp_[cols].round(3).to_string(index=False))
    print("\nverdicts (counts):\n", vt.to_string())
    print("\nabstention by T/t_c tertile:\n", ab.round(3).to_string())
    print("\nmemory parameters in control windows:")
    for k, v in ms.items():
        print(f"  {k}: {v:.3f}")


if __name__ == "__main__":
    main()
