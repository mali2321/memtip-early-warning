"""Monte Carlo uncertainty of the power comparisons (worst-case calibrated thresholds).

Usage:
    python power_ci.py [OUT_DIR=output_v2] [B=2000]

For each record length, mean power over the tipping scenarios is computed for every method, with its Monte
Carlo standard error, and the paired difference MemTip minus each competitor is given with a 95% bootstrap
interval. Every method is applied to the same simulated series, so replicates are resampled jointly (paired)
within each scenario. In-model results use output_v2/compare_raw.csv and compare_thresholds.csv
(tipping scenarios A1-A5); off-model results use offmodel_raw.csv with the same thresholds (T1-T4).
Writes OUT_DIR/power_ci.csv and prints it.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comparators as cp  # noqa: E402
import sim_compare as sc  # noqa: E402
import sim_offmodel as so  # noqa: E402

METHODS = cp.METHODS_ALL[:8]
MEMTIP = "memtip"


def alarms(df, thr, n):
    return {stat: (np.asarray(cp.eff_stat(df, stat), dtype=float) > thr[(n, stat)]).astype(float) for stat, _ in METHODS}


def analyse(raw, thr, truth_of, study, B, rng):
    rows = []
    for n, dn in raw.groupby("n"):
        tips = [c for c in sorted(dn.code.unique()) if truth_of(c) == "tipping"]
        A = {c: alarms(dn[dn.code == c], thr, n) for c in tips}
        point = {s: np.mean([A[c][s].mean() for c in tips]) for s, _ in METHODS}
        mcse = {s: np.sqrt(np.sum([A[c][s].var(ddof=1) / len(A[c][s]) for c in tips])) / len(tips)
                for s, _ in METHODS}
        boot = {s: np.empty(B) for s, _ in METHODS}
        for b in range(B):
            idx = {c: rng.integers(0, len(A[c][MEMTIP]), len(A[c][MEMTIP])) for c in tips}
            for s, _ in METHODS:
                boot[s][b] = np.mean([A[c][s][idx[c]].mean() for c in tips])
        for s, lab in METHODS:
            diff = boot[MEMTIP] - boot[s]
            rows.append(dict(study=study, n=n, scenarios=" ".join(tips), method=lab, power=point[s],
                             mc_se=mcse[s], diff_memtip_minus_method=point[MEMTIP] - point[s],
                             diff_lo95=float(np.quantile(diff, 0.025)) if s != MEMTIP else np.nan,
                             diff_hi95=float(np.quantile(diff, 0.975)) if s != MEMTIP else np.nan))
    return rows


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_v2")
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    t = pd.read_csv(os.path.join(out, "compare_thresholds.csv"))
    thr = {(int(r.n), r.stat): float(r.thr_worst) for r in t.itertuples()}
    rng = np.random.default_rng(2033)
    rows = analyse(pd.read_csv(os.path.join(out, "compare_raw.csv")), thr, lambda c: sc.SCEN[c][1],
                   "in-model", B, rng)
    off = pd.read_csv(os.path.join(out, "offmodel_raw.csv"))
    rows += analyse(off, thr, lambda c: so.SCEN[c][1], "off-model", B, rng)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "power_ci.csv"), index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
