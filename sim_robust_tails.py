"""Robust pre-processing against heavy-tailed noise: does it remove MemTip's weakness in off-model scenario O5?

Each simulated series is transformed before every method is applied:
  clip   winsorized at median +- 4 * 1.4826 * MAD (sim_robustness.clip_mad), as used for outliers (N9c)
  clip3, clip6  the same winsorizing at 3 and 6 MAD (sensitivity of the choice k = 4)
  ns     rank-based normal scores, Phi^{-1}((rank - 3/8) / (n + 1/4)) (Blom), a monotone map to a Gaussian
         marginal that keeps the ordering of the values
Because the transform changes the null distribution of every statistic, thresholds are recalibrated within
this run, for each transform and record length, on transformed series:
  N1-calibrated: 95th percentile under N1;
  worst-case calibrated: largest 95th percentile over the in-model nulls N1-N6 (as in sim_compare.py);
  all-null calibrated: largest 95th percentile over N1-N6 and the off-model nulls O1-O5 (the hard test that
  untransformed MemTip failed because of O5).
Scenarios: in-model N1-N6, A1, A3 (sim_compare.py) and off-model O1-O5, T1-T4 (sim_offmodel.py),
at n = 900 and 3600.

Usage:
    python sim_robust_tails.py OUT_PREFIX [REPS=500] [N_WORKERS] [TRANSFORMS=clip,ns]
Writes OUT_PREFIX_raw.csv (resumable), OUT_PREFIX_summary.csv, OUT_PREFIX_thresholds.csv,
OUT_PREFIX_verdicts.csv and prints the main tables.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ["MEMTIP_CLIP_K"] = "0"  # the transforms below are the only pre-processing in this study
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm, rankdata  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comparators as cp  # noqa: E402
import memtip_core as mc  # noqa: E402
import sim_compare as sc  # noqa: E402
import sim_offmodel as so  # noqa: E402
from sim_robustness import clip_mad  # noqa: E402

SEG = 128
NS = (900, 3600)
IN_MODEL = ["N1", "N2", "N3", "N4", "N5", "N6", "A1", "A3"]
OFF_MODEL = list(so.SCEN)
METHODS = cp.METHODS_ALL[:8]


def label(code):
    return sc.SCEN[code][0] if code in sc.SCEN else so.SCEN[code][0]


def truth(code):
    return sc.SCEN[code][1] if code in sc.SCEN else so.SCEN[code][1]


def normal_scores(X):
    n = X.shape[1]
    return norm.ppf((rankdata(X, axis=1) - 0.375) / (n + 0.25))


TRANSFORM = {"clip": clip_mad, "ns": normal_scores,
             "clip3": lambda X: clip_mad(X, 3.0), "clip6": lambda X: clip_mad(X, 6.0)}


def generate(code, n, reps, rng):
    if code in sc.SCEN:
        _, _, path, unit, _ = sc.SCEN[code]
        mc.UNIT_NORM = unit
        X = mc.simulate_windows(path, n, reps, rng)
        mc.UNIT_NORM = False
        return X
    return so.SCEN[code][2](reps, n, rng)[0]


def work(args):
    key, x = args
    r = cp.analyze_all(x, SEG)
    r["key"] = key
    return r


def summarize(raw):
    rows, thr_rows, ver_rows = [], [], []
    for (tr, n), dn in raw.groupby(["transform", "n"]):
        codes = list(dn.code.unique())
        in_nulls = [c for c in codes if c in IN_MODEL and truth(c) != "tipping"]
        all_nulls = [c for c in codes if truth(c) != "tipping"]
        ref = dn[dn.code == "N1"]
        thr1 = {}
        for stat, lab in METHODS:
            q = {c: float(np.quantile(cp.eff_stat(dn[dn.code == c], stat), 0.95)) for c in all_nulls}
            t1 = q["N1"]
            wi = max(in_nulls, key=q.get)
            wa = max(all_nulls, key=q.get)
            tw, ta = q[wi], q[wa]
            thr1[stat] = t1
            thr_rows.append(dict(transform=tr, n=n, method=lab, stat=stat, thr_N1=t1, thr_worst=tw, worst_null=wi,
                                 thr_all=ta, worst_null_all=wa))
            for c, ds in dn.groupby("code"):
                s = cp.eff_stat(ds, stat)
                r = dict(transform=tr, n=n, code=c, scenario=label(c), truth=truth(c),
                         model="in" if c in IN_MODEL else "off", method=lab, stat=stat, replicates=len(ds),
                         fit_ok=float(ds.ok.astype(str).eq("True").mean()),
                         alarm_N1cal=float((s > t1).mean()), alarm_worstcal=float((s > tw).mean()),
                         alarm_allcal=float((s > ta).mean()))
                if stat == "memtip":
                    se = ds.se_b1_full.astype(float)
                    r["abstain"] = float(((se > 1) | ~np.isfinite(se)).mean())
                rows.append(r)
        tb = float(np.nanquantile(ref.z_full.astype(float), 0.95))
        tm = float(np.nanquantile(ref.z_memdrift.astype(float).abs(), 0.95))
        thr_rows.append(dict(transform=tr, n=n, method="MemTip b1 test (raw z)", stat="z_full_raw", thr_N1=tb))
        thr_rows.append(dict(transform=tr, n=n, method="MemTip memory-drift test", stat="z_memdrift", thr_N1=tm))
        for c, ds in dn.groupby("code"):
            for stat, lab in METHODS:
                if stat == "memtip":
                    v = cp.memtip_verdict(ds.z_full, ds.se_b1_full, ds.z_memdrift, tb, tm)
                else:
                    v = np.where(cp.eff_stat(ds, stat) > thr1[stat], "Stability-loss warning", "Stable")
                vc = pd.Series(v).value_counts(normalize=True)
                for verdict in cp.VERDICTS:
                    ver_rows.append(dict(transform=tr, n=n, code=c, truth=truth(c), method=lab, verdict=verdict,
                                         share=float(vc.get(verdict, 0.0))))
    return pd.DataFrame(rows), pd.DataFrame(thr_rows), pd.DataFrame(ver_rows)


def honesty_table(summ):
    out = []
    for (tr, n, lab), g in summ.groupby(["transform", "n", "method"], sort=False):
        nin = g[(g.truth != "tipping") & (g.model == "in") & (g.code != "N1")]
        noff = g[(g.truth != "tipping") & (g.model == "off")]
        tin = g[(g.truth == "tipping") & (g.model == "in")]
        toff = g[(g.truth == "tipping") & (g.model == "off")]
        out.append(dict(transform=tr, n=n, method=lab,
                        FA_in_N1cal=nin.alarm_N1cal.max(), FA_off_N1cal=noff.alarm_N1cal.max(),
                        FA_off_worstcal=noff.alarm_worstcal.max(),
                        FA_off_worst=noff.loc[noff.alarm_worstcal.idxmax(), "code"],
                        pow_in_worstcal=tin.alarm_worstcal.mean(), pow_off_worstcal=toff.alarm_worstcal.mean(),
                        pow_off_allcal=toff.alarm_allcal.mean()))
    return pd.DataFrame(out)


def main():
    prefix = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    transforms = sys.argv[4].split(",") if len(sys.argv) > 4 else ["clip", "ns"]
    raw_csv = prefix + "_raw.csv"
    done = set()
    if os.path.exists(raw_csv):
        prev = pd.read_csv(raw_csv, usecols=["transform", "code", "n"])
        done = set(zip(prev.transform, prev.code, prev.n))
    rng = np.random.default_rng(2032)
    with ProcessPoolExecutor(n_workers) as ex:
        for n in NS:
            for code in IN_MODEL + OFF_MODEL:
                X = generate(code, n, reps, rng)  # drawn on every run, so a resumed run is identical
                for tr in transforms:
                    if (tr, code, n) in done:
                        continue
                    Y = TRANSFORM[tr](X)
                    res = pd.DataFrame(list(ex.map(work, [(f"{tr}_{code}_{n}|{i}", Y[i]) for i in range(reps)],
                                                   chunksize=2)))
                    res["transform"], res["code"], res["n"] = tr, code, n
                    res.to_csv(raw_csv, mode="a", header=not os.path.exists(raw_csv), index=False)
                    print(f"{tr} {code} n={n}: done (fit ok {res.ok.astype(str).eq('True').mean():.3f})", flush=True)
    summ, thr, ver = summarize(pd.read_csv(raw_csv))
    summ.to_csv(prefix + "_summary.csv", index=False)
    thr.to_csv(prefix + "_thresholds.csv", index=False)
    ver.to_csv(prefix + "_verdicts.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    for tr in transforms:
        for n in NS:
            s = summ[(summ.transform == tr) & (summ.n == n)].pivot_table(index="code", columns="method",
                                                                         values="alarm_worstcal", sort=False)
            print(f"\n=== {tr}, n = {n}: alarm rate at worst-case (in-model) thresholds ===")
            print(s.round(3).to_string())
    print("\n=== honesty: false alarms (in-model and off-model nulls) and mean power (in-model A1, A3; off-model"
          " T1-T4) ===")
    print(honesty_table(summ).round(3).to_string(index=False))
    mv = ver[ver.method == "MemTip full (adaptive)"].pivot_table(index=["transform", "n", "code"],
                                                                  columns="verdict", values="share", sort=False)
    print("\n=== MemTip full: verdict shares (N1 thresholds of the same transform) ===")
    print(mv[cp.VERDICTS].round(3).to_string())


if __name__ == "__main__":
    main()
