"""Size-adjusted comparison of MemTip with classical and memory-aware competitors.

Usage:
    python sim_compare.py OUT_PREFIX [REPS=500] [N_WORKERS]

Scenarios (segments of 128 samples):
  core, at n = 450, 900, 1800 and 3600: N1-N6 (stable or memory-drift nulls) and A1-A4 (tipping);
  contamination, at n = 900: N7 measurement noise, N8 slow oscillation, N9 outliers, A5 tipping plus noise.
Truth classes: stable (N1, N2, N5, N6, N7, N8, N9), memory drift (N3, N4), tipping (A1-A5).
Methods: see comparators.py. MemTip full alarms only when it does not abstain (se(b1) <= 1).

Two calibrations per method and n:
  N1-calibrated: threshold = 95th percentile under N1 (the usual practice in this paper);
  worst-case calibrated: threshold = largest 95th percentile over all null scenarios available at that n,
  so that the false-alarm rate is at most 5% under every null.
Writes OUT_PREFIX_raw.csv (resumable), OUT_PREFIX_summary.csv (alarm rates), OUT_PREFIX_thresholds.csv,
OUT_PREFIX_verdicts.csv (verdict shares for each scenario and method) and prints the main tables.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memtip_core as mc  # noqa: E402
import comparators as cp  # noqa: E402
from sim_robustness import contaminate  # noqa: E402

SEG = 128
L2, L4 = np.log(2.0), np.log(4.0)
NEG = -1e9  # value given to "no statistic" (abstention, failed fit): never alarms


def P(alpha=1.0, H=0.5, tc=5.0, ls2=0.0, dalpha=0.0, dH=0.0, b1=0.0, ds2=0.0):
    """Linear path over u in [0, 1]; tc is the geometric midpoint, b1 the total change in log t_c."""
    def path(u):
        return dict(alpha=alpha + dalpha * u, H=H + dH * u, ltc=np.log(tc) + b1 * (u - 0.5), ls2=ls2 + ds2 * u)
    return path


# code: (label, truth class, path, unit normalisation for generation, contamination)
SCEN = {
    "N1": ("N1 stable Markov", "stable", P(), False, None),
    "N2": ("N2 stable fractional (alpha 0.7, H 0.7)", "stable", P(alpha=0.7, H=0.7), False, None),
    "N3": ("N3 forcing memory drifts (H 0.55 to 0.90)", "memory", P(H=0.55, dH=0.35), False, None),
    "N4": ("N4 intrinsic memory drifts (alpha 1.0 to 0.7)", "memory", P(alpha=1.0, dalpha=-0.3, H=0.6), False, None),
    "N5": ("N5 forcing amplitude rises (sd x2.1)", "stable", P(ds2=1.5), False, None),
    "N6": ("N6 non-stationary forcing (H 1.2)", "stable", P(H=1.2), True, None),
    "N7": ("N7 measurement noise", "stable", P(), False, "noise"),
    "N8": ("N8 slow oscillation added", "stable", P(), False, "oscillation"),
    "N9": ("N9 outliers (1%)", "stable", P(), False, "outliers"),
    "A1": ("A1 tipping, Markov (t_c x4)", "tipping", P(tc=6.0, b1=L4), False, None),
    "A2": ("A2 tipping, Markov (t_c x2)", "tipping", P(tc=5.66, b1=L2), False, None),
    "A3": ("A3 tipping with memory (alpha 0.8, H 0.7, t_c x4)", "tipping", P(alpha=0.8, H=0.7, tc=6.0, b1=L4), False, None),
    "A4": ("A4 tipping plus memory drift (t_c x4, H 0.55 to 0.90)", "tipping", P(H=0.55, dH=0.35, tc=6.0, b1=L4), False, None),
    "A5": ("A5 tipping plus measurement noise", "tipping", P(tc=6.0, b1=L4), False, "noise"),
}
CORE = ["N1", "N2", "N3", "N4", "N5", "N6", "A1", "A2", "A3", "A4"]
EXTRA = ["N7", "N8", "N9", "A5"]
NS = (450, 900, 1800, 3600)

METHODS = [("tau_var", "Rolling variance"), ("tau_ac1", "Lag-1 autocorrelation"),
           ("tau_dfa", "DFA exponent (Livina-Lenton)"), ("tau_ps", "PS exponent (Prettyman)"),
           ("mb_stat", "Morr-Boers OU red noise"), ("z_lam", "Time-varying OU (lambda only)"),
           ("z_hon", "Time-varying fGn (H only)"), ("memtip", "MemTip full (adaptive)")]


def design():
    d = [(c, n) for n in NS for c in CORE]
    d += [(c, 900) for c in EXTRA]
    return d


def work(args):
    key, x = args
    r = cp.analyze_all(x, SEG)
    r["key"] = key
    return r


def eff(df, stat):
    """Statistic used for alarms; abstention and failed fits never alarm."""
    if stat == "memtip":
        s = df.z_full.astype(float).values.copy()
        se = df.se_b1_full.astype(float).values
        s[~(np.isfinite(se) & (se <= 1.0))] = NEG
    else:
        s = df[stat].astype(float).values.copy()
    s[~np.isfinite(s)] = NEG
    return s


def summarize(raw):
    rows, thr_rows, ver_rows = [], [], []
    for n, dn in raw.groupby("n"):
        if "N1" not in set(dn.code):
            continue
        ref = dn[dn.code == "N1"]
        nulls = [c for c in dn.code.unique() if SCEN[c][1] != "tipping"]
        thr1 = {}
        for stat, lab in METHODS:
            t1 = float(np.quantile(eff(ref, stat), 0.95))
            q = {c: float(np.quantile(eff(dn[dn.code == c], stat), 0.95)) for c in nulls}
            worst = max(q, key=q.get)
            tw = q[worst]
            thr1[stat] = t1
            thr_rows.append(dict(n=n, method=lab, stat=stat, thr_N1=t1, thr_worst=tw, worst_null=worst))
            for c, ds in dn.groupby("code"):
                s = eff(ds, stat)
                r = dict(n=n, code=c, scenario=SCEN[c][0], truth=SCEN[c][1], method=lab, stat=stat,
                         replicates=len(ds), fit_ok=float(ds.ok.astype(str).eq("True").mean()),
                         alarm_N1cal=float((s > t1).mean()), alarm_worstcal=float((s > tw).mean()))
                if stat == "memtip":
                    se = ds.se_b1_full.astype(float)
                    r["abstain"] = float(((se > 1) | ~np.isfinite(se)).mean())
                rows.append(r)
        # thresholds for the five-way MemTip verdict (same rule as the applications)
        tb = float(np.nanquantile(ref.z_full.astype(float), 0.95))
        tm = float(np.nanquantile(ref.z_memdrift.astype(float).abs(), 0.95))
        thr_rows.append(dict(n=n, method="MemTip b1 test (raw z)", stat="z_full_raw", thr_N1=tb, thr_worst=np.nan,
                             worst_null=""))
        thr_rows.append(dict(n=n, method="MemTip memory-drift test", stat="z_memdrift", thr_N1=tm, thr_worst=np.nan,
                             worst_null=""))
        for c, ds in dn.groupby("code"):
            for stat, lab in METHODS:
                if stat == "memtip":
                    v = cp.memtip_verdict(ds.z_full, ds.se_b1_full, ds.z_memdrift, tb, tm)
                else:
                    v = np.where(eff(ds, stat) > thr1[stat], "Stability-loss warning", "Stable")
                vc = pd.Series(v).value_counts(normalize=True)
                for verdict in cp.VERDICTS:
                    ver_rows.append(dict(n=n, code=c, truth=SCEN[c][1], method=lab, verdict=verdict,
                                         share=float(vc.get(verdict, 0.0))))
    return pd.DataFrame(rows), pd.DataFrame(thr_rows), pd.DataFrame(ver_rows)


def honesty_table(summ):
    out = []
    for (n, lab), g in summ.groupby(["n", "method"], sort=False):
        nul = g[(g.truth != "tipping") & (g.code != "N1")]
        tip = g[g.truth == "tipping"]
        out.append(dict(n=n, method=lab, worst_null_FA_N1cal=nul.alarm_N1cal.max(),
                        worst_null=nul.loc[nul.alarm_N1cal.idxmax(), "code"],
                        mean_power_N1cal=tip.alarm_N1cal.mean(), mean_power_worstcal=tip.alarm_worstcal.mean()))
    return pd.DataFrame(out)


def main():
    prefix = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    raw_csv = prefix + "_raw.csv"
    done = set()
    if os.path.exists(raw_csv):
        prev = pd.read_csv(raw_csv, usecols=["code", "n"])
        done = set(zip(prev.code, prev.n))
    rng = np.random.default_rng(2030)
    with ProcessPoolExecutor(n_workers) as ex:
        for code, n in design():
            _, _, path, unit, kind = SCEN[code]
            mc.UNIT_NORM = unit
            X = mc.simulate_windows(path, n, reps, rng)  # drawn on every run, so a resumed run is identical
            mc.UNIT_NORM = False
            X = contaminate(X, kind, rng)
            if (code, n) in done:
                continue
            res = pd.DataFrame(list(ex.map(work, [(f"{code}_{n}|{i}", X[i]) for i in range(reps)], chunksize=2)))
            res["code"], res["n"] = code, n
            res.to_csv(raw_csv, mode="a", header=not os.path.exists(raw_csv), index=False)
            print(f"{code} n={n}: done (fit ok {res.ok.astype(str).eq('True').mean():.3f})", flush=True)
    summ, thr, ver = summarize(pd.read_csv(raw_csv))
    summ.to_csv(prefix + "_summary.csv", index=False)
    thr.to_csv(prefix + "_thresholds.csv", index=False)
    ver.to_csv(prefix + "_verdicts.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    s9 = summ[summ.n == 900].pivot_table(index="code", columns="method", values="alarm_N1cal", sort=False)
    print("\n=== n = 900: alarm rate at N1-calibrated thresholds (MemTip: abstention counts as no alarm) ===")
    print(s9.round(3).to_string())
    print("\n=== honesty: worst false alarm over nulls N2-N9, and mean power over tipping scenarios ===")
    print(honesty_table(summ).round(3).to_string(index=False))
    ab = summ[summ.stat == "memtip"].pivot_table(index="code", columns="n", values="abstain", sort=False)
    print("\n=== MemTip full: abstention share ===")
    print(ab.round(3).to_string())


if __name__ == "__main__":
    main()
