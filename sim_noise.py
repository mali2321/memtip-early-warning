"""MemTip full + measurement noise: size and power against the original variant and the competitors.

Usage:
    python sim_noise.py OUT_PREFIX [REPS=500] [N_WORKERS]

Scenarios (from sim_compare.py): N1 stable Markov, N3 forcing memory drifts, N7 measurement noise,
A1 tipping, A5 tipping plus measurement noise; n = 900 and 1800, segments of 128.
Thresholds: 95th percentile under N1 at the same n. MemTip variants alarm only when they do not abstain.
Writes OUT_PREFIX_raw.csv (resumable), OUT_PREFIX_summary.csv and OUT_PREFIX_thresholds.csv.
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
import sim_compare as sc  # noqa: E402
from sim_robustness import contaminate  # noqa: E402

SEG = 128
CODES = ["N1", "N3", "N7", "A1", "A5"]
NS = (900, 1800)


def work(args):
    key, x = args
    r = cp.analyze_all(x, SEG, noise=True)
    r["key"] = key
    return r


def thresholds(raw):
    rows = []
    for n, dn in raw.groupby("n"):
        ref = dn[dn.code == "N1"]
        for stat, lab in cp.METHODS_ALL:
            rows.append(dict(n=n, stat=stat, method=lab, thr_N1=float(np.quantile(cp.eff_stat(ref, stat), 0.95))))
        # verdict thresholds, abstention-aware (comparators.verdict_thresholds)
        for variant, zb, zm in (("memtip", "z_full", "z_memdrift"), ("memtip_noise", "z_fn", "z_memdrift_fn")):
            tb, tm = cp.verdict_thresholds(ref, variant)
            rows.append(dict(n=n, stat=zb + "_raw", method=zb, thr_N1=tb))
            rows.append(dict(n=n, stat=zm + "_raw", method=zm, thr_N1=tm))
    return pd.DataFrame(rows)


def summarize(raw, thr):
    rows = []
    for (n, code), ds in raw.groupby(["n", "code"]):
        t = thr[thr.n == n].set_index("stat").thr_N1
        for stat, lab in cp.METHODS_ALL:
            r = dict(n=n, code=code, scenario=sc.SCEN[code][0], method=lab, stat=stat, replicates=len(ds),
                     alarm_N1cal=float((cp.eff_stat(ds, stat) > t[stat]).mean()))
            if stat in ("memtip", "memtip_noise"):
                se = ds["se_b1_full" if stat == "memtip" else "se_b1_fn"].astype(float)
                r["abstain"] = float(((se > 1) | ~np.isfinite(se)).mean())
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    prefix = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    raw_csv = prefix + "_raw.csv"
    done = set()
    if os.path.exists(raw_csv):
        prev = pd.read_csv(raw_csv, usecols=["code", "n"])
        done = set(zip(prev.code, prev.n))
    rng = np.random.default_rng(2032)
    with ProcessPoolExecutor(n_workers) as ex:
        for n in NS:
            for code in CODES:
                _, _, path, unit, kind = sc.SCEN[code]
                mc.UNIT_NORM = unit
                X = mc.simulate_windows(path, n, reps, rng)
                mc.UNIT_NORM = False
                X = contaminate(X, kind, rng)
                if (code, n) in done:
                    continue
                res = pd.DataFrame(list(ex.map(work, [(f"{code}_{n}|{i}", X[i]) for i in range(reps)], chunksize=2)))
                res["code"], res["n"] = code, n
                res.to_csv(raw_csv, mode="a", header=not os.path.exists(raw_csv), index=False)
                print(f"{code} n={n}: done (fit ok {res.ok.astype(str).eq('True').mean():.3f})", flush=True)
    raw = pd.read_csv(raw_csv)
    thr = thresholds(raw)
    summ = summarize(raw, thr)
    thr.to_csv(prefix + "_thresholds.csv", index=False)
    summ.to_csv(prefix + "_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for n in NS:
        p = summ[summ.n == n].pivot_table(index="code", columns="method", values="alarm_N1cal", sort=False)
        print(f"\n=== n = {n}: alarm rate at N1-calibrated thresholds ===")
        print(p.round(3).to_string())
    ab = summ[summ.stat.isin(["memtip", "memtip_noise"])].pivot_table(index=["n", "code"], columns="method",
                                                                      values="abstain", sort=False)
    print("\n=== abstention share ===")
    print(ab.round(3).to_string())
    print("\nmedian fitted log tau^2 (noise variant):")
    print(raw.groupby(["n", "code"]).lt2_fn.median().round(2).to_string())


if __name__ == "__main__":
    main()
