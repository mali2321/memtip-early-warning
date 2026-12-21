"""Simulation robustness study: window length, misspecification, and a memory-gated classical rule.

Usage:
    python sim_robustness.py OUT_PREFIX [REPS=300] [N_WORKERS]

Part 1 (window length): N1 stable Markov, N3 forcing memory drifts, N6 non-stationary forcing and
A1 tipping (t_c x4), each at n = 450, 900, 1800 and 3600 samples (segments of 128).
Part 2 (misspecification, n = 900): N5 forcing amplitude rises, N7 measurement noise (white noise with
the variance of the signal), N8 added slow oscillation (period 30 samples, amplitude 1 SD, random phase),
N9 outliers (1% of samples shifted by +-5 SD), A5 tipping plus measurement noise; and, after robust
pre-processing (winsorising at median +- 4 x 1.4826 x MAD), N1c, N9c and A1c.
Each series is fitted with the boundary-triggered adaptive MemTip (extended fit when the main fit puts
H at its bound). Thresholds: 95th percentile under N1 at the same n.
Gated rule: the lag-1 autocorrelation trend alarm is kept only if the MemTip memory-drift test does not
reject (|z_memdrift| below its N1 95th percentile); the autocorrelation threshold of the gated rule is
re-set so that the gated rule alarms in 5% of N1 series.
Writes OUT_PREFIX_raw.csv (resumable) and OUT_PREFIX_summary.csv, and prints the summary.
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

SEG = 128
L4 = np.log(4.0)
STATS = [("tau_var", "Rolling variance"), ("tau_ac1", "Lag-1 autocorrelation"), ("mb_stat", "Morr-Boers"),
         ("z_basic", "MemTip basic"), ("z_noise_robust", "MemTip noise-robust"), ("z_full", "MemTip full (adaptive)")]


def P(alpha=1.0, H=0.5, tc=5.0, ls2=0.0, dH=0.0, b1=0.0, ds2=0.0):
    def path(u):
        return dict(alpha=alpha, H=H + dH * u, ltc=np.log(tc) + b1 * (u - 0.5), ls2=ls2 + ds2 * u)
    return path


BASE = {"N1": (P(), False), "N3": (P(H=0.55, dH=0.35), False), "N6": (P(H=1.2), True), "A1": (P(tc=6.0, b1=L4), False),
        "N5": (P(ds2=1.5), False)}
LABEL = {"N1": "N1 stable Markov", "N3": "N3 forcing memory drifts", "N6": "N6 non-stationary forcing",
         "A1": "A1 tipping (t_c x4)", "N5": "N5 forcing amplitude rises", "N7": "N7 measurement noise",
         "N8": "N8 slow oscillation added", "N9": "N9 outliers (1%)", "A5": "A5 tipping plus measurement noise",
         "N1c": "N1 after MAD clipping", "N9c": "N9 outliers after MAD clipping", "A1c": "A1 after MAD clipping"}


def design():
    """(scenario code, base code, n, contamination)."""
    d = [(s, s, n, None) for n in (450, 900, 1800, 3600) for s in ("N1", "N3", "N6", "A1")]
    d += [("N5", "N5", 900, None), ("N7", "N1", 900, "noise"), ("N8", "N1", 900, "oscillation"),
          ("N9", "N1", 900, "outliers"), ("A5", "A1", 900, "noise"),
          ("N1c", "N1", 900, "clipped"), ("N9c", "N1", 900, "outliers_clipped"), ("A1c", "A1", 900, "clipped")]
    return d


def contaminate(X, kind, rng):
    if kind is None:
        return X
    X = X.copy()
    sd = X.std(axis=1, keepdims=True)
    n = X.shape[1]
    if kind == "noise":
        X += sd * rng.standard_normal(X.shape)
    elif kind == "oscillation":
        ph = rng.uniform(0, 2 * np.pi, (X.shape[0], 1))
        X += sd * np.sin(2 * np.pi * np.arange(n)[None, :] / 30.0 + ph)
    elif kind in ("outliers", "outliers_clipped"):
        m = rng.random(X.shape) < 0.01
        X += m * sd * 5 * rng.choice([-1.0, 1.0], X.shape)
        if kind == "outliers_clipped":
            X = clip_mad(X)
    elif kind == "clipped":
        X = clip_mad(X)
    return X


def clip_mad(X, k=4.0):
    """Robust pre-processing: winsorise each series at median +- k * 1.4826 * MAD."""
    med = np.median(X, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(X - med), axis=1, keepdims=True)
    return np.clip(X, med - k * mad, med + k * mad)


def work(args):
    key, x, seed = args
    mc.configure(0.98, 1, SEG)
    r = mc.analyze_window((key, x, SEG, seed))
    switched = bool(np.isfinite(r.get("st_H", np.nan)) and r["st_H"] >= 0.975)
    if switched:
        mc.configure(1.45, 1, SEG)
        r2 = mc.analyze_window((key, x, SEG, seed))
        mc.configure(0.98, 1, SEG)
        for k, v in r2.items():
            if k.startswith(("z_", "b1_", "se_", "st_", "h1_", "ok")):
                r[k] = v
    r["switched"] = switched
    return r


def summarize(raw):
    rows = []
    for n, dn in raw.groupby("n"):
        ref = dn[dn.code == "N1"]
        if ref.empty:
            continue
        thr = {s: np.nanquantile(ref[s].astype(float), 0.95) for s, _ in STATS}
        md = np.nanquantile(ref.z_memdrift.astype(float).abs(), 0.95)
        ok_ref = ref.z_memdrift.astype(float).abs() <= md
        # gated autocorrelation threshold: 5% of all N1 series alarm
        cand = np.sort(ref.tau_ac1.astype(float)[ok_ref].dropna().values)[::-1]
        k = int(np.floor(0.05 * len(ref)))
        thr_g = cand[k] if len(cand) > k else np.inf
        for code, ds in dn.groupby("code", sort=False):
            r = dict(n=n, scenario=LABEL[code], replicates=len(ds))
            for s, lab in STATS:
                r[lab] = float((ds[s].astype(float) > thr[s]).mean())
            gated = (ds.tau_ac1.astype(float) > thr_g) & (ds.z_memdrift.astype(float).abs() <= md)
            r["Gated autocorrelation"] = float(gated.mean())
            se = ds.se_b1_full.astype(float)
            r["MemTip full abstains"] = float(((se > 1) | ~np.isfinite(se)).mean())
            r["switched"] = float(ds.switched.astype(str).eq("True").mean())
            r["H median"] = float(ds.st_H.median())
            r["t_c median"] = float(ds.st_tc.median())
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    prefix = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    raw_csv = prefix + "_raw.csv"
    done = set()
    if os.path.exists(raw_csv):
        prev = pd.read_csv(raw_csv, usecols=["code", "n"])
        done = set(zip(prev.code, prev.n))
    rng = np.random.default_rng(2028)
    with ProcessPoolExecutor(n_workers) as ex:
        for code, base, n, kind in design():
            path, unit = BASE[base]
            mc.UNIT_NORM = unit
            X = mc.simulate_windows(path, n, reps, rng)
            mc.UNIT_NORM = False
            X = contaminate(X, kind, rng)
            if (code, n) in done:
                continue
            args = [(f"{code}_{n}|{i}", X[i], 11000 + i) for i in range(reps)]
            res = pd.DataFrame(list(ex.map(work, args, chunksize=4)))
            res["code"], res["n"] = code, n
            res.to_csv(raw_csv, mode="a", header=not os.path.exists(raw_csv), index=False)
            print(f"{code} n={n}: done", flush=True)
    summ = summarize(pd.read_csv(raw_csv))
    summ.to_csv(prefix + "_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
