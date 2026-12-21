"""Simulation study for the paper: size and power at calibrated thresholds.

Usage:
    python sim_study.py OUT_PREFIX [REPS=300] [N_WORKERS]

Series of n = 900 samples (30 min at 2 s), segments of 128. Ten scenarios (six stable, four tipping)
are simulated once and fitted under two models: main (H <= 0.98) and extended (H <= 1.45).
Thresholds: 95th percentile of each statistic under N1 (stable Markov), separately per model;
surrogate methods use p < 0.05. Monte Carlo SE of a rate p with 300 replicates: sqrt(p(1-p)/300).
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

N = 900
SEG = 128
L2, L4 = np.log(2.0), np.log(4.0)
MODELS = {"main": (0.98, 1), "extended": (1.45, 1)}
STATS = [("tau_var", "Rolling variance"), ("tau_ac1", "Lag-1 autocorrelation"), ("mb_stat", "Morr-Boers"),
         ("z_basic", "MemTip basic"), ("z_noise_robust", "MemTip noise-robust"), ("z_full", "MemTip full")]
P_STATS = [("p_var", "Rolling variance, surrogate"), ("p_ac1", "Lag-1 autocorrelation, surrogate")]


def P(alpha=1.0, H=0.5, tc=5.0, ls2=0.0, dalpha=0.0, dH=0.0, b1=0.0, ds2=0.0):
    """Linear path over u in [0, 1]; tc is the geometric midpoint, b1 the total change in log t_c."""
    def path(u):
        return dict(alpha=alpha + dalpha * u, H=H + dH * u, ltc=np.log(tc) + b1 * (u - 0.5), ls2=ls2 + ds2 * u)
    return path


# (name, kind, path, unit normalisation for generation)
SCENARIOS = [
    ("N1 stable Markov", "null", P(), False),
    ("N2 stable fractional (alpha 0.7, H 0.7)", "null", P(alpha=0.7, H=0.7), False),
    ("N3 forcing memory drifts (H 0.55 to 0.90)", "null", P(H=0.55, dH=0.35), False),
    ("N4 intrinsic memory drifts (alpha 1.0 to 0.7)", "null", P(alpha=1.0, dalpha=-0.3, H=0.6), False),
    ("N5 forcing amplitude rises (sd x2.1)", "null", P(ds2=1.5), False),
    ("N6 non-stationary forcing (H 1.2)", "null", P(H=1.2), True),
    ("A1 tipping, Markov (t_c x4)", "tipping", P(tc=6.0, b1=L4), False),
    ("A2 tipping, Markov (t_c x2)", "tipping", P(tc=5.66, b1=L2), False),
    ("A3 tipping with memory (alpha 0.8, H 0.7, t_c x4)", "tipping", P(alpha=0.8, H=0.7, tc=6.0, b1=L4), False),
    ("A4 tipping plus memory drift (t_c x4, H 0.55 to 0.90)", "tipping", P(H=0.55, dH=0.35, tc=6.0, b1=L4), False),
]


def summarize(raw):
    rows = []
    for model in MODELS:
        dm = raw[raw.model == model]
        if dm.empty:
            continue
        ref = dm[dm.scenario.str.startswith("N1")]
        thr = {s: np.nanquantile(ref[s].astype(float), 0.95) for s, _ in STATS}
        for scen, _, _, _ in SCENARIOS:
            ds = dm[dm.scenario == scen]
            if ds.empty:
                continue
            r = dict(model=model, scenario=scen, kind=ds.kind.iloc[0], n=len(ds),
                     fit_ok=float(ds.ok.astype(bool).mean()))
            for s, lab in STATS:
                r[lab] = float((ds[s].astype(float) > thr[s]).mean())
            for s, lab in P_STATS:
                r[lab] = float((ds[s].astype(float) < 0.05).mean())
            se = ds.se_b1_full.astype(float)
            r["MemTip full abstains"] = float(((se > 1) | ~np.isfinite(se)).mean())
            r["b1_full median"] = float(ds.b1_full.median())
            r["alpha median"] = float(ds.st_alpha.median())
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
        prev = pd.read_csv(raw_csv, usecols=["model", "scenario"])
        done = set(zip(prev.model, prev.scenario))
    rng = np.random.default_rng(2026)
    X = {}
    for name, _, path, unit in SCENARIOS:   # same draws for both models, and on every rerun
        mc.UNIT_NORM = unit
        X[name] = mc.simulate_windows(path, N, reps, rng)
        mc.UNIT_NORM = False
    for model, (hmax, jmin) in MODELS.items():
        with ProcessPoolExecutor(n_workers, initializer=mc.configure, initargs=(hmax, jmin, SEG)) as ex:
            for name, kind, _, _ in SCENARIOS:
                if (model, name) in done:
                    continue
                args = [(f"{name}|{i}", X[name][i], SEG, 7000 + i) for i in range(reps)]
                res = pd.DataFrame(list(ex.map(mc.analyze_window, args, chunksize=4)))
                res["model"] = model
                res["scenario"] = name
                res["kind"] = kind
                res.to_csv(raw_csv, mode="a", header=not os.path.exists(raw_csv), index=False)
                print(f"{model} | {name}: done", flush=True)
    summ = summarize(pd.read_csv(raw_csv))
    summ.to_csv(prefix + "_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for model in MODELS:
        s = summ[summ.model == model].drop(columns=["model"]).set_index("scenario")
        print(f"\n=== {model} model: alarm rates at N1-calibrated thresholds ===")
        print(s.round(3).to_string())


if __name__ == "__main__":
    main()
