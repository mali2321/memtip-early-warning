"""Real-background benchmark with known truth: real VitalDB MAP control windows plus injected dynamics.

Usage:
    python semisynth.py WINDOWS_NPZ COHORT_CSV OUT_DIR [N_BG=500] [N_WORKERS]

Backgrounds: N_BG control windows (900 samples, 2 s), drawn with seed 2027 and standardized. Each background
gives four series (u = rescaled time in [0, 1]):
  base     the background itself (truth: no change)
  memory   time-varying fractional integration y_t = sum_k psi_k(d_t) x_{t-k}, d_t = 0.35 u_t,
           psi_k(d) = prod_{j<=k} (j - 1 + d) / j, lags k <= 300 (truth: memory drift, no tipping)
  slowing  time-varying AR(1) filter y_t = phi_t y_{t-1} + x_t, phi_t = exp(-1 / tc_t), tc_t = 5 * 4^u_t
           samples (truth: tipping, t_c rises fourfold)
  both     memory then slowing (truth: tipping plus memory drift)
Calibration "real": backgrounds split in halves (seed 2028); thresholds are 95th percentiles of the base arm
in the calibration half; all rates are measured in the other half. Calibration "sim": simulated N1 thresholds
(OUT_DIR/sim_noise_thresholds.csv, n = 900) applied to all backgrounds.
Writes OUT_DIR/semisynth_raw.csv (resumable), semisynth_summary.csv and semisynth_verdicts.csv.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comparators as cp  # noqa: E402

SEG = 128
K = 300
ARMS = [("base", "stable"), ("memory", "memory"), ("slowing", "tipping"), ("both", "tipping")]
ARM_LABEL = {"base": "Real background", "memory": "+ memory drift", "slowing": "+ slowing (t$_c$ \u00d7 4)",
             "both": "+ both"}


def frac_integrate(x, dmax=0.35):
    n = len(x)
    d = dmax * np.arange(n) / (n - 1)
    j = np.arange(1, K + 1)
    psi = np.ones((n, K + 1))
    psi[:, 1:] = np.cumprod((j[None, :] - 1 + d[:, None]) / j[None, :], axis=1)
    y = np.zeros(n)
    for k in range(K + 1):
        y[k:] += psi[k:, k] * x[: n - k]
    return y


def slow_down(x, tc0=5.0, factor=4.0):
    n = len(x)
    phi = np.exp(-1.0 / (tc0 * factor ** (np.arange(n) / (n - 1))))
    y = np.empty(n)
    y[0] = x[0]
    for t in range(1, n):
        y[t] = phi[t] * y[t - 1] + x[t]
    return y


def make(x, arm):
    x = (x - x.mean()) / x.std()
    if arm == "base":
        return x
    if arm == "memory":
        return frac_integrate(x)
    if arm == "slowing":
        return slow_down(x)
    return slow_down(frac_integrate(x))


def work(args):
    key, arm, x = args
    r = cp.analyze_all(make(np.asarray(x, float), arm), SEG, noise=True)
    r["key"], r["arm"] = key, arm
    return r


def main():
    npz, cohort_csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
    n_bg = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    n_workers = int(sys.argv[5]) if len(sys.argv) > 5 else max(1, (os.cpu_count() or 2) - 1)
    coh = pd.read_csv(cohort_csv)
    W = np.load(npz)
    keys = sorted(set(coh.loc[(coh.window_min == 30) & (coh.group == "control"), "caseid"].astype(str)) & set(W.files))
    keys = list(np.random.default_rng(2027).permutation(keys)[:n_bg])
    raw_csv = os.path.join(out, "semisynth_raw.csv")
    done = set()
    if os.path.exists(raw_csv):
        prev = pd.read_csv(raw_csv, usecols=["key", "arm"])
        done = set(zip(prev.key.astype(str), prev.arm))
    tasks = [(k, a, W[k]) for a, _ in ARMS for k in keys if (k, a) not in done]
    print(f"backgrounds: {len(keys)}; series to analyse: {len(tasks)}", flush=True)
    with ProcessPoolExecutor(n_workers) as ex:
        for i in range(0, len(tasks), 100):
            res = pd.DataFrame(list(ex.map(work, tasks[i:i + 100], chunksize=2)))
            res.to_csv(raw_csv, mode="a", header=not os.path.exists(raw_csv), index=False)
            print(f"  {min(i + 100, len(tasks))}/{len(tasks)}", flush=True)
    r = pd.read_csv(raw_csv)
    r["key"] = r.key.astype(str)
    r = r[r.key.isin(keys)]
    halves = np.random.default_rng(2028).permutation(keys)
    calib = list(halves[: len(keys) // 2])
    r["half"] = np.where(r.key.isin(calib), "calib", "eval")
    base_cal = r[(r.arm == "base") & (r.half == "calib")]
    tn = pd.read_csv(os.path.join(out, "sim_noise_thresholds.csv"))
    tn = tn[tn.n == 900].set_index("stat").thr_N1
    thr_real = {s: float(np.quantile(cp.eff_stat(base_cal, s), 0.95)) for s, _ in cp.METHODS_ALL}
    raw_thr = dict(z_full=float(np.nanquantile(base_cal.z_full, 0.95)),
                   z_md=float(np.nanquantile(base_cal.z_memdrift.abs(), 0.95)),
                   z_fn=float(np.nanquantile(base_cal.z_fn, 0.95)),
                   z_mdfn=float(np.nanquantile(base_cal.z_memdrift_fn.abs(), 0.95)))
    rows, vrows = [], []
    for arm, truth in ARMS:
        da = r[r.arm == arm]
        ev = da[da.half == "eval"]
        for stat, lab in cp.METHODS_ALL:
            row = dict(arm=arm, arm_label=ARM_LABEL[arm], truth=truth, method=lab, stat=stat, n_eval=len(ev),
                       alarm_real=float((cp.eff_stat(ev, stat) > thr_real[stat]).mean()),
                       alarm_sim=float((cp.eff_stat(da, stat) > tn[stat]).mean()))
            if stat in ("memtip", "memtip_noise"):
                se = ev["se_b1_full" if stat == "memtip" else "se_b1_fn"].astype(float)
                row["abstain"] = float(((se > 1) | ~np.isfinite(se)).mean())
            rows.append(row)
            if stat == "memtip":
                v = cp.verdicts_table(ev, stat, None, raw_thr["z_full"], raw_thr["z_md"])
            elif stat == "memtip_noise":
                v = cp.verdicts_table(ev, stat, None, raw_thr["z_fn"], raw_thr["z_mdfn"])
            else:
                v = cp.verdicts_table(ev, stat, thr_real[stat])
            vc = pd.Series(v).value_counts(normalize=True)
            for verdict in cp.VERDICTS:
                vrows.append(dict(arm=arm, truth=truth, method=lab, verdict=verdict, share=float(vc.get(verdict, 0.0))))
    summ = pd.DataFrame(rows); ver = pd.DataFrame(vrows)
    summ.to_csv(os.path.join(out, "semisynth_summary.csv"), index=False)
    ver.to_csv(os.path.join(out, "semisynth_verdicts.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for col, title in (("alarm_real", "real-control calibration (evaluation half)"),
                       ("alarm_sim", "simulated-N1 thresholds (all backgrounds)")):
        print(f"\n=== alarm rate, {title} ===")
        print(summ.pivot_table(index="arm", columns="method", values=col, sort=False).round(3).to_string())
    print("\n=== MemTip abstention (evaluation half) ===")
    print(summ[summ.stat.isin(["memtip", "memtip_noise"])].pivot_table(index="arm", columns="method",
                                                                       values="abstain", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
