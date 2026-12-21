"""Empirical check of the pre-crossover Fisher law (Theorem 4.2) in its own setting.

Usage:
    python fisher_known.py OUT_PREFIX [REPS=200] [N_WORKERS]

Setting of the theorem: alpha, H and sigma^2 known, only t_c estimated; plain (untapered) periodogram
of a window of T = 900 samples; Whittle likelihood over Fourier frequencies j = 1..T/2-1.
Series are synthesised by the spectral method on a grid of 2^20 frequencies, so that the spectrum is
resolved far below the corner frequency 1/t_c, and the first T samples are kept.
Reference: se(log t_c) -> C_alpha (t_c/T)^alpha for alpha < 1, with
C_alpha = (2 pi)^alpha / (2 alpha cos(pi alpha / 2) sqrt(zeta(2 alpha))), and 6 sqrt(10) (t_c/T)^2 for alpha = 1.
Prints, per (alpha, t_c/T), the empirical SD of log t_c-hat, the reference value and their ratio,
and the log-log slope over t_c/T >= 3.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.special import zeta  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memtip_core as mc  # noqa: E402

T = 900
M = 2 ** 20
H = 0.5
ALPHAS = [1.0, 0.8, 0.6]
RATIOS = [1.0, 3.0, 10.0, 30.0]


def reference(a, r):
    if a >= 1:
        return 6 * np.sqrt(10) * r ** 2
    return (2 * np.pi) ** a / (2 * a * np.cos(np.pi * a / 2) * np.sqrt(zeta(2 * a))) * r ** a


def spec(w, a, ltc):
    return mc.f_frac(w, a, np.array([H]), ltc, 0.0)[0]


def cell(args):
    """All replicates of one (alpha, t_c) cell; the synthesis spectrum is computed once."""
    a, ltc, reps, seed = args
    rng = np.random.default_rng(seed)
    wk = 2 * np.pi * np.arange(1, M // 2) / M
    amp = np.concatenate([spec(wk[i:i + 65536], a, ltc) for i in range(0, len(wk), 65536)])
    amp = np.sqrt(2 * np.pi * M * amp / 2)
    w = 2 * np.pi * np.arange(1, T // 2) / T
    out = []
    for _ in range(reps):
        Z = np.zeros(M // 2 + 1, complex)
        Z[1:M // 2] = amp * (rng.standard_normal(M // 2 - 1) + 1j * rng.standard_normal(M // 2 - 1))
        x = np.fft.irfft(Z, n=M)[:T]
        x = x - x.mean()
        I = np.abs(np.fft.rfft(x)[1:T // 2]) ** 2 / (2 * np.pi * T)

        def nll(lt):
            fw = spec(w, a, lt)
            return np.sum(np.log(fw) + I / fw)
        r = minimize_scalar(nll, bounds=(np.log(T / 100.0), np.log(T * 1e4)), method="bounded",
                            options=dict(xatol=1e-6))
        out.append((a, ltc, float(r.x)))
    return out


def main():
    prefix = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    tasks = [(a, np.log(r * T), reps, 30000 + 100 * i) for i, (a, r) in
             enumerate([(a, r) for a in ALPHAS for r in RATIOS])]
    with ProcessPoolExecutor(min(n_workers, len(tasks))) as ex:
        res = [row for part in ex.map(cell, tasks) for row in part]
    d = pd.DataFrame(res, columns=["alpha", "ltc_true", "ltc_hat"])
    d["tc_over_T"] = np.round(np.exp(d.ltc_true) / T, 3)
    d.to_csv(prefix + "_raw.csv", index=False)
    rows = []
    for (a, r), g in d.groupby(["alpha", "tc_over_T"]):
        e = g.ltc_hat - g.ltc_true
        q1, q3 = np.quantile(e, [0.25, 0.75])
        rows.append(dict(alpha=a, tc_over_T=r, n=len(g), bias=float(np.median(e)), sd=float(e.std(ddof=1)),
                         iqr_sd=float((q3 - q1) / 1.349), reference=float(reference(a, r)),
                         ratio_sd=float(e.std(ddof=1) / reference(a, r)),
                         at_upper_bound=float((g.ltc_hat > np.log(T * 1e4) - 1e-3).mean())))
    s = pd.DataFrame(rows)
    s.to_csv(prefix + "_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False))
    for a in ALPHAS:
        g = s[(s.alpha == a) & (s.tc_over_T >= 3)]
        slope = np.polyfit(np.log(g.tc_over_T), np.log(g.sd), 1)[0]
        print(f"alpha {a}: empirical log-log slope over t_c/T >= 3: {slope:.2f} (theory {2.0 if a >= 1 else a:.2f})")


if __name__ == "__main__":
    main()
