"""Numerical check of Corollary 1: the information bound for a linear trend in log t_c.

Usage:
    python fisher_trend.py OUT_PREFIX [REPS=200] [N_WORKERS]
    python fisher_trend.py OUT_PREFIX --summary      (tables only, from an existing OUT_PREFIX_raw.csv)

Setting of the corollary: alpha, H and sigma^2 known; a record of n = K L samples split into K segments of
length L; log t_c(u_k) = b0 + b1 (u_k - 1/2) at the segment midpoints u_k; segments are synthesised
independently as stationary fractional OU windows at their own t_c (the locally stationary approximation);
b0 and b1 are estimated jointly by maximising the summed Whittle likelihood of the segment periodograms.
Predictions:
  exact     se(b1) = [ sum_k (u_k - u_I)^2 I_k ]^(-1/2), with I_k the exact Whittle information for log t_c
            in segment k (sum over Fourier frequencies of the squared score of log f) and
            u_I = sum_k I_k u_k / sum_k I_k (b0 is estimated jointly);
  asymptotic  the same with I_k = [C_alpha (t_c(u_k) / L)^alpha]^(-2) from Theorem 1.
Prints, per (alpha, t_c/L at the midpoint), the empirical SD of b1-hat, both predictions and their ratios,
for t_c/L small enough that b1 can be estimated; and, without simulation, the exact prediction against the
asymptotic one for t_c/L from 1 to 100, the regime of the corollary.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memtip_core as mc  # noqa: E402
from fisher_known import reference  # noqa: E402

L = 128
K = 28                      # n = 3584 samples
M = 2 ** 17                 # synthesis grid per segment
H = 0.5
B1 = np.log(4.0)            # t_c rises fourfold across the record
ALPHAS = [1.0, 0.8]
RATIOS = [0.1, 0.3, 1.0]    # t_c / L at the midpoint: simulated, where se(b1) is small enough to estimate
RATIOS_THEORY = [1.0, 3.0, 10.0, 30.0, 100.0]  # exact against asymptotic prediction only (no simulation)
U = (np.arange(K) + 0.5) / K
W = 2 * np.pi * np.arange(1, L // 2) / L


def spec(w, a, ltc):
    return mc.f_frac(w, a, np.array([H]), ltc, 0.0)[0]


def info_exact(a, ltc, h=1e-4):
    d = (np.log(spec(W, a, ltc + h)) - np.log(spec(W, a, ltc - h))) / (2 * h)
    return float(np.sum(d ** 2))


def se_b1(I):
    """se(b1) with b0 estimated jointly: the Schur complement of the 2 x 2 information matrix,
    sum_k I_k (u_k - u_I)^2 with u_I the information-weighted mean of the midpoints."""
    u_i = np.sum(I * U) / np.sum(I)
    return float(np.sum(I * (U - u_i) ** 2) ** -0.5)


def predictions(a, b0):
    ltc = b0 + B1 * (U - 0.5)
    ie = np.array([info_exact(a, lt) for lt in ltc])
    ia = np.array([reference(a, np.exp(lt) / L) ** -2.0 for lt in ltc])
    return se_b1(ie), se_b1(ia)


def cell(args):
    a, b0, reps, seed = args
    rng = np.random.default_rng(seed)
    ltc = b0 + B1 * (U - 0.5)
    wk = 2 * np.pi * np.arange(1, M // 2) / M
    amps = [np.sqrt(2 * np.pi * M * spec(wk, a, lt) / 2) for lt in ltc]
    lo, hi = np.log(L / 100.0), np.log(L * 1e4)
    out = []
    for _ in range(reps):
        I = np.empty((K, len(W)))
        for k in range(K):
            Z = np.zeros(M // 2 + 1, complex)
            Z[1:M // 2] = amps[k] * (rng.standard_normal(M // 2 - 1) + 1j * rng.standard_normal(M // 2 - 1))
            x = np.fft.irfft(Z, n=M)[:L]
            x = x - x.mean()
            I[k] = np.abs(np.fft.rfft(x)[1:L // 2]) ** 2 / (2 * np.pi * L)

        def nll(p):
            lt = np.clip(p[0] + p[1] * (U - 0.5), lo, hi)
            return sum(np.sum(np.log(f) + I[k] / f) for k, f in enumerate(spec(W, a, v) for v in lt))
        simplex = np.array([[b0, 0.0], [b0 + 0.5, 0.0], [b0, 1.0]])
        r = minimize(nll, x0=[b0, 0.0], method="Nelder-Mead",
                     options=dict(initial_simplex=simplex, xatol=1e-4, fatol=1e-6, maxiter=4000))
        out.append((a, b0, float(r.x[0]), float(r.x[1])))
    return out


def main():
    prefix = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "--summary":  # recompute the tables from an existing _raw.csv
        d = pd.read_csv(prefix + "_raw.csv")
    else:
        reps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
        n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
        tasks = [(a, np.log(r * L), reps, 40000 + 100 * i) for i, (a, r) in
                 enumerate([(a, r) for a in ALPHAS for r in RATIOS])]
        with ProcessPoolExecutor(min(n_workers, len(tasks))) as ex:
            res = [row for part in ex.map(cell, tasks) for row in part]
        d = pd.DataFrame(res, columns=["alpha", "b0_true", "b0_hat", "b1_hat"])
        d["tc_over_L"] = np.round(np.exp(d.b0_true) / L, 3)
        d.to_csv(prefix + "_raw.csv", index=False)
    rows = []
    for (a, b0), g in d.groupby(["alpha", "b0_true"]):
        e = g.b1_hat - B1
        q1, q3 = np.quantile(e, [0.25, 0.75])
        pe, pa = predictions(a, b0)
        rows.append(dict(alpha=a, tc_over_L=round(float(np.exp(b0) / L), 3), n=len(g),
                         bias=float(np.median(e)), sd=float(e.std(ddof=1)), iqr_sd=float((q3 - q1) / 1.349),
                         pred_exact=pe, pred_asymptotic=pa, ratio_exact=float(e.std(ddof=1) / pe),
                         ratio_asymptotic=float(e.std(ddof=1) / pa)))
    s = pd.DataFrame(rows)
    s.to_csv(prefix + "_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"K = {K} segments of L = {L} samples, b1 = log 4, H = {H}, alpha, H and sigma^2 known")
    print(s.round(3).to_string(index=False))
    th = []
    for a in ALPHAS:
        for rr in RATIOS_THEORY:
            pe, pa = predictions(a, np.log(rr * L))
            th.append(dict(alpha=a, tc_over_L=rr, pred_exact=pe, pred_asymptotic=pa, ratio=pe / pa))
    th = pd.DataFrame(th)
    th.to_csv(prefix + "_theory.csv", index=False)
    print("\nExact finite-L Whittle prediction against the asymptotic form of Corollary 1 (no simulation):")
    print(th.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
