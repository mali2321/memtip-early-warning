"""Identifiability grid: precision of the t_c estimate and MemTip abstention against t_c / T.

Usage:
    python fisher_grid.py OUT_PREFIX [REPS=200] [N_WORKERS]

Stationary series, n = T = 900 samples, main model (H <= 0.98), segments of 128.
t_c in {2, 8, 32, 128, 512, 2048} samples, for (alpha, H) = (1.0, 0.5) and (0.7, 0.7).
Reference (pre-crossover Fisher limit, t_c/T large):
    alpha < 1: se(log t_c) ~ C_alpha (t_c/T)^alpha,
               C_alpha = (2 pi)^alpha / (2 alpha cos(pi alpha / 2) sqrt(zeta(2 alpha)))
    alpha = 1: se(log t_c) ~ 6 sqrt(10) (t_c/T)^2
The empirical log-log slope over t_c >= 128 is compared with the exponent (alpha, or 2 at alpha = 1).
Writes OUT_PREFIX_raw.csv and OUT_PREFIX_summary.csv, and prints the summary.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import zeta  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memtip_core as mc  # noqa: E402

N = 900
SEG = 128
TCS = [2, 8, 32, 128, 512, 2048]
MEM = [(1.0, 0.5), (0.7, 0.7)]
TC_MAX = 1e4


def reference_se(alpha, r):
    if alpha >= 1:
        return 6 * np.sqrt(10) * r ** 2
    c = (2 * np.pi) ** alpha / (2 * alpha * np.cos(np.pi * alpha / 2) * np.sqrt(zeta(2 * alpha)))
    return c * r ** alpha


def main():
    prefix = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    rng = np.random.default_rng(2027)
    frames = []
    with ProcessPoolExecutor(n_workers, initializer=mc.configure, initargs=(0.98, 1, SEG)) as ex:
        for a, h in MEM:
            for tc in TCS:
                X = mc.simulate_windows(lambda u, a=a, h=h, tc=tc: dict(alpha=a, H=h, ltc=np.log(tc), ls2=0.0),
                                        N, reps, rng)
                args = [(f"a{a}_h{h}_tc{tc}|{i}", X[i], SEG, 9000 + i) for i in range(reps)]
                d = pd.DataFrame(list(ex.map(mc.analyze_window, args, chunksize=4)))
                d["alpha_true"], d["H_true"], d["tc_true"] = a, h, tc
                frames.append(d)
                print(f"alpha {a}, H {h}, t_c {tc}: done", flush=True)
    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(prefix + "_raw.csv", index=False)
    rows = []
    for (a, h, tc), d in raw.groupby(["alpha_true", "H_true", "tc_true"]):
        ltc = np.log(d.st_tc.astype(float))
        se = d.se_b1_full.astype(float)
        q1, q3 = np.nanquantile(ltc, [0.25, 0.75])
        rows.append(dict(alpha=a, H=h, t_c=tc, tc_over_T=tc / N, n=len(d),
                         log_tc_bias=float(np.nanmedian(ltc) - np.log(tc)),
                         sd_log_tc=float(np.nanstd(ltc, ddof=1)), iqr_sd_log_tc=float((q3 - q1) / 1.349),
                         reference_se=float(reference_se(a, tc / N)),
                         share_tc_at_bound=float((d.st_tc.astype(float) > 0.99 * TC_MAX).mean()),
                         median_se_b1=float(np.nanmedian(se)),
                         abstention=float(((se > 1) | ~np.isfinite(se)).mean()),
                         alpha_median=float(d.st_alpha.median()), H_median=float(d.st_H.median())))
    s = pd.DataFrame(rows)
    s.to_csv(prefix + "_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))
    for a, h in MEM:
        g = s[(s.alpha == a) & (s.t_c >= 128)]
        slope = np.polyfit(np.log(g.tc_over_T), np.log(g.iqr_sd_log_tc), 1)[0]
        print(f"alpha {a}: empirical slope of log sd(log t_c) on log(t_c/T), t_c >= 128: {slope:.2f} "
              f"(reference exponent {2.0 if a >= 1 else a:.2f})")


if __name__ == "__main__":
    main()
