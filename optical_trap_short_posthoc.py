"""Post hoc diagnosis of the short-record control (not part of its protocol).

At the full sampling rate the detector smooths the signal: the second differences have lag-1 and lag-2 correlations
near -0.33 and -0.19, against -0.50 and 0 for a sampled OU process. Here the recordings are thinned to every 7th
sample, the step of the other three controls, before they are cut into pieces.

Usage:
    python optical_trap_short_posthoc.py ../optical_trap_data output_v2

Writes trapshort_posthoc.csv: for each power and piece length the spread of the group estimates over the prediction, and
the maximum-likelihood estimate of t_c from all pieces against the calibration.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import short_records as sr  # noqa: E402
from optical_trap_short import load  # noqa: E402

STEP, GROUPS = 7, 40
CUTS = [("2.3 mW", "I", 116.0, 16), ("6.0 mW", "II", 300.0, 8), ("2.3 mW", "I", 116.0, 64), ("6.0 mW", "II", 300.0, 32),
        ("9.2 mW", "III", 481.0, 16)]


def main():
    data, out = sys.argv[1], sys.argv[2]
    rows = []
    for p, e, fc, n in CUTS:
        full = load(data, e)
        d1 = np.diff(full[:, 0], 2)
        print(p, "full rate, correlation of second differences at lags 1, 2:",
              [round(float((d1[:-k] * d1[k:]).mean() / (d1 ** 2).mean()), 3) for k in (1, 2)])
        x, tc = full[::STEP], 1 / (2 * np.pi * fc * 1e-5 * STEP)
        m, S, T, Z = len(x) // n, [], [], {k: [] for k in sr.MODELS}
        for r in range(x.shape[1]):
            d = np.diff(x[:m * n, r].reshape(m, n), 2, axis=1)
            s = d.T @ d / m
            C = sr.cov(n, [np.log(tc), 0, 0.5, 1.0], False)[0]
            th = np.array([np.log(tc), np.log(np.trace(np.linalg.solve(C, s)) / (n - 2)), 0.5, 1.0])
            S.append(s)
            T.append(th[1])
            for k, f in sr.MODELS.items():
                q = [d[g::GROUPS] for g in range(GROUPS)]
                v = np.array([sr.one_step(a.T @ a / len(a), n, th, f) for a in q])
                Z[k] += list((v - v.mean()) / (sr.se(n, th, f) / np.sqrt(m / GROUPS)))
        s0 = np.mean(T)
        S = np.mean([a / np.exp(b - s0) for a, b in zip(S, T)], axis=0)
        for k, f in sr.MODELS.items():
            t, ok = sr.fit(S, n, [np.log(tc), s0, 0.5, 1.0], f)
            rows.append(dict(power=p, n=n, tc_over_T=tc / n, records=5 * m, model=k,
                             spread_over_prediction=np.sqrt(np.sum(np.square(Z[k])) / (5 * (GROUPS - 1))),
                             tc_calibration=tc, log_error=t[0] - np.log(tc),
                             se=sr.se(n, [np.log(tc), s0, 0.5, 1.0], f) / np.sqrt(5 * m), H=t[2], alpha=t[3], converged=ok))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "trapshort_posthoc.csv"), index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
