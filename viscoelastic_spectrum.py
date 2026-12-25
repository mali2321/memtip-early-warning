"""Does the open viscoelastic recording of Gieseler et al. (2021) follow the fractional model with alpha < 1?

Bead in an optical trap, CPyCl/NaSal 5 mM, 3e6 positions at 2 kHz (file CPyCl5mM.txt, repository commit 5954c09).
Averaged periodogram, 0.03 to 1000 Hz; each model has aliasing and a white floor and is fitted by the Whittle contrast.
Exploratory: spectrum only, no trend statistic.
    python viscoelastic_spectrum.py [path/to/CPyCl5mM.txt]     (downloads 86 MB if no path is given)
Writes output_v2/viscoelastic_spectrum.csv."""
import os
import sys
import urllib.request
import numpy as np
import pandas as pd
from scipy.optimize import minimize

URL = ("https://raw.githubusercontent.com/softmatterlab/OpticalTweezersTutorial/5954c09/"
       "sec_4_3_microrheology/data/PassiveMicrorheologyData/CPyCl5mM.txt")
FS, L, K = 2000.0, 2 ** 17, np.arange(-10, 11)


def alias(S, w):
    return S(np.abs(w[:, None] + 2 * np.pi * FS * K[None])).sum(1)


def fractional(q, w):
    lt, ls, a, H, noise = q
    if not (0.2 < a <= 1 and 0 < H < 1 and a + H > 1):
        return np.full(len(w), np.nan)
    lam = np.exp(-a * lt)
    S = lambda W: W ** (1 - 2 * H) / (lam ** 2 + 2 * lam * W ** a * np.cos(np.pi * a / 2) + W ** (2 * a))
    return np.exp(ls) * alias(S, w) + np.exp(noise)


def ou(q, w):
    return fractional([q[0], q[1], 1.0, 0.5, q[2]], w)


def two_exponentials(q, w):
    lor = lambda t: alias(lambda W: 1 / (1 + (W * np.exp(t)) ** 2), w)
    return np.exp(q[0]) * lor(q[1]) + np.exp(q[2]) * lor(q[3]) + np.exp(q[4])


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "CPyCl5mM.txt"
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL, path)
    x = pd.read_csv(path, sep=r"\s+", header=None, skiprows=1).values[:, 0]
    tap, P = np.hanning(L), []
    for i in range(0, len(x) - L + 1, L // 2):
        y = x[i:i + L] - x[i:i + L].mean()
        P.append(np.abs(np.fft.rfft(y * tap)) ** 2 / (2 * np.pi * FS * (tap ** 2).sum()))
    neff, P, f = len(x) // L, np.mean(P, 0) / 1e-18, np.fft.rfftfreq(L, 1 / FS)
    e = np.unique(np.round(np.logspace(0, np.log10(L // 2), 45)).astype(int))
    fb = np.array([f[a:b].mean() for a, b in zip(e[:-1], e[1:])])
    pb = np.array([P[a:b].mean() for a, b in zip(e[:-1], e[1:])])
    n = np.diff(e) * neff
    s = (fb > 0.03) & (fb < 1000)
    fb, pb, n = fb[s], pb[s], n[s]
    w, c = 2 * np.pi * fb, np.log(pb[0])
    z = (fb > 20) & (fb < 200)
    print("log-log slope from 20 to 200 Hz: %.2f" % np.polyfit(np.log(fb[z]), np.log(pb[z]), 1)[0])
    starts = {"OU": (ou, [[np.log(t), c - 2 * np.log(t), -6] for t in (.01, .1, 1)]),
              "fractional": (fractional, [[np.log(t), c - 2 * np.log(t), a, h, -6] for t in (.01, .1, .3)
                                          for a, h in ((.6, .7), (.7, .65), (.9, .55))]),
              "two exponentials": (two_exponentials, [[c, np.log(a), c - 6, np.log(b), -6]
                                                      for a, b in ((1, .01), (.3, .03), (3, .005))])}
    rows = []
    for name, (m, q0s) in starts.items():
        def nll(q):
            S = m(q, w)
            return np.sum(n * (np.log(S) + pb / S)) if np.all(S > 0) else 1e12
        r = min((minimize(nll, q, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-6, fatol=1e-4))
                 for q in q0s), key=lambda r: r.fun)
        d = np.log(pb / m(r.x, w))
        rows.append(dict(model=name, contrast_above_saturated=r.fun - np.sum(n * (np.log(pb) + 1)),
                         rms_log_misfit=np.sqrt(np.mean(d ** 2)), largest_misfit_factor=np.exp(np.abs(d).max()),
                         parameters=" ".join("%.4g" % v for v in r.x)))
    out = pd.DataFrame(rows)
    os.makedirs("output_v2", exist_ok=True)
    out.to_csv("output_v2/viscoelastic_spectrum.csv", index=False)
    print(out.round(3).to_string(index=False))
    q = [float(v) for v in out.parameters.iloc[-1].split()]
    print("two relaxation times (s): %.3g and %.3g" % tuple(sorted(np.exp([q[1], q[3]]))))


if __name__ == "__main__":
    main()
