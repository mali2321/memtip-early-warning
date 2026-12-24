"""Information about the recovery timescale when memory is unknown (Theorems 2 and 3, Fig. 1, Tables S28 and S29).

Usage:
    python exact_information.py [OUT_DIR=output_v2]

Two models of the same sampled fractional OU record are compared, without simulation:
  whittle  independent exponential periodogram ordinates at the nonzero Fourier frequencies, unaliased spectrum
  exact    the Gaussian likelihood of the d-th differences of the record (d = 1: unknown mean removed;
           d = 2: unknown mean and linear trend removed), aliased spectrum
For each, the standard error of log t_c (inverse root of the information) is given with memory known and as a
ratio when (H, sigma) or (alpha, H, sigma) are unknown.
Writes exact_information.csv, memtip_design_prediction.csv and fig_memory_price.png to OUT_DIR.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular, toeplitz
from scipy.special import zeta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GX, GW = np.polynomial.legendre.leggauss(10)
KA = 30


def nodes(n):
    """Quadrature on (0, pi): geometric panels below pi/n, panels of width about pi/n above."""
    e = np.r_[np.geomspace(1e-10, np.pi / n, 60), np.linspace(np.pi / n, np.pi, n)[1:]]
    h = (e[1:] - e[:-1]) / 2
    x = (e[1:] + e[:-1]) / 2
    return (x[:, None] + h[:, None] * GX).ravel(), (h[:, None] * GW).ravel()


def spectra(w, al, H, ltc):
    """Aliased spectrum S and S times the scores of log t_c, H and alpha (constants dropped)."""
    c = np.cos(np.pi * al / 2) if al != 1 else 0.0
    s = np.sin(np.pi * al / 2)
    out = np.zeros((4, len(w)))
    for k in range(-KA, KA + 1):
        v = np.abs(w + 2 * np.pi * k)
        lv = np.log(v)
        x = np.exp(-al * (lv + ltc))
        D = 1 + 2 * c * x + x * x
        S = np.exp((1 - 2 * H - 2 * al) * lv) / D
        g = 2 * al * (c * x + x * x) / D
        q = (np.pi * s * x + 2 * (c * x + x * x) * (lv + ltc)) / D
        out += S * np.array([np.ones_like(w), g, -2 * lv, -2 * lv + q])
    p = 1 - 2 * H - 2 * al

    def T(p):
        return (2 * np.pi) ** p * (zeta(-p, KA + 1 + w / 2 / np.pi) + zeta(-p, KA + 1 - w / 2 / np.pi))

    def dT(p, h=1e-4):
        return (T(p + h) - T(p - h)) / 2 / h
    lam = np.exp(-al * ltc)
    out[0] += T(p) - 2 * c * lam * T(p - al)
    out[1] += 2 * al * c * lam * T(p - al)
    base = -2 * (dT(p) - 2 * c * lam * dT(p - al))
    out[2] += base
    out[3] += base + lam * ((np.pi * s + 2 * c * ltc) * T(p - al) + 2 * c * dT(p - al))
    return out


def info_exact(n, al, H, ltc, d):
    """Fisher information for (log t_c, log sigma^2, H, alpha) from the d-th differences of n samples."""
    w, q = nodes(n)
    F = spectra(w, al, H, ltc) * np.abs(2 * np.sin(w / 2)) ** (2 * d) * q * 2
    N = n - d
    C = np.empty((4, N))
    for i in range(0, N, 64):
        C[:, i:i + 64] = F @ np.cos(np.outer(w, np.arange(i, min(N, i + 64))))
    L = cholesky(toeplitz(C[0]), lower=True)
    W = []
    for j in (1, 0, 2, 3):
        A = solve_triangular(L, toeplitz(C[j]), lower=True)
        W.append(solve_triangular(L, A.T, lower=True).ravel())
    W = np.array(W)
    return W @ W.T / 2


def info_whittle(n, al, H, ltc):
    w = 2 * np.pi * np.arange(1, (n - 1) // 2 + 1) / n
    c = np.cos(np.pi * al / 2) if al != 1 else 0.0
    s = np.sin(np.pi * al / 2)
    lx = np.log(w) + ltc
    x = np.exp(-al * lx)
    D = 1 + 2 * c * x + x * x
    X = np.array([2 * al * (c * x + x * x) / D, np.ones_like(w), -2 * np.log(w),
                  -2 * np.log(w) + (np.pi * s * x + 2 * (c * x + x * x) * lx) / D])
    return X @ X.T


def se(M, idx):
    """Standard error of parameter 0 with the parameters idx unknown."""
    i = [0] + idx
    A = M[np.ix_(i, i)]
    d = np.sqrt(np.diag(A))
    return float(np.sqrt(np.linalg.inv(A / np.outer(d, d))[0, 0]) / d[0])


def table():
    rows = []
    for al, H in ((0.6, 0.7), (0.8, 0.5), (0.8, 0.7), (0.95, 0.5), (1.0, 0.5)):
        for n in (128, 1024):
            for r in (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000):
                for model in ("whittle", "exact, mean removed", "exact, mean and trend removed"):
                    lt = np.log(r * n)
                    M = info_whittle(n, al, H, lt) if model == "whittle" else \
                        info_exact(n, al, H, lt, 1 if model == "exact, mean removed" else 2)
                    k = se(M, [])
                    rows.append(dict(model=model, alpha=al, H=H, n=n, tc_over_T=r, se_known=k,
                                     ratio_H_unknown=se(M, [1, 2]) / k, ratio_all_unknown=se(M, [1, 2, 3]) / k))
    return pd.DataFrame(rows)


def design_prediction(out):
    """Predicted se(b1) for the MemTip design (L = 128) with constant t_c, against the simulated records of Fig. 2."""
    def pred(al, H, tc, J, L=128):
        w = 2 * np.pi * np.arange(1, L // 2) / L
        F = spectra(w, al, H, np.log(tc))
        g, h, a = F[1] / F[0], F[2] / F[0], F[3] / F[0]
        o = np.ones_like(w)
        M = 0
        for u in (np.arange(J) + 0.5) / J - 0.5:
            X = np.c_[g * u, g, o, o * u, h, h * u, a]
            M = M + X.T @ X
        return se(M, [1, 2, 3, 4, 5, 6])
    rows = []
    g = pd.read_csv(os.path.join(out, "fisher_grid_summary.csv"))
    for x in g.itertuples():
        rows.append(dict(source="Fig. 2 grid", alpha=x.alpha, H=x.H, t_c=x.t_c, n=900,
                         se_predicted=pred(x.alpha, x.H, x.t_c, 7), se_median=x.median_se_b1, abstention=x.abstention))
    c = pd.read_csv(os.path.join(out, "compare_summary.csv"))
    c = c[(c.stat == "memtip") & (c.code == "N1")].set_index("n").abstain
    for n in (450, 900, 1800, 3600):
        rows.append(dict(source="N1", alpha=1.0, H=0.5, t_c=5, n=n, se_predicted=pred(1.0, 0.5, 5, n // 128),
                         se_median=np.nan, abstention=c[n]))
    return pd.DataFrame(rows)


def figure(t, out):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    BLUE, RED = "#1f4e9c", "#b5460f"
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 3.0), sharey=True)
    for ax, al, lab in zip(axs, (0.8, 1.0), "ab"):
        for n, ls, fill in ((128, "--", False), (1024, "-", True)):
            for col, color, mk in (("ratio_H_unknown", BLUE, "o"), ("ratio_all_unknown", RED, "s")):
                s = t[(t.alpha == al) & (t.H == 0.5) & (t.n == n)]
                a = s[s.model == "whittle"]
                b = s[s.model == "exact, mean and trend removed"]
                ax.plot(a.tc_over_T, a[col], ls=ls, color=color, lw=1.3)
                ax.plot(b.tc_over_T, b[col], ls="", marker=mk, color=color, mfc=color if fill else "white", ms=4.5)
        ax.axhline(1, color="#999999", lw=0.7, zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$t_c/T$")
        ax.text(0.0, 1.03, f"({lab})", transform=ax.transAxes, fontweight="bold")
        ax.text(0.12, 1.03, rf"$\alpha={al:g}$, $H=0.5$", transform=ax.transAxes)
        ax.set_ylim(0.85, 160)
    axs[0].set_yticks([1, 2, 5, 10, 20, 50, 100])
    axs[0].set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
    for ax in axs:
        ax.minorticks_off()
    axs[0].set_ylabel(r"Standard error of $\log t_c$," + "\nrelative to known memory")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=RED, marker="s", ms=4.5, label=r"$\alpha$, $H$, $\sigma$ unknown"),
         Line2D([], [], color=BLUE, marker="o", ms=4.5, label=r"$H$, $\sigma$ unknown"),
         Line2D([], [], color="k", ls="-", label="Whittle model"),
         Line2D([], [], color="k", ls="", marker="D", ms=4, label="exact likelihood"),
         Line2D([], [], color="k", ls="--", marker="D", mfc="white", ms=4, label="128 samples")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    fig.savefig(os.path.join(out, "fig_memory_price.png"))
    return fig


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "output_v2"
    t = table()
    t.to_csv(os.path.join(out, "exact_information.csv"), index=False, float_format="%.6g")
    p = design_prediction(out)
    p.to_csv(os.path.join(out, "memtip_design_prediction.csv"), index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print(t[t.n == 1024].round(3).to_string(index=False))
    print(p.round(3).to_string(index=False))
    figure(t, out)
