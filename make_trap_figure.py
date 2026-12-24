"""Figure of the two optical-trap controls and the check of Corollary 2 on its constant arms.

Usage:
    python make_trap_figure.py ../optical_trap_data output_v2

Run after optical_trap_control.py and optical_trap_memory.py. Reads its tables and the three .mat files; writes trap_se_check.csv and
fig_trap.png to the output folder. The comparison of standard errors was not part of the protocol (post hoc).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_information as ei  # noqa: E402

STEP, SEG, DT = 7, 128, 1e-5
POWER = {"9.2 mW": ("III", 481.0), "6.0 mW": ("II", 300.0), "2.3 mW": ("I", 116.0)}  # corner frequency in Hz
COL = {"9.2 mW": "#1f4e9c", "6.0 mW": "#2a9d8f", "2.3 mW": "#b5460f"}
MARK = {"9.2 mW": "o", "6.0 mW": "s", "2.3 mW": "^"}
NAMES = [("tau_var", "Rolling variance"), ("tau_ac1", "Lag-1 autocorrelation"), ("tau_dfa", "DFA exponent"),
         ("tau_ps", "Power-spectrum exponent"), ("mb_stat", "Morr\u2013Boers"),
         ("z_lam", "Time-varying OU ($\\lambda$ only)"), ("z_hon", "Time-varying fGn ($H$ only)"),
         ("memtip", "MemTip")]


def predicted_se(tc, J, al=1.0, H=0.5):
    """Standard error of b1 for the MemTip design with constant t_c (in samples), as in Table S29."""
    w = 2 * np.pi * np.arange(1, SEG // 2) / SEG
    F = ei.spectra(w, al, H, np.log(tc))
    g, h, a = F[1] / F[0], F[2] / F[0], F[3] / F[0]
    o = np.ones_like(w)
    M = 0
    for u in (np.arange(J) + 0.5) / J - 0.5:
        X = np.c_[g * u, g, o, o * u, h, h * u, a]
        M = M + X.T @ X
    return ei.se(M, [1, 2, 3, 4, 5, 6])


def main():
    data, out = sys.argv[1], sys.argv[2]
    raw = pd.read_csv(os.path.join(out, "trap_raw.csv"))
    rates = pd.read_csv(os.path.join(out, "trap_rates.csv"))
    rows = []
    for n in (900, 1800, 3600):
        for p, (_, fc) in POWER.items():
            tc = 1 / (2 * np.pi * fc) / (STEP * DT)
            s = raw[(raw.n == n) & (raw.arm == "constant " + p)].se_b1_full
            rows.append(dict(n=n, power=p, t_c_samples=tc, records=len(s), se_predicted=predicted_se(tc, n // SEG),
                             se_median=s.median(), se_q25=s.quantile(0.25), se_q75=s.quantile(0.75),
                             abstention=float((~np.isfinite(s) | (s > 1)).mean())))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(out, "trap_se_check.csv"), index=False, float_format="%.4g")
    print(S.round(3).to_string(index=False))

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig = plt.figure(figsize=(6.9, 5.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.12], hspace=0.5)
    g0, g1 = gs[0].subgridspec(1, 2, wspace=0.34), gs[1].subgridspec(1, 2, wspace=0.08)
    a, c, b = fig.add_subplot(g0[0]), fig.add_subplot(g0[1]), fig.add_subplot(g1[0])
    e2 = fig.add_subplot(g1[1], sharey=b)

    fs = 1 / (STEP * DT)
    for p, (e, fc) in POWER.items():
        x = np.asarray(loadmat(os.path.join(data, f"Data_x_positions_Exp_{e}.mat"))["x"], float) * 1e9
        x = (x - x.mean(0))[::STEP]
        f, P = welch(x, fs, nperseg=8192, axis=0)
        f, P = f[1:-1], P[1:-1].mean(1)
        k = np.digitize(f, np.geomspace(f[0], f[-1] * 1.001, 28))
        fb = np.array([f[k == i].mean() for i in np.unique(k)])
        Pb = np.array([P[k == i].mean() for i in np.unique(k)])
        phi = np.exp(-2 * np.pi * fc / fs)
        g = np.geomspace(f[0], f[-1], 300)
        a.plot(g, 2 * x.var(0).mean() / fs * (1 - phi ** 2) / (1 - 2 * phi * np.cos(2 * np.pi * g / fs) + phi ** 2),
               color=COL[p], lw=1.1)
        a.plot(fb, Pb, ls="", marker=MARK[p], ms=3.6, mfc="white", color=COL[p], label=p)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("Frequency (Hz)")
    a.set_ylabel("Power density (nm$^2$/Hz)")
    a.legend(title="Laser power", title_fontsize=8, loc="lower left", handletextpad=0.2)

    for p in POWER:
        s = S[S.power == p]
        c.errorbar(s.se_predicted, s.se_median, yerr=[s.se_median - s.se_q25, s.se_q75 - s.se_median], ls="",
                   marker=MARK[p], ms=5, color=COL[p], lw=1, label=p)
    lim = (0.28, 2.2)
    c.plot(lim, lim, color="#999999", lw=0.8, zorder=0)
    c.axhline(1, color="#999999", lw=0.8, ls=":", zorder=0)
    c.text(0.30, 1.05, "abstains above", fontsize=8, color="#555555", va="bottom")
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlim(lim)
    c.set_ylim(lim)
    t = [0.3, 0.5, 1, 2]
    c.set_xticks(t, [str(v) for v in t])
    c.set_yticks(t, [str(v) for v in t])
    c.minorticks_off()
    c.set_xlabel("Predicted se($b_1$)")
    c.set_ylabel("Fitted se($b_1$), constant power")

    RED, BLUE, VIO = "#b5460f", "#1f4e9c", "#7b3fa0"
    R = rates[rates.n == 3600]
    M = pd.read_csv(os.path.join(out, "trapmem_rates.csv"))
    M = M[M.n == 3600]

    def mark(ax, r, y, color, mk, ms, fill):
        ax.plot([r.lo, r.hi], [y] * 2, color=color, lw=1.1)
        ax.plot(r.alarm, y, mk, ms=ms, color=color, mfc=color if fill else "white", clip_on=False, zorder=3)
    for i, (stat, name) in enumerate(NAMES):
        y = len(NAMES) - 1 - i
        for cal, dy, fill in (("N1", 0.17, True), ("worst", -0.17, False)):
            q = R[(R.stat == stat) & (R.calibration == cal)].set_index("arm")
            mark(b, q.loc["slowing"], y + dy, RED, "o", 5.5, fill)
            k = q.loc[[v for v in q.index if v.startswith("constant")]]
            mark(b, k.loc[k.alarm.idxmax()], y + dy, BLUE, "D", 4.5, fill)
            q = M[(M.stat == stat) & (M.calibration == cal)].set_index("arm")
            mark(e2, q.loc["slowing"], y + dy, RED, "o", 5.5, fill)
            mark(e2, q.loc["memory, all powers"], y + dy, VIO, "^", 5.5, fill)
        for ax in (b, e2):
            if i:
                ax.axhline(y + 0.5, color="#e5e5e5", lw=0.6, zorder=0)
    for ax, t in ((b, "Recordings as measured"), (e2, "Memory of the force changed")):
        ax.axvline(0.05, color="#999999", lw=0.8, ls=":", zorder=0)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel("Share of records with an alarm")
        ax.set_title(t, fontsize=9, loc="center", pad=5)
        ax.tick_params(axis="y", length=0)
    b.set_yticks(range(len(NAMES)), [n for _, n in NAMES][::-1])
    b.set_ylim(-0.5, len(NAMES) - 0.5)
    e2.tick_params(axis="y", labelleft=False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=RED, marker="o", ms=5.5, lw=1.1, label="trap softened (slowing)"),
         Line2D([], [], color="k", marker="o", ms=5, ls="", label="N1 thresholds"),
         Line2D([], [], color=BLUE, marker="D", ms=4.5, lw=1.1, label="no change, highest of three powers"),
         Line2D([], [], color="k", marker="o", ms=5, ls="", mfc="white", label="worst-case thresholds"),
         Line2D([], [], color=VIO, marker="^", ms=5.5, lw=1.1, label="only memory changed")]
    b.legend(handles=h, loc="upper center", bbox_to_anchor=(0.72, -0.2), ncol=3, columnspacing=1.4,
             handletextpad=0.5)
    for ax, l in ((a, "a"), (c, "b")):
        ax.text(-0.24, 1.04, f"({l})", transform=ax.transAxes, fontweight="bold")
    b.text(-0.62, 1.04, "(c)", transform=b.transAxes, fontweight="bold")
    e2.text(0.0, 1.04, "(d)", transform=e2.transAxes, fontweight="bold")
    fig.savefig(os.path.join(out, "fig_trap.png"))
    return fig


if __name__ == "__main__":
    main()
