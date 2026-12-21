"""Paper figures (no line, bar or pie charts).

Usage:
    python make_paper_figures.py OUT_DIR

Reads from OUT_DIR:
  sim_adaptive_summary.csv              (adaptive.py sim)
  fisher_grid_summary.csv               (fisher_grid.py)
  adaptive30_abstention_by_T_over_tc.csv (analyze_pilot.py on the adaptive VitalDB results)
  eeg_windows_with_clock.csv            (eeg_clock_match.py, run with the levels file)
  adaptive30_method_comparison.csv      (analyze_pilot.py on the adaptive VitalDB results)
Writes fig2_simulation_alarm_rates.png, fig3_abstention_identifiability.png, fig4_vitaldb_methods.png,
fig5_eeg_level_shifts.png.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})
BLUE, GREY, ORANGE = "#1f4e9c", "#6B6B6B", "#c4580a"


def wilson(p, n):
    z = norm.ppf(0.975)
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def fig_sim(out):
    s = pd.read_csv(os.path.join(out, "sim_adaptive_summary.csv"))
    s = s[s.model == "adaptive"].set_index("scenario")
    cols = ["Rolling variance", "Lag-1 autocorrelation", "Morr-Boers", "MemTip basic", "MemTip noise-robust",
            "MemTip full"]
    M = s[cols].values
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    im = ax.imshow(M, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.55 else "black")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["Rolling\nvariance", "Lag-1\nautocorrelation", "Morr-Boers\n(OU red noise)", "MemTip\nbasic",
                        "MemTip\nnoise-robust", "MemTip full\n(adaptive)"])
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(s.index)
    ax.axhline(5.5, color=ORANGE, lw=1.0)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Alarm rate (%), thresholds calibrated to 5% under N1")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("alarm rate")
    fig.savefig(os.path.join(out, "fig2_simulation_alarm_rates.png"))
    plt.close(fig)


def fig_abstention(out):
    g = pd.read_csv(os.path.join(out, "fisher_grid_summary.csv"))
    v = pd.read_csv(os.path.join(out, "adaptive30_abstention_by_T_over_tc.csv"))
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for (a, h), gg in g.groupby(["alpha", "H"]):
        lo, hi = wilson(gg.abstention.values, gg.n.values)
        mk = "o" if a >= 1 else "s"
        ax.errorbar(gg.tc_over_T, gg.abstention, yerr=[gg.abstention - lo, hi - gg.abstention], fmt=mk,
                    color=GREY if a >= 1 else BLUE, mfc="white" if a < 1 else GREY, ms=4.5, lw=0.8, capsize=0,
                    label=f"simulated, alpha {a:g}, H {h:g}")
    x = 1.0 / v.T_over_tc_median
    lo, hi = wilson(v.abstention.values, v.n.values)
    ax.errorbar(x, v.abstention, yerr=[v.abstention - lo, hi - v.abstention], fmt="D", color=ORANGE, ms=5,
                lw=0.8, capsize=0, label="VitalDB tertiles of fitted t_c/T")
    ax.set_xscale("log")
    ax.set_xlabel("t_c / T (window length T = 900 samples)")
    ax.set_ylabel("Share of windows where MemTip abstains")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Abstention tracks identifiability")
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(out, "fig3_abstention_identifiability.png"))
    plt.close(fig)


def fig_vitaldb(out, prefix="adaptive30"):
    m = pd.read_csv(os.path.join(out, f"{prefix}_method_comparison.csv"))
    m = m[m.auroc.notna()].reset_index(drop=True)
    m["method"] = m.method.replace({"MemTip full": "MemTip full (adaptive)"})
    y = list(range(len(m)))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    h1 = a1.errorbar(m.detection, [v + 0.15 for v in y], xerr=[m.detection - m.detection_lo, m.detection_hi - m.detection],
                     fmt="o", color=BLUE, ms=4.5, lw=1, capsize=0)
    h2 = a1.errorbar(m.false_alarm, [v - 0.15 for v in y],
                     xerr=[m.false_alarm - m.false_alarm_lo, m.false_alarm_hi - m.false_alarm],
                     fmt="s", mfc="white", color=GREY, ms=4, lw=1, capsize=0)
    a1.axvline(0.05, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
    a1.set_yticks(y)
    a1.set_yticklabels(m.method)
    a1.set_xlabel("Alarm rate at the 95th-percentile threshold")
    a1.set_title("Alarm rates")
    a2.errorbar(m.auroc, y, xerr=[m.auroc - m.auroc_lo, m.auroc_hi - m.auroc], fmt="o", color=BLUE, ms=4.5, lw=1,
                capsize=0)
    a2.axvline(0.5, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
    a2.set_xlabel("AUROC with 95% bootstrap CI")
    a2.set_title("Discrimination")
    fig.legend([h1, h2], [f"Detection in IOH windows (n = {int(m.n_ioh[0])})",
                          f"False alarm in held-out controls (n = {int(m.n_control_test[0])})"],
               loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2)
    fig.savefig(os.path.join(out, "fig4_vitaldb_methods.png"))
    plt.close(fig)


def case_diffs(d, col, maxd=2.0):
    out = {}
    for case, dc in d.groupby("case"):
        pre = dc[dc.group == "preictal"]; inter = dc[dc.group == "interictal"]
        per = []
        for _, p in pre.iterrows():
            dh = np.abs(inter.clock_h - p.clock_h); dh = np.minimum(dh, 24 - dh)
            m = inter[dh <= maxd]
            if len(m):
                per.append(p[col] - m[col].mean())
        if per:
            out[case] = np.mean(per)
    return pd.Series(out, dtype=float)


def fig_eeg(out):
    d = pd.read_csv(os.path.join(out, "eeg_windows_with_clock.csv"))
    panels = [("st_H", "Forcing persistence H"), ("st_chi", "Aperiodic exponent \u03c7"),
              ("log_tc", "Timescale, log t$_c$"), ("ac1_level", "Autocorrelation, 31 ms")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.4), gridspec_kw=dict(wspace=0.6))
    rng = np.random.default_rng(1)
    for ax, (col, lab) in zip(axes, panels):
        s = case_diffs(d, col)
        x = rng.uniform(-0.12, 0.12, len(s))
        ax.scatter(x, s.values, s=14, color=BLUE, alpha=0.8, linewidths=0)
        ax.plot([-0.25, 0.25], [s.median()] * 2, color="black", lw=1.5)
        ax.axhline(0, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
        ax.set_xlim(-0.4, 0.4)
        ax.set_xticks([])
        ax.set_title(f"{lab}\n{int((s > 0).sum())} of {len(s)} cases higher", fontsize=7)
        ax.margins(y=0.08)
    axes[0].set_ylabel("Pre-ictal minus clock-matched\ninterictal (case mean)")
    fig.savefig(os.path.join(out, "fig5_eeg_level_shifts.png"))
    plt.close(fig)


if __name__ == "__main__":
    out = sys.argv[1]
    fig_sim(out)
    fig_abstention(out)
    fig_vitaldb(out)
    if os.path.exists(os.path.join(out, "eeg_windows_with_clock.csv")):
        fig_eeg(out)
    print("figures written to", out)
