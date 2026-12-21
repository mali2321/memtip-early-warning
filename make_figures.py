"""Step 8: figures for the pilot (no line, bar or pie charts).

Usage:
    python make_figures.py OUT_DIR

For each window length w in (30, 60) whose files exist in OUT_DIR, reads
pilotW_results.csv and pilotW_method_comparison.csv and writes:
  fig_memory_parameters_W.png  - alpha vs H in control windows, coloured by gamma
  fig_method_comparison_W.png  - alarm rates with 95% CI, and AUROC with 95% CI
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
})


def fig_memory(out_dir, w):
    d = pd.read_csv(os.path.join(out_dir, f"pilot{w}_results.csv"))
    c = d[d.group == "control"]
    at_bound = (c.st_H >= 0.975).mean()
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    sc = ax.scatter(c.st_alpha, c.st_H, c=c.st_gamma, cmap="viridis", s=9, alpha=0.75, linewidths=0, vmin=0, vmax=2)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("\u03b3 (variance exponent)")
    ax.set_xlabel("Intrinsic memory \u03b1 (1 = none)")
    ax.set_ylabel("Forcing persistence H")
    ax.set_title(f"Fitted memory, {len(c)} control windows ({w} min)")
    ax.set_xlim(0.28, 1.03)
    ax.set_ylim(0.0, 1.03)
    ax.annotate(f"{100 * at_bound:.0f}% of windows at\nthe H bound (0.98)", xy=(0.55, 0.975), xytext=(0.33, 0.35),
                fontsize=7, color="#6B6B6B", arrowprops=dict(arrowstyle="-", lw=0.6, color="#6B6B6B"))
    fig.savefig(os.path.join(out_dir, f"fig_memory_parameters_{w}.png"))
    plt.close(fig)


def fig_methods(out_dir, w):
    m = pd.read_csv(os.path.join(out_dir, f"pilot{w}_method_comparison.csv"))
    m = m[m.auroc.notna()].reset_index(drop=True)
    y = list(range(len(m)))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.12))
    h1 = a1.errorbar(m.detection, [v + 0.15 for v in y], xerr=[m.detection - m.detection_lo, m.detection_hi - m.detection],
                     fmt="o", color="#1f4e9c", ms=5, lw=1, capsize=0)
    h2 = a1.errorbar(m.false_alarm, [v - 0.15 for v in y], xerr=[m.false_alarm - m.false_alarm_lo, m.false_alarm_hi - m.false_alarm],
                     fmt="s", mfc="white", color="#6B6B6B", ms=4.5, lw=1, capsize=0)
    a1.axvline(0.05, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
    a1.set_yticks(y)
    a1.set_yticklabels(m.method)
    a1.set_xlabel("Alarm rate at the 95th-percentile threshold")
    a1.set_title(f"Alarm rates, {w} min (IOH n = {int(m.n_ioh[0])}, controls n = {int(m.n_control_test[0])})")
    a2.errorbar(m.auroc, y, xerr=[m.auroc - m.auroc_lo, m.auroc_hi - m.auroc], fmt="o", color="#1f4e9c", ms=5, lw=1, capsize=0)
    a2.axvline(0.5, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
    a2.set_xlabel("AUROC, IOH vs held-out controls")
    a2.set_title("Discrimination (95% bootstrap CI)")
    fig.legend([h1, h2], ["Detection in IOH windows", "False alarm in held-out controls"],
               loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    fig.savefig(os.path.join(out_dir, f"fig_method_comparison_{w}.png"))
    plt.close(fig)


if __name__ == "__main__":
    out = sys.argv[1]
    for w in (30, 60):
        if os.path.exists(os.path.join(out, f"pilot{w}_results.csv")):
            fig_memory(out, w)
            fig_methods(out, w)
    print("figures written to", out)
