"""Fig. 4 of the paper: abstention against t_c/T.

Usage:
    python make_paper_figures.py OUT_DIR

Reads from OUT_DIR: fisher_grid_summary.csv (fisher_grid.py) and adaptive30_abstention_by_T_over_tc.csv
(vitaldb_abstention.py). Writes fig3_abstention_identifiability.png.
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


if __name__ == "__main__":
    fig_abstention(sys.argv[1])
