"""Paper figures, batch 4 (no line, bar or pie charts).

Usage:
    python make_paper_figures3.py OUT_DIR

Reads semisynth_verdicts.csv (semisynth.py) and vitaldb_compare_methods.csv (vitaldb_compare.py) from OUT_DIR.
Writes:
  fig9_real_background_benchmark.png  verdict shares per arm (real background unchanged, + memory drift,
                                      + slowing, + both) and method, 100 squares each
  fig10_vitaldb_audit.png             a: false alarms in real control windows against detection in IOH windows
                                      at simulation thresholds (filled: N1, open: worst case);
                                      b: AUROC with 95% bootstrap CI
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comparators as cp  # noqa: E402
import make_paper_figures2 as f2  # noqa: E402  (style, colours, helpers)

SHORT9 = f2.SHORT + ["MemTip\n+ noise"]
MCOL9 = f2.MCOL + ["#56595c"]
MMRK9 = f2.MMRK + ["p"]
ARMS = [("base", "Real background\n(no change)"), ("memory", "+ memory drift"),
        ("slowing", "+ slowing\n(t$_c$ \u00d7 4)"), ("both", "+ slowing and\nmemory drift")]


def fig9(out):
    print("Fig. 9: ", end="")
    if not f2._have(out, "semisynth_verdicts.csv"):
        return
    v = pd.read_csv(os.path.join(out, "semisynth_verdicts.csv"))
    share = v.groupby(["arm", "method", "verdict"]).share.mean()
    fig, axes = plt.subplots(len(ARMS), len(cp.METHODS_ALL), figsize=(7.2, 4.0),
                             gridspec_kw=dict(wspace=0.15, hspace=0.12))
    for i, (arm, lab_arm) in enumerate(ARMS):
        for j, (stat, lab) in enumerate(cp.METHODS_ALL):
            ax = axes[i, j]
            cnt = f2._largest_remainder([share.get((arm, lab, vv), 0.0) for vv in cp.VERDICTS])
            for q, vi in enumerate(np.repeat(np.arange(len(cp.VERDICTS)), cnt)):
                r, c = divmod(q, 10)
                vv = cp.VERDICTS[vi]
                ax.add_patch(Rectangle((c, 9 - r), 0.86, 0.86, facecolor=f2.VCOL[vv],
                                       edgecolor="#999999" if vv == "Unidentifiable" else "none", lw=0.3))
            ax.set_xlim(-0.2, 10); ax.set_ylim(-0.2, 10); ax.set_aspect("equal"); ax.axis("off")
            if i == 0:
                ax.set_title(SHORT9[j], fontsize=7, loc="center")
            if j == 0:
                ax.text(-1.2, 5, lab_arm, ha="right", va="center", fontsize=7)
    f2._verdict_legend(fig, y=0.05)
    fig.savefig(os.path.join(out, "fig9_real_background_benchmark.png"))
    plt.close(fig)
    print("written")


def fig10(out):
    print("Fig. 10: ", end="")
    if not f2._have(out, "vitaldb_compare_methods.csv"):
        return
    m = pd.read_csv(os.path.join(out, "vitaldb_compare_methods.csv"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.85, width_ratios=[1, 1]))
    lo = 0.0018
    a1.axvspan(lo, 0.05, color="#efefef", zorder=0, lw=0)
    for (stat, lab), col, mk in zip(cp.METHODS_ALL, MCOL9, MMRK9):
        r = m[m.stat == stat]
        if r.empty:
            continue
        r = r.iloc[0]
        sz = 70 if mk == "*" else 32
        x0, y0 = max(r.fa_simN1, lo), r.det_simN1
        a1.scatter(x0, y0, marker=mk, s=sz, color=col, edgecolor="white", lw=0.4, zorder=3)
        if "fa_simworst" in r and np.isfinite(r.get("fa_simworst", np.nan)):
            x1, y1 = max(r.fa_simworst, lo), r.det_simworst
            a1.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, alpha=0.85, shrinkA=3, shrinkB=3,
                                        mutation_scale=7))
            a1.scatter(x1, y1, marker=mk, s=sz, facecolor="white", edgecolor=col, lw=0.9, zorder=3)
    a1.set_xscale("log"); a1.set_xlim(lo, 1.1); a1.set_ylim(-0.03, 1.03)
    a1.set_xticks([0.01, 0.05, 0.2, 1]); a1.set_xticklabels(["0.01", "0.05", "0.2", "1"])
    a1.set_xlabel("False alarm in real control windows")
    a1.set_ylabel("Detection in IOH windows")
    a1.set_title("a  Simulation thresholds applied to VitalDB", fontsize=8)
    order = list(range(len(m)))[::-1]
    a2.errorbar(m.auroc, order, xerr=[m.auroc - m.auroc_lo, m.auroc_hi - m.auroc], fmt="o", color=f2.BLUE, ms=4,
                lw=1, capsize=0)
    a2.axvline(0.5, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
    a2.set_yticks(order); a2.set_yticklabels(m.method)
    a2.set_xlabel("AUROC, IOH vs held-out controls")
    a2.set_title("b  Discrimination", fontsize=8)
    hs = [Line2D([], [], ls="", marker=mk, color=col, ms=5, label=lab)
          for (stat, lab), col, mk in zip(cp.METHODS_ALL, MCOL9, MMRK9)]
    hs += [Line2D([], [], ls="", marker="o", color="black", ms=5, label="filled: 5% under simulated N1"),
           Line2D([], [], ls="", marker="o", mfc="white", color="black", ms=5, label="open: worst-case calibrated")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=3)
    fig.savefig(os.path.join(out, "fig10_vitaldb_audit.png"))
    plt.close(fig)
    print("written")


if __name__ == "__main__":
    o = sys.argv[1]
    fig9(o)
    fig10(o)
    print("figures written to", o)
