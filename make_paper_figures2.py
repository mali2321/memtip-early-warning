"""Paper figures, batch 3 (no line, bar or pie charts).

Usage:
    python make_paper_figures2.py OUT_DIR

Reads from OUT_DIR (each figure is skipped if its inputs are missing):
  compare_summary.csv, compare_thresholds.csv, compare_verdicts.csv   (sim_compare.py)
  ngrip_verdicts.csv, ngrip_segments.csv, ngrip_segments_main.npz      (ngrip_analyze.py)
  eeg_windows_with_clock.csv, eeg_person_methods.csv, ../output/siena_methods.csv       (EEG and Siena runs)
Writes:
  fig1_twin_series.png      two simulated series, one with memory drift and one tipping: colour stripes,
                            segment spectrograms and every method's verdict (n = 3600)
  fig6_honesty_plane.png    worst false-alarm rate over nulls against mean power, N1-calibrated (filled)
                            and worst-case calibrated (open) thresholds, one panel per n
  fig7_verdict_waffle.png   verdict shares per truth class and method, 100 squares each (n = 900)
  figS2_verdict_waffle_3600.png   the same at n = 3600
  fig8_ngrip_atlas.png      NGRIP stadials as colour stripes and the verdict of every method per stadial
  fig5_eeg_levels_and_auroc.png   EEG level shifts (CHB-MIT) and trend-method AUROC in CHB-MIT and Siena
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memtip_core as mc  # noqa: E402
import comparators as cp  # noqa: E402
import sim_compare as sc  # noqa: E402

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})
BLUE = "#1f4e9c"
VCOL = {"Stability-loss warning": "#b34d00", "Mixed mechanism": "#e8a66b", "Memory-driven change": BLUE,
        "Stable": "#d9d9d9", "Unidentifiable": "#ffffff"}
VTXT = {"Stability-loss warning": "warning", "Mixed mechanism": "mixed", "Memory-driven change": "memory change",
        "Stable": "no alarm", "Unidentifiable": "abstain"}
VFONT = {"Stability-loss warning": "white", "Mixed mechanism": "black", "Memory-driven change": "white",
         "Stable": "black", "Unidentifiable": "#444444"}
MCOL = ["#7f7f7f", "#56B4E9", "#009E73", "#CC79A7", "#E69F00", "#0072B2", "#D55E00", "#000000"]
MMRK = ["o", "s", "^", "v", "D", "P", "X", "*"]
SHORT = ["Rolling\nvariance", "Lag-1\nautocorr.", "DFA\nexponent", "PS\nexponent", "Morr-\nBoers",
         "Time-var.\nOU (\u03bb)", "Time-var.\nfGn (H)", "MemTip\nfull"]


def _p(out, name):
    return os.path.join(out, name)


def _have(out, *names):
    miss = [n for n in names if not os.path.exists(_p(out, n))]
    if miss:
        print("skipped (missing " + ", ".join(miss) + ")")
    return not miss


def _tile(ax, x, y, w, h, verdict, text=None, fs=7):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=VCOL[verdict], edgecolor="#999999" if verdict == "Unidentifiable"
                           else "white", lw=0.6, hatch=None))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=VFONT[verdict])


def _verdict_legend(fig, y=-0.02, ncol=5):
    h = [Patch(facecolor=VCOL[v], edgecolor="#999999", hatch=None,
               label=VTXT[v]) for v in cp.VERDICTS]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, handlelength=1.2)


# ---------------------------------------------------------------- Fig. 1
def verdicts_for(r, t):
    v = {}
    for stat, lab in sc.METHODS:
        if stat == "memtip":
            v[lab] = str(cp.memtip_verdict([r.get("z_full", np.nan)], [r.get("se_b1_full", np.inf)],
                                           [r.get("z_memdrift", np.nan)], t["z_full_raw"], t["z_memdrift"])[0])
        else:
            val = r.get(stat, np.nan)
            v[lab] = "Stability-loss warning" if np.isfinite(val) and val > t[stat] else "Stable"
    return v


def fig1_twin(out, n=3600, L=128, tries=40):
    print("Fig. 1: ", end="")
    if not _have(out, "compare_thresholds.csv"):
        return
    thr = pd.read_csv(_p(out, "compare_thresholds.csv"))
    t = thr[thr.n == n].set_index("stat").thr_N1
    pa, pb = sc.P(H=0.55, dH=0.35), sc.P(tc=6.0, b1=sc.L4)
    chosen, last, evaluated = None, None, 0
    for k in range(tries):
        rng = np.random.default_rng(5000 + k)
        xa = mc.simulate_windows(pa, n, 1, rng)[0]
        xb = mc.simulate_windows(pb, n, 1, rng)[0]
        za, zb = [(x - x.mean()) / x.std() for x in (xa, xb)]
        ca, cb = cp.classical_taus(za), cp.classical_taus(zb)
        if not all(c["tau_var"] > t["tau_var"] and c["tau_ac1"] > t["tau_ac1"] for c in (ca, cb)):
            continue
        va, vb = verdicts_for(cp.analyze_all(xa, L), t), verdicts_for(cp.analyze_all(xb, L), t)
        evaluated += 1
        last = (k, za, zb, va, vb)
        if va["MemTip full (adaptive)"] == "Memory-driven change" and vb["MemTip full (adaptive)"] == "Stability-loss warning":
            chosen = last
            break
    if last is None:
        print("no pair with classical alarms in both series; figure not drawn")
        return
    k, za, zb, va, vb = chosen or last
    print(f"pair seed {5000 + k} ({evaluated} pairs fully analysed; "
          f"{'MemTip criterion met' if chosen else 'MemTip criterion NOT met, last pair shown'})")

    mc.configure(0.98, 1, L)
    fig = plt.figure(figsize=(7.2, 5.9))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.3, 1.25], hspace=0.3)
    gs = outer[0].subgridspec(2, 3, height_ratios=[0.18, 1.0], width_ratios=[1, 1, 0.04], hspace=0.12, wspace=0.12)
    titles = ["a  Memory drifts (H 0.55 \u2192 0.90), t$_c$ fixed",
              "b  Slowing (t$_c$ \u00d7 4), memory fixed"]
    specs = []
    for z in (za, zb):
        I, w, u = mc.seg_periodograms(z, L)
        specs.append((np.log10(I), w / (2 * np.pi)))
    allv = np.concatenate([s[0].ravel() for s in specs])
    vmin, vmax = np.percentile(allv, [2, 98])
    for j, (z, title) in enumerate(zip((za, zb), titles)):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(z[None, :], aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, extent=(0, n, 0, 1))
        ax.set_yticks([]); ax.set_xticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=8)
        ax2 = fig.add_subplot(gs[1, j])
        logI, f = specs[j]
        tcen = (np.arange(logI.shape[0]) + 0.5) * L
        im = ax2.pcolormesh(tcen, f, logI.T, cmap="magma", vmin=vmin, vmax=vmax, shading="nearest")
        ax2.set_yscale("log")
        ax2.set_xlabel("Time (samples)")
        if j == 0:
            ax2.set_ylabel("Frequency (cycles per sample)")
        else:
            ax2.set_yticklabels([])
    cax = fig.add_subplot(gs[1, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("log$_{10}$ periodogram")
    ax3 = fig.add_subplot(outer[1].subgridspec(1, 3, width_ratios=[1, 1, 0.04], wspace=0.12)[0, :2])
    labs = [lab for _, lab in sc.METHODS]
    for i, lab in enumerate(labs):
        y = len(labs) - 1 - i
        _tile(ax3, 0, y, 0.96, 0.9, va[lab], VTXT[va[lab]])
        _tile(ax3, 1, y, 0.96, 0.9, vb[lab], VTXT[vb[lab]])
    ax3.set_xlim(-0.02, 2.0); ax3.set_ylim(-0.1, len(labs) + 0.1)
    ax3.set_yticks(np.arange(len(labs)) + 0.45)
    ax3.set_yticklabels(labs[::-1])
    ax3.set_xticks([0.48, 1.48]); ax3.set_xticklabels(["series a (memory drift)", "series b (slowing)"])
    ax3.tick_params(length=0)
    for sp in ax3.spines.values():
        sp.set_visible(False)
    ax3.set_title("c  Verdict of each method at thresholds calibrated to 5% under N1 (n = 3600)", fontsize=8)
    fig.savefig(_p(out, "fig1_twin_series.png"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 6
def fig6_honesty(out):
    print("Fig. 6: ", end="")
    if not _have(out, "compare_summary.csv"):
        return
    s = pd.read_csv(_p(out, "compare_summary.csv"))
    ns = sorted(s.n.unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(7.2, 2.6), sharey=True, gridspec_kw=dict(wspace=0.1))
    axes = np.atleast_1d(axes)
    lo = 0.004
    for ax, n in zip(axes, ns):
        g = s[s.n == n]
        ax.axvspan(lo, 0.05, color="#efefef", zorder=0, lw=0)
        for (stat, lab), col, mk in zip(sc.METHODS, MCOL, MMRK):
            gm = g[g.stat == stat]
            nul = gm[(gm.truth != "tipping") & (gm.code != "N1")]
            tip = gm[gm.truth == "tipping"]
            x0, y0 = max(nul.alarm_N1cal.max(), lo), tip.alarm_N1cal.mean()
            x1, y1 = max(nul.alarm_worstcal.max(), lo), tip.alarm_worstcal.mean()
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, alpha=0.85, shrinkA=3, shrinkB=3,
                                        mutation_scale=7))
            sz = 70 if mk == "*" else 30
            ax.scatter(x0, y0, marker=mk, s=sz, color=col, edgecolor="white", lw=0.4, zorder=4 if mk == "*" else 3)
            ax.scatter(x1, y1, marker=mk, s=sz, facecolor="white", edgecolor=col, lw=0.9, zorder=4 if mk == "*" else 3)
        ax.set_xscale("log")
        ax.set_xlim(lo, 1.1); ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([0.01, 0.05, 0.2, 1]); ax.set_xticklabels(["0.01", "0.05", "0.2", "1"])
        ax.set_title(f"n = {n}")
        ax.set_xlabel("Worst false-alarm rate")
    axes[0].set_ylabel("Mean power, slowing scenarios")
    hs = [Line2D([], [], ls="", marker=mk, color=col, ms=5, label=lab.replace("\n", " "))
          for (_, lab), col, mk in zip(sc.METHODS, MCOL, MMRK)]
    hs += [Line2D([], [], ls="", marker="o", color="black", ms=5, label="filled: 5% under N1"),
           Line2D([], [], ls="", marker="o", mfc="white", color="black", ms=5,
                  label="open: at most 5% under every null")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=4)
    fig.savefig(_p(out, "fig6_honesty_plane.png"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 7
def _largest_remainder(shares, total=100):
    s = np.asarray(shares, float)
    s = s / s.sum() * total if s.sum() > 0 else s
    c = np.floor(s).astype(int)
    for i in np.argsort(-(s - c))[: total - c.sum()]:
        c[i] += 1
    return c


def fig7_waffle(out, n, fname):
    print(f"waffle n={n}: ", end="")
    if not _have(out, "compare_verdicts.csv"):
        return
    v = pd.read_csv(_p(out, "compare_verdicts.csv"))
    v = v[v.n == n]
    if v.empty:
        print("no rows")
        return
    codes = {tr: sorted(v[v.truth == tr].code.unique()) for tr in ("stable", "memory", "tipping")}
    names = {"stable": "Fixed memory and recovery", "memory": "Memory drift", "tipping": "Slowing"}
    share = v.groupby(["truth", "method", "verdict"]).share.mean()
    fig, axes = plt.subplots(3, len(sc.METHODS), figsize=(7.2, 3.4), gridspec_kw=dict(wspace=0.15, hspace=0.12))
    for i, tr in enumerate(("stable", "memory", "tipping")):
        for j, (stat, lab) in enumerate(sc.METHODS):
            ax = axes[i, j]
            cnt = _largest_remainder([share.get((tr, lab, vv), 0.0) for vv in cp.VERDICTS])
            seq = np.repeat(np.arange(len(cp.VERDICTS)), cnt)
            for q, vi in enumerate(seq):
                r, c = divmod(q, 10)
                vv = cp.VERDICTS[vi]
                ax.add_patch(Rectangle((c, 9 - r), 0.86, 0.86, facecolor=VCOL[vv],
                                       edgecolor="#999999" if vv == "Unidentifiable" else "none", lw=0.3))
            ax.set_xlim(-0.2, 10); ax.set_ylim(-0.2, 10); ax.set_aspect("equal"); ax.axis("off")
            if i == 0:
                ax.set_title(SHORT[j], fontsize=7, loc="center")
            if j == 0:
                ax.text(-1.2, 5, f"{names[tr]}\n({', '.join(codes[tr])})", ha="right", va="center", fontsize=7)
    _verdict_legend(fig, y=0.04)
    fig.savefig(_p(out, fname))
    plt.close(fig)
    print("written")


# ---------------------------------------------------------------- Fig. 8
def fig8_ngrip(out):
    print("Fig. 8: ", end="")
    if not _have(out, "ngrip_verdicts.csv", "ngrip_segments.csv", "ngrip_segments_main.npz"):
        return
    vr = pd.read_csv(_p(out, "ngrip_verdicts.csv"))
    vr = vr[(vr.config == "main") & (vr.stat != "z_memdrift")]
    sg = pd.read_csv(_p(out, "ngrip_segments.csv"))
    sg = sg[(sg.config == "main") & sg.kept.astype(str).eq("True") & sg.event.isin(vr.event)]
    sg = sg.sort_values("onset_age", ascending=False).reset_index(drop=True)
    data = np.load(_p(out, "ngrip_segments_main.npz"))
    labs = [lab for _, lab in sc.METHODS]
    total = sg.n.sum(); gap = 0.012 * total
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    top = len(labs) + 0.25
    x0 = 0.0
    centers = []
    for _, s in sg.iterrows():
        w = float(s.n)
        z = data[s.event]; z = (z - z.mean()) / z.std()
        ax.imshow(z[None, :], extent=(x0, x0 + w, top, top + 1.2), aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
        for i, lab in enumerate(labs):
            row = vr[(vr.event == s.event) & (vr.method == lab)]
            if row.empty:
                continue
            verdict = row.verdict.iloc[0]
            p = row.p.iloc[0]
            txt = f"{p:.2f}" if w > 0.05 * total else None
            _tile(ax, x0, len(labs) - 1 - i, w, 0.88, verdict, txt)
        centers.append((x0 + w / 2, f"{s.event}\n{s.onset_age / 1000:.1f} ka"))
        x0 += w + gap
    ax.set_xlim(-gap, x0); ax.set_ylim(-0.15, top + 1.3)
    ax.set_xticks([c for c, _ in centers]); ax.set_xticklabels([l for _, l in centers], fontsize=7)
    ax.set_yticks(list(np.arange(len(labs)) + 0.44) + [top + 0.6])
    ax.set_yticklabels(labs[::-1] + ["\u03b4$^{18}$O anomaly"])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Stadials before Dansgaard-Oeschger warmings (width = stadial length; "
                 "numbers = bootstrap p-values)", fontsize=8)
    _verdict_legend(fig, y=0.0)
    fig.savefig(_p(out, "fig8_ngrip_atlas.png"))
    plt.close(fig)
    print("written")


# ---------------------------------------------------------------- Fig. 5 (revised)
def _case_diffs(d, col, maxd=2.0):
    res = {}
    for case, dc in d.groupby("case"):
        pre = dc[dc.group == "preictal"]; inter = dc[dc.group == "interictal"]
        per = []
        for _, p in pre.iterrows():
            dh = np.abs(inter.clock_h - p.clock_h); dh = np.minimum(dh, 24 - dh)
            m = inter[dh <= maxd]
            if len(m):
                per.append(p[col] - m[col].mean())
        if per:
            res[case] = np.mean(per)
    return pd.Series(res, dtype=float)


def fig5_v2(out):
    print("Fig. 5: ", end="")
    if not _have(out, "eeg_windows_with_clock.csv", "eeg_person_methods.csv"):
        return
    d = pd.read_csv(_p(out, "eeg_windows_with_clock.csv"))
    fig = plt.figure(figsize=(7.2, 4.9))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 1.1], hspace=0.5, wspace=0.65)
    panels = [("st_H", "a  Forcing persistence H"), ("st_chi", "b  Aperiodic exponent \u03c7"),
              ("log_tc", "c  Timescale, log t$_c$"), ("ac1_level", "d  Autocorrelation, 31 ms")]
    rng = np.random.default_rng(1)
    for k, (col, lab) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        s = _case_diffs(d, col)
        ax.scatter(rng.uniform(-0.12, 0.12, len(s)), s.values, s=14, color=BLUE, alpha=0.8, linewidths=0)
        ax.plot([-0.25, 0.25], [s.median()] * 2, color="black", lw=1.5)
        ax.axhline(0, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
        ax.set_xlim(-0.4, 0.4); ax.set_xticks([])
        ax.set_title(f"{lab}\n{int((s > 0).sum())} of {len(s)} cases higher", fontsize=7)
        ax.margins(y=0.08)
        if k == 0:
            ax.set_ylabel("Pre-ictal minus clock-matched\ninterictal (case mean)")
    a1 = fig.add_subplot(gs[1, :2]); a2 = fig.add_subplot(gs[1, 2:], sharey=a1)
    # Panel f shows the pre-registered Siena analysis (version 1, no winsorizing), read from SIENA_PREREG_DIR
    # (default: the output/ folder beside OUT_DIR); the winsorized version is a sensitivity analysis only.
    prereg = os.environ.get("SIENA_PREREG_DIR",
                            os.path.join(os.path.dirname(os.path.abspath(out)), "output"))
    if not os.path.exists(os.path.join(prereg, "siena_methods.csv")):
        print(f"(pre-registered Siena results not found in {prereg}; cannot draw panel f) ", end="")
        raise FileNotFoundError("Run the prespecified Siena analysis before preparing Fig. 7")
    for ax, path, title in ((a1, _p(out, "eeg_person_methods.csv"), "e  CHB-MIT, discovery"),
                            (a2, os.path.join(prereg, "siena_methods.csv"),
                             "f  Siena, prespecified analysis")):
        m = pd.read_csv(path)
        m = m[~m.method.isin(["MemTip basic", "MemTip noise-robust"])].reset_index(drop=True)
        y = np.arange(len(m))[::-1]
        ax.errorbar(m.auroc, y, xerr=[m.auroc - m.auroc_lo, m.auroc_hi - m.auroc], fmt="o", color=BLUE, ms=4.5,
                    lw=1, capsize=0)
        ax.axvline(0.5, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
        ax.set_xlim(0.2, 0.85)
        ax.set_yticks(y); ax.set_yticklabels(m.method)
        ax.set_xlabel("AUROC, 95% cluster bootstrap CI")
        ax.set_title(f"{title}\n{int(m.n_preictal[0])} pre-ictal, {int(m.n_interictal[0])} interictal windows",
                     fontsize=7)
    plt.setp(a2.get_yticklabels(), visible=False)
    fig.savefig(_p(out, "fig5_eeg_levels_and_auroc.png"))
    plt.close(fig)
    print("written")


if __name__ == "__main__":
    out = sys.argv[1]
    fig5_v2(out)
    fig8_ngrip(out)
    fig6_honesty(out)
    fig7_waffle(out, 900, "fig7_verdict_waffle.png")
    fig7_waffle(out, 3600, "figS2_verdict_waffle_3600.png")
    fig1_twin(out)
    print("figures written to", out)
