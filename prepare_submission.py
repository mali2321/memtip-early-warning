"""Build the submission package from the version 2 results (no new computation, only tables and copies).

Usage:
    python prepare_submission.py [OUT_DIR=submission]

Writes:
  OUT_DIR/figures/          Fig1.png ... Fig7.png and FigS1.png, FigS2.png in the order of the manuscript
  OUT_DIR/supplementary_tables.md   Tables S1-S27 (markdown), read from output_v2/ and output/
  OUT_DIR/replication_package/      code, documentation and result tables for GitHub and the journal
  OUT_DIR/replication_package.zip
"""
import os
import shutil
import sys
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, "output_v2")
V1 = os.path.join(HERE, "output")

FIGURES = [("Fig1", "fig1_twin_series.png"), ("Fig2", "fig6_honesty_plane.png"),
           ("Fig3", "fig7_verdict_waffle.png"), ("Fig4", "fig3_abstention_identifiability.png"),
           ("Fig5", "fig10_vitaldb_audit.png"), ("Fig6", "fig9_real_background_benchmark.png"),
           ("Fig7", "fig5_eeg_levels_and_auroc.png"),
           ("FigS1", "figS2_verdict_waffle_3600.png"), ("FigS2", "fig8_ngrip_atlas.png")]
SHORT = {"Rolling variance": "Variance", "Lag-1 autocorrelation": "AC1", "DFA exponent (Livina-Lenton)": "DFA",
         "PS exponent (Prettyman)": "PS", "Morr-Boers OU red noise": "Morr-Boers",
         "Time-varying OU (lambda only)": "lambda-only", "Time-varying fGn (H only)": "H-only",
         "MemTip full (adaptive)": "MemTip", "MemTip full + noise": "MemTip + noise"}
ORDER = list(SHORT.values())


# ---------------------------------------------------------------- markdown helpers
def fmt(v):
    if isinstance(v, float):
        return "" if pd.isna(v) else f"{v:.3f}"
    return str(v)


def md(df, index=True):
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(fmt(v).replace("|", "/") for v in r.values) + " |")
    return "\n".join(lines)


def read(folder, name):
    p = os.path.join(folder, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def pivot(df, index, value):
    df = df.copy()
    df["method"] = df.method.map(SHORT).fillna(df.method)
    t = df.pivot_table(index=index, columns="method", values=value, sort=False)
    return t[[c for c in ORDER if c in t.columns]]


def honesty(df, null_mask, tip_mask, col_fa, col_pow):
    rows = []
    for (n, m), g in df.groupby(["n", "method"], sort=False):
        nul, tip = g[null_mask(g)], g[tip_mask(g)]
        rows.append({"n": n, "method": SHORT.get(m, m),
                     "worst false alarm": nul[col_fa].max(), "worst null": nul.loc[nul[col_fa].idxmax(), "code"],
                     "mean power": tip[col_pow].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tables
def tables():
    out = ["# Supplementary tables", "",
           "All values are read from the result files of the replication package (output_v2/: winsorized series, "
           "the version reported in the paper; output/: version 1 without winsorizing). 500 replicates per "
           "simulation cell unless stated otherwise.", ""]
    s = read(V2, "compare_summary.csv")
    k = 1
    for col, cal in (("alarm_N1cal", "N1-calibrated"), ("alarm_worstcal", "worst-case calibrated")):
        for n in sorted(s.n.unique()):
            out += [f"## Table S{k}. Alarm rates by scenario, n = {n}, {cal} thresholds", "",
                    md(pivot(s[s.n == n], "code", col).join(
                        s[(s.n == n) & (s.method == "MemTip full (adaptive)")].set_index("code")["abstain"]
                        .rename("MemTip abstention"))), ""]
            k += 1
    # off-model
    o2, o1 = read(V2, "offmodel_summary.csv"), read(V1, "offmodel_summary.csv")
    for n in (900, 3600):
        out += [f"## Table S{k}. Off-model scenarios, n = {n}: alarm rates at transferred worst-case thresholds "
                "(winsorized)", "", md(pivot(o2[o2.n == n], "code", "alarm_worstcal")), ""]
        k += 1
    if o1 is not None:
        out += [f"## Table S{k}. Off-model scenarios, n = 3600, without winsorizing (version 1)", "",
                md(pivot(o1[o1.n == 3600], "code", "alarm_worstcal")), ""]
        k += 1
    # robust transforms
    r = read(V1, "robtails_summary.csv")
    if r is not None:
        rows = []
        for (tr, n, m), g in r.groupby(["transform", "n", "method"], sort=False):
            off_nul = g[(g.truth != "tipping") & (g.model == "off")]
            rows.append({"transform": tr, "n": n, "method": SHORT.get(m, m),
                         "O5 false alarm (worst-case cal.)": float(g[g.code == "O5"].alarm_worstcal.iloc[0]),
                         "worst off-model false alarm (all-null cal.)": off_nul.alarm_allcal.max(),
                         "A1 power (all-null cal.)": float(g[g.code == "A1"].alarm_allcal.iloc[0]),
                         "T1 power (all-null cal.)": float(g[g.code == "T1"].alarm_allcal.iloc[0]),
                         "T2 power (all-null cal.)": float(g[g.code == "T2"].alarm_allcal.iloc[0]),
                         "T3 power (all-null cal.)": float(g[g.code == "T3"].alarm_allcal.iloc[0])})
        out += [f"## Table S{k}. Robust pre-processing: 4-MAD winsorizing (clip) against rank-based normal "
                "scores (ns), thresholds recalibrated on transformed series", "", md(pd.DataFrame(rows), False), ""]
        k += 1
    # version 1 against version 2
    c1 = read(V1, "compare_summary.csv")
    if c1 is not None:
        h = []
        for lab, d in (("v1", c1), ("v2", s)):
            t = honesty(d, lambda g: (g.truth != "tipping") & (g.code != "N1"), lambda g: g.truth == "tipping",
                        "alarm_N1cal", "alarm_worstcal")
            t.insert(0, "version", lab)
            h.append(t)
        h = pd.concat(h).rename(columns={"worst false alarm": "worst false alarm (N1-cal.)",
                                         "mean power": "mean power (worst-case cal.)"})
        out += [f"## Table S{k}. Main simulation without (v1) and with (v2) winsorizing", "", md(h, False), ""]
        k += 1
    # measurement-noise variant
    nz = read(V2, "sim_noise_summary.csv")
    if nz is not None:
        nz = nz.copy()
        nz["method"] = nz.method.map(SHORT).fillna(nz.method)
        out += [f"## Table S{k}. Measurement-noise variant: alarm rate and abstention at N1-calibrated thresholds",
                "", md(nz[["n", "code", "method", "alarm_N1cal", "abstain"]], False), ""]
        k += 1
    # VitalDB calibrations
    v = read(V2, "vitaldb_compare_methods.csv")
    if v is not None:
        cols = [c for c in ["method", "fa_simN1", "det_simN1", "fa_simworst", "det_simworst", "fa_real", "det_real",
                            "auroc", "auroc_lo", "auroc_hi", "abstain_control"] if c in v.columns]
        out += [f"## Table S{k}. VitalDB: false alarm (fa) in controls and detection (det) in IOH windows under "
                "three calibrations (simulated N1, simulated worst case, real controls)", "",
                md(v[cols], False), ""]
        k += 1
    # EEG sensitivity
    rows = []
    for lab, name in (("1-45 Hz, 5-15 Hz excluded (main)", "eeg"), ("1-30 Hz, 5-15 Hz excluded", "eeg30hz"),
                      ("1-45 Hz, no exclusion", "eeg_noexcl")):
        for match, suf in (("clock", "A_clock"), ("clock and elapsed time", "B_clock_and_elapsed24h")):
            m = read(V2, f"{name}_matched_{suf}.csv")
            if m is None:
                continue
            m = m[m.parameter.isin(["st_H", "st_chi", "log_tc", "ac1_level"])].copy()
            m.insert(0, "matching", match)
            m.insert(0, "band", lab)
            rows.append(m)
    if rows:
        out += [f"## Table S{k}. CHB-MIT level differences (pre-ictal minus matched interictal, case means; "
                "Wilcoxon signed-rank test)", "", md(pd.concat(rows), False), ""]
        k += 1
    # Siena
    for lab, folder in (("pre-registered analysis, without winsorizing", V1), ("sensitivity analysis, winsorized", V2)):
        sr = read(folder, "siena_replication.csv")
        if sr is not None:
            out += [f"## Table S{k}. Siena replication, {lab}", "", md(sr, False), ""]
            k += 1
    # NGRIP
    ng = read(V2, "ngrip_verdicts.csv")
    if ng is not None:
        ng = ng[ng.method == "MemTip full (adaptive)"]
        ng = ng[ng.n >= 400][["config", "event", "n", "grid_years", "seg", "st_alpha", "st_H", "tc_years",
                               "se_b1_full", "value", "p", "verdict"]].rename(columns={"value": "z"})
        out += [f"## Table S{k}. NGRIP: MemTip on the stadials that met the length criterion (at least 2250 years "
                "after removing the last 50 years before onset), three settings", "",
                md(ng, False), ""]
        k += 1
    pf = read(V1, "propofol_feasibility.csv")
    if pf is not None:
        out += [f"## Table S{k}. Propofol induction in VitalDB: feasibility of a positive control", "", md(pf, False), ""]
        k += 1
    # Robustness analyses (run_robustness.sh)
    ck = read(V2, "clipk_summary.csv")
    if ck is not None and "stat" in ck.columns:
        ck = ck[ck.stat == "memtip"]
        out += [f"## Table S{k}. Winsorizing constant k: MemTip rows of output_v2/clipk_summary.csv "
                "(clip3, clip6; compare clip in output/robtails_summary.csv)", "", md(ck, False), ""]
        k += 1
    for name, title in (
            ("power_ci.csv", "Mean worst-case power, Monte Carlo standard error and paired difference MemTip minus "
                             "each method, thresholds held fixed (power_ci.py)"),
            ("fisher_trend_summary.csv", "Numerical check of Corollary 1: simulated slope estimates against the "
                                         "finite-grid and asymptotic predictions (fisher_trend.py)"),
            ("fisher_trend_theory.csv", "Numerical check of Corollary 1: finite-grid against asymptotic prediction, "
                                        "no simulation (fisher_trend.py)"),
            (os.path.join("power_sensitivity", "paired_recalibration.csv"),
             "Power comparison with thresholds re-estimated in every bootstrap draw, post hoc (power_sensitivity.py)")):
        t = read(V2, name)
        if t is None:
            continue
        # the two parts of the Corollary 1 check share one table number
        label = f"S{k}" + (" (continued)" if name == "fisher_trend_theory.csv" else "")
        out += [f"## Table {label}. {title}", "", md(t, False), ""]
        if name != "fisher_trend_summary.csv":
            k += 1
    # Pre-specified Siena sensitivity analyses (run_siena_sensitivity.sh)
    for name, band in (("siena30hz", "1-30 Hz, 5-15 Hz excluded"), ("siena_noexcl", "1-45 Hz, no exclusion")):
        for suffix, what in (("methods", "trend methods, AUROC"), ("replication", "level differences")):
            t = read(V1, f"{name}_{suffix}.csv")
            if t is not None:
                out += [f"## Table S{k}. Siena, pre-specified sensitivity analysis, band {band}: {what}", "",
                        md(t, False), ""]
    gate = read(V2, "gate_sensitivity.csv")
    if gate is not None:
        out += ["## Table S26. Post hoc sensitivity to the abstention cutoff", "", md(gate, False), ""]
    folds = read(V2, "crossfit_summary.csv")
    if folds is not None:
        out += ["## Table S27. Fivefold calibration check (post hoc)", "", md(folds, False), ""]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- package
def package(dst):
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(HERE):
        if f.endswith((".py", ".sh")) or f in ("README.md", "requirements.txt", "PREREGISTRATION_siena.md", "LICENSE"):
            shutil.copy2(os.path.join(HERE, f), dst)
    vdl = os.path.join(HERE, "..", "download_vitaldb.py")
    if os.path.exists(vdl):
        shutil.copy2(vdl, dst)
    for src, name in ((V2, "output_v2"), (V1, "output")):
        os.makedirs(os.path.join(dst, name), exist_ok=True)
        for f in os.listdir(src):
            p = os.path.join(src, f)
            if os.path.isdir(p) and f == "power_sensitivity" and name == "output_v2":
                shutil.copytree(p, os.path.join(dst, name, f), dirs_exist_ok=True)
                continue
            if not os.path.isfile(p) or f.startswith("."):
                continue
            small = os.path.getsize(p) < 5e6
            if f.endswith((".csv", ".json", ".txt", ".npz")) and (name == "output_v2" or small):
                shutil.copy2(p, os.path.join(dst, name))
            elif f.endswith(".png") and name == "output_v2":
                shutil.copy2(p, os.path.join(dst, name))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "submission")
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    for new, old in FIGURES:
        src = os.path.join(V2, old)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out, "figures", new + ".png"))
        else:
            print("missing figure:", old)
    with open(os.path.join(out, "supplementary_tables.md"), "w") as f:
        f.write(tables())
    pkg = os.path.join(out, "replication_package")
    if os.path.exists(pkg):
        shutil.rmtree(pkg)
    package(pkg)
    zp = os.path.join(out, "replication_package.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(pkg):
            for fn in files:
                if "__pycache__" in root:
                    continue
                p = os.path.join(root, fn)
                z.write(p, os.path.relpath(p, out))
    print("figures:", sorted(os.listdir(os.path.join(out, "figures"))))
    print("supplementary tables:", os.path.join(out, "supplementary_tables.md"))
    print(f"replication package: {zp} ({os.path.getsize(zp) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
