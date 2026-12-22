"""Print key numbers quoted in the manuscript text, read directly from the stored result files.

Usage:
    python manuscript_numbers.py [OUT_V2=output_v2] [OUT_V1=output]

Nothing is refitted or resimulated. Means over scenarios are equal-weight averages of the stored rates.
"""
import os
import sys

import numpy as np
import pandas as pd

V2 = sys.argv[1] if len(sys.argv) > 1 else "output_v2"
V1 = sys.argv[2] if len(sys.argv) > 2 else "output"
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)


def rd(folder, name):
    return pd.read_csv(os.path.join(folder, name))


def head(title):
    print("\n=== " + title)


# 1. In-model simulations
cs = rd(V2, "compare_summary.csv")
cv = rd(V2, "compare_verdicts.csv")
head("In-model: mean worst-case power and mean MemTip abstention over the alternatives at each n")
for n, d in cs.groupby("n"):
    alts = sorted(c for c in d.code.unique() if c.startswith("A"))
    a = d[d.code.isin(alts)]
    pw = a.groupby("stat").alarm_worstcal.mean()
    ab = a[a.stat == "memtip"].abstain.mean()
    print(f"n={n} alts={','.join(alts)}  memtip={pw['memtip']:.4f}  z_lam={pw['z_lam']:.4f}  "
          f"mb={pw['mb_stat']:.4f}  var={pw['tau_var']:.4f}  ac1={pw['tau_ac1']:.4f}  dfa={pw['tau_dfa']:.4f}  "
          f"memtip_abstain={ab:.4f}")
head("In-model: largest N1-calibrated false alarm over the nulls N2-N9, per method and n")
nulls = cs[cs.code.str.startswith("N") & (cs.code != "N1")]
idx = nulls.groupby(["n", "stat"]).alarm_N1cal.idxmax()
print(nulls.loc[idx, ["n", "stat", "code", "alarm_N1cal"]].to_string(index=False))
head("In-model: A4 and A5 rows (worst-case power, N1 power, abstention)")
print(cs[cs.code.isin(["A4", "A5"]) & cs.stat.isin(["memtip", "z_lam", "mb_stat"])]
      [["n", "code", "stat", "alarm_N1cal", "alarm_worstcal", "abstain"]].to_string(index=False))
head("In-model: MemTip 'Memory-driven change' share under N3 and N4")
m = cv[(cv.method.str.startswith("MemTip full")) & cv.code.isin(["N3", "N4"])
       & (cv.verdict == "Memory-driven change")]
print(m[["n", "code", "share"]].to_string(index=False))

# 2. Off-model simulations, version 2 (winsorized) and version 1 (none)
head("Off-model v2, n=3600: worst-case rates")
om = rd(V2, "offmodel_summary.csv")
sel = om[(om.n == 3600) & om.stat.isin(["memtip", "z_lam", "mb_stat"])]
print(sel.pivot_table(index="code", columns="stat", values="alarm_worstcal").round(3).to_string())
ov = rd(V2, "offmodel_verdicts.csv")
mv = ov[(ov.n == 3600) & ov.method.str.startswith("MemTip full") & ov.code.isin(["T4", "O2"])]
print(mv.pivot_table(index="verdict", columns="code", values="share").round(3).to_string())
head("Off-model v1 (no pre-processing), n=3600: MemTip worst-case rates")
o1 = rd(V1, "offmodel_summary.csv")
print(o1[(o1.n == 3600) & (o1.stat == "memtip")][["code", "alarm_worstcal"]].to_string(index=False))

# 3. Real-background benchmark
head("Real background: MemTip alarm counts in the evaluation half (alarm_real x n_eval) and abstention")
ss = rd(V2, "semisynth_summary.csv")
s = ss[ss.stat == "memtip"].copy()
s["count"] = (s.alarm_real * s.n_eval).round().astype(int)
print(s[["arm", "n_eval", "alarm_real", "count", "abstain"]].to_string(index=False))
sr = rd(V2, "semisynth_raw.csv")
b = sr[sr.arm == "base"].st_tc.astype(float)
print(f"base backgrounds: n={b.notna().sum()}  median t_c={b.median():.2f}  "
      f"below 20: {(b < 20).sum()}  below 5: {(b < 5).sum()}")

# 4. VitalDB
head("VitalDB: windows and fitted t_c above the window length (900 samples)")
vr = rd(V2, "vitaldb_compare_raw.csv")
tc = vr.st_tc.astype(float)
print(f"windows={len(vr)}  t_c > 900: {(tc > 900).sum()}")
print("Within 0.01 of upper bound:", (tc.sub(10000).abs() <= .01).sum())
print(rd(V2, "vitaldb_compare_methods.csv")[["method", "auroc", "auroc_lo", "auroc_hi"]].round(3).to_string(index=False))

# 5. EEG
head("CHB-MIT AUROC (v2, 22 participants) and Siena AUROC (pre-registered v1, winsorized v2)")
for folder, name in ((V2, "eeg_person_methods.csv"), (V1, "siena_methods.csv"), (V2, "siena_methods.csv")):
    print(folder, name)
    print(rd(folder, name)[["method", "auroc", "auroc_lo", "auroc_hi", "n_preictal", "n_interictal"]]
          .round(4).to_string(index=False))
ew = rd(V2, "eeg_windows.csv")
print("CHB-MIT case codes:", ", ".join(sorted(ew.case.astype(str).unique())))

# 6. NGRIP
head("NGRIP segments, by configuration: onsets, truncated, kept")
ng = rd(V2, "ngrip_segments.csv")
for cfg, d in ng.groupby("config"):
    tr = d.truncated.astype(str).eq("True")
    kp = d.kept.astype(str).eq("True")
    print(f"{cfg}: onsets={len(d)}  truncated={tr.sum()} (n=0: {(tr & (d.n == 0)).sum()})  kept={kp.sum()}  "
          f"kept events: {', '.join(d[kp].event.astype(str))}")
    print("   truncated with n>0:", d[tr & (d.n > 0)][["event", "onset_age", "start_age", "n"]].to_string(index=False))

# 7. Corollary 1
head("Corollary 1 (fisher_trend)")
print(rd(V2, "fisher_trend_summary.csv").round(3).to_string(index=False))
print(rd(V2, "fisher_trend_theory.csv").round(4).to_string(index=False))

# 8. Recalibrated power comparison (Table S24)
p = os.path.join(V2, "power_sensitivity", "paired_recalibration.csv")
if os.path.exists(p):
    head("Table S24 (power_sensitivity.py)")
    print(pd.read_csv(p).to_string(index=False))

# 9. Pre-specified Siena sensitivity analyses
for name in ("siena30hz", "siena_noexcl"):
    if os.path.exists(os.path.join(V1, name + "_replication.csv")):
        head(f"Siena sensitivity analysis: {name}")
        print(rd(V1, name + "_methods.csv")[["method", "auroc", "auroc_lo", "auroc_hi", "n_preictal", "n_interictal"]]
              .round(4).to_string(index=False))
        r = rd(V1, name + "_replication.csv")
        print(r[r.test.isin(["H1", "H2", "H3"])].round(4).to_string(index=False))

head("Paired counts (Table V) and sensitivity to abstention (Table S26)")
for src in ("paired_map_counts.csv","gate_sensitivity.csv"):
    print(rd(V2,src).to_string(index=False))

head("Post hoc checks (Sections IV.A, V.A and V.B, Table S27)")
for src in ("crossfit_summary.csv", "pressure_auc_sensitivity.csv"):
    print(rd(V2, src).to_string(index=False))
from scipy.stats import binomtest
discordant = rd(V2, "paired_map_counts.csv").iloc[:, 1:].to_numpy()
gained, lost = int(discordant[0, 1]), int(discordant[1, 0])
print("Exact two-sided McNemar p =", binomtest(gained, gained + lost).pvalue)
