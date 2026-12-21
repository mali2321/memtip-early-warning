"""Abstention of MemTip full by tertile of fitted T / t_c in the VitalDB audit windows (input of Fig. 4).

Usage:
    python vitaldb_abstention.py RAW_CSV COHORT_CSV OUT_CSV
    e.g. python vitaldb_abstention.py output_v2/vitaldb_compare_raw.csv work/vitaldb_pilot_cohort.csv \
         output_v2/adaptive30_abstention_by_T_over_tc.csv

Uses the windows analysed by vitaldb_compare.py (n = 900, all IOH and control windows). MemTip abstains when
se(b1) > 1 or is not finite. T / t_c = 900 / fitted stationary t_c. Same table format as analyze_pilot.py.
"""
import sys

import numpy as np
import pandas as pd

T = 900


def main():
    raw_csv, cohort_csv, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    coh = pd.read_csv(cohort_csv)
    coh = coh[(coh.window_min == 30) & coh.group.isin(["IOH", "control"])].copy()
    coh["key"] = coh.caseid.astype(str)
    r = pd.read_csv(raw_csv)
    r["key"] = r.key.astype(str)
    d = coh[["key", "group"]].merge(r, on="key")
    d = d[d.ok.astype(str).eq("True")].copy()
    se = d.se_b1_full.astype(float)
    d["verdict"] = np.where((se > 1) | ~np.isfinite(se), "Unidentifiable", "Identified")
    d["st_T_over_tc"] = T / d.st_tc.astype(float)
    d["T_over_tc_tertile"] = pd.qcut(d.st_T_over_tc, 3, labels=["low", "middle", "high"])
    ab = d.groupby("T_over_tc_tertile", observed=True).agg(
        n=("verdict", "size"),
        T_over_tc_median=("st_T_over_tc", "median"),
        abstention=("verdict", lambda s: (s == "Unidentifiable").mean()))
    ab.to_csv(out_csv)
    print(ab.round(3).to_string())


if __name__ == "__main__":
    main()
