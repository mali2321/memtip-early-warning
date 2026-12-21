"""Boundary-triggered adaptive model: use the extended fit (H <= 1.45) only for windows whose
main fit (H <= 0.98) puts H at its upper bound; otherwise keep the main fit. No refitting.

Usage:
    python adaptive.py sim RAW_CSV OUT_PREFIX
        RAW_CSV from sim_study.py (holds model = main and extended for the same series);
        writes OUT_PREFIX_summary.csv with main, extended and adaptive at N1-calibrated thresholds.
    python adaptive.py vitaldb MAIN_CSV EXTENDED_CSV OUT_CSV
        e.g. work/res30.csv and work/sens30_h145_j1.csv; OUT_CSV can go to analyze_pilot.py.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

H_BOUND = 0.975


def combine(main, ext):
    m = main.set_index("key")
    e = ext.set_index("key").reindex(m.index)
    switch = (m.st_H.astype(float) >= H_BOUND) & e.st_H.notna()
    out = m.copy()
    cols = [c for c in m.columns if c in e.columns]
    out.loc[switch, cols] = e.loc[switch, cols]
    out["adaptive_switched"] = switch
    return out.reset_index(), float(switch.mean())


def main():
    mode = sys.argv[1]
    if mode == "sim":
        import sim_study as ss
        raw = pd.read_csv(sys.argv[2])
        ad, share = combine(raw[raw.model == "main"], raw[raw.model == "extended"])
        ad["model"] = "adaptive"
        ss.MODELS = {"main": None, "extended": None, "adaptive": None}
        summ = ss.summarize(pd.concat([raw, ad], ignore_index=True))
        sw = ad.groupby("scenario").adaptive_switched.mean()
        summ["switched_to_extended"] = [sw.get(s) if m == "adaptive" else None
                                        for m, s in zip(summ.model, summ.scenario)]
        summ.to_csv(sys.argv[3] + "_summary.csv", index=False)
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 30)
        cols = ["scenario", "MemTip basic", "MemTip noise-robust", "MemTip full", "MemTip full abstains",
                "b1_full median", "H median", "t_c median"]
        for model in ("main", "extended", "adaptive"):
            s = summ[summ.model == model]
            extra = ["switched_to_extended"] if model == "adaptive" else []
            print(f"\n=== {model} ===")
            print(s[cols + extra].round(3).to_string(index=False))
        print(f"\nshare of all simulated windows switched: {share:.3f}")
    elif mode == "vitaldb":
        ad, share = combine(pd.read_csv(sys.argv[2]), pd.read_csv(sys.argv[3]))
        ad.to_csv(sys.argv[4], index=False)
        print(f"{len(ad)} windows, switched to the extended fit: {share:.3f} -> {sys.argv[4]}")
    else:
        sys.exit("mode must be sim or vitaldb")


if __name__ == "__main__":
    main()
