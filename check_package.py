"""Smoke test of the replication package: imports every module and runs every method on two short series.

Usage:
    python check_package.py

Takes about a minute. It does not reproduce the paper (see README.md); it checks that the code runs in the
current environment and that the result tables of the paper are present.
"""
import importlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MODULES = ["memtip_core", "comparators", "sim_compare", "sim_noise", "sim_offmodel", "sim_robust_tails",
           "sim_robustness", "vitaldb_compare", "vitaldb_abstention", "semisynth", "eeg_build", "eeg_analyze",
           "eeg_compare", "eeg_clock_match", "siena_build", "siena_match", "ngrip_analyze", "fisher_trend", "power_ci",
           "power_sensitivity", "prepare_submission", "gate_sensitivity", "validation_checks"]
TABLES = ["compare_summary.csv", "compare_thresholds.csv", "offmodel_summary.csv", "sim_noise_thresholds.csv",
          "vitaldb_compare_methods.csv", "semisynth_summary.csv", "eeg_methods.csv", "siena_methods.csv",
          "ngrip_verdicts.csv", "power_ci.csv", "fisher_trend_summary.csv", "clipk_summary.csv",
          "paired_map_counts.csv", "eeg_person_methods.csv", "gate_sensitivity.csv",
          "crossfit_cells.csv", "crossfit_summary.csv", "pressure_auc_sensitivity.csv",
          "power_sensitivity/paired_recalibration.csv"]
TABLES_V1 = ["compare_summary.csv", "offmodel_summary.csv", "robtails_summary.csv", "siena_methods.csv",
             "siena_replication.csv", "siena30hz_replication.csv", "siena_noexcl_replication.csv",
             "propofol_feasibility.csv"]


def main():
    failed = []
    for m in MODULES:
        try:
            importlib.import_module(m)
            print(f"import {m}: ok")
        except Exception as e:  # report and continue
            failed.append(m)
            print(f"import {m}: FAILED ({e!r})")
    import comparators as cp
    import memtip_core as mc
    import sim_compare as sc
    import sim_offmodel as so
    rng = np.random.default_rng(1)
    t0 = time.time()
    _, _, path, unit, _ = sc.SCEN["A1"]
    mc.UNIT_NORM = unit
    x_in = mc.simulate_windows(path, 900, 1, rng)[0]
    mc.UNIT_NORM = False
    x_off = so.SCEN["T1"][2](1, 900, rng)[0][0]
    for name, x in (("A1 (fractional OU, tipping)", x_in), ("T1 (saddle-node, off-model)", x_off)):
        r = cp.analyze_all(x, 128)
        ok = str(r.get("ok")) == "True"
        if not ok:
            failed.append(name)
        print(f"{name}: ok={ok}, MemTip z={r.get('z_full', float('nan')):.2f}, "
              f"se(b1)={r.get('se_b1_full', float('nan')):.2f}, lambda-only z={r.get('z_lam', float('nan')):.2f}")
    print(f"methods ran in {time.time() - t0:.0f} s")
    for folder, names in (("output_v2", TABLES), ("output", TABLES_V1)):
        for t in names:
            present = os.path.exists(os.path.join(HERE, folder, t))
            if not present:
                failed.append(f"{folder}/{t}")
            print(f"{folder}/{t}: {'present' if present else 'MISSING'}")
    print("PACKAGE CHECK PASSED" if not failed else f"PACKAGE CHECK FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
