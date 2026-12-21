"""Real-data audit on VitalDB: every method on the 30 min MAP windows, with simulation-calibrated thresholds.

Usage:
    python vitaldb_compare.py WINDOWS_NPZ COHORT_CSV OUT_DIR [N_WORKERS]
    e.g. python vitaldb_compare.py work/windows30.npz work/vitaldb_pilot_cohort.csv output

The windows have n = 900 samples and are analysed with segments of 128, exactly as in the simulations, so the
simulation thresholds apply unchanged:
  sim-N1:    95th percentile under simulated N1 (OUT_DIR/sim_noise_thresholds.csv, n = 900; all nine methods)
  sim-worst: largest 95th percentile over all simulated nulls (OUT_DIR/compare_thresholds.csv, n = 900)
  real:      95th percentile in a random half of the real control windows (seed 2026); rates in the other half.
Reports false alarms in control windows, detection in IOH windows, AUROC (IOH vs held-out controls, 2000
bootstrap draws) and the MemTip verdicts. Writes OUT_DIR/vitaldb_compare_raw.csv (resumable),
_methods.csv and _verdicts.csv.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comparators as cp  # noqa: E402

SEG = 128
SEED = 2026


def work(args):
    key, x = args
    r = cp.analyze_all(x, SEG, noise=True)
    r["key"] = key
    return r


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n; z = norm.ppf(0.975)
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def auroc(pos, neg):
    allv = np.concatenate([pos, neg])
    r = pd.Series(allv).rank().values
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    npz, cohort_csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
    n_workers = int(sys.argv[4]) if len(sys.argv) > 4 else max(1, (os.cpu_count() or 2) - 1)
    coh = pd.read_csv(cohort_csv)
    coh = coh[(coh.window_min == 30) & coh.group.isin(["IOH", "control"])]
    W = np.load(npz)
    coh = coh[coh.caseid.astype(str).isin(W.files)].copy()
    coh["key"] = coh.caseid.astype(str)
    raw_csv = os.path.join(out, "vitaldb_compare_raw.csv")
    done = set(pd.read_csv(raw_csv, usecols=["key"]).key.astype(str)) if os.path.exists(raw_csv) else set()
    todo = [k for k in coh.key if k not in done]
    print(f"windows: {coh.group.value_counts().to_dict()}; to analyse: {len(todo)}", flush=True)
    with ProcessPoolExecutor(n_workers) as ex:
        for i in range(0, len(todo), 50):
            chunk = todo[i:i + 50]
            res = pd.DataFrame(list(ex.map(work, [(k, W[k]) for k in chunk], chunksize=2)))
            res.to_csv(raw_csv, mode="a", header=not os.path.exists(raw_csv), index=False)
            print(f"  {min(i + 50, len(todo))}/{len(todo)}", flush=True)
    r = pd.read_csv(raw_csv)
    r["key"] = r.key.astype(str)
    d = coh.merge(r, on="key")
    d = d[d.ok.astype(str).eq("True")].copy()
    rng = np.random.default_rng(SEED)
    ctl_keys = np.array(sorted(d.loc[d.group == "control", "key"]))
    calib = list(rng.permutation(ctl_keys)[: len(ctl_keys) // 2])
    d["split"] = np.where(d.group == "IOH", "IOH", np.where(d.key.isin(calib), "calib", "test"))

    tn = pd.read_csv(os.path.join(out, "sim_noise_thresholds.csv"))
    tn = tn[tn.n == 900].set_index("stat").thr_N1
    tw = pd.read_csv(os.path.join(out, "compare_thresholds.csv"))
    tw = tw[tw.n == 900].set_index("stat").thr_worst
    ioh, ctl = d[d.group == "IOH"], d[d.group == "control"]
    cal, tst = d[d.split == "calib"], d[d.split == "test"]
    rows = []
    for stat, lab in cp.METHODS_ALL:
        s_i, s_c = cp.eff_stat(ioh, stat), cp.eff_stat(ctl, stat)
        s_cal, s_t = cp.eff_stat(cal, stat), cp.eff_stat(tst, stat)
        row = dict(method=lab, stat=stat, n_ioh=len(ioh), n_control=len(ctl))
        for name, thr, neg in (("simN1", tn.get(stat, np.nan), s_c), ("simworst", tw.get(stat, np.nan), s_c),
                               ("real", float(np.quantile(s_cal, 0.95)), s_t)):
            if not np.isfinite(thr):
                continue
            fa = wilson(int((neg > thr).sum()), len(neg)); de = wilson(int((s_i > thr).sum()), len(s_i))
            row.update({f"fa_{name}": fa[0], f"fa_{name}_lo": fa[1], f"fa_{name}_hi": fa[2],
                        f"det_{name}": de[0], f"det_{name}_lo": de[1], f"det_{name}_hi": de[2]})
        a = auroc(s_i, s_t)
        bs = [auroc(rng.choice(s_i, len(s_i)), rng.choice(s_t, len(s_t))) for _ in range(2000)]
        row.update(auroc=a, auroc_lo=np.quantile(bs, 0.025), auroc_hi=np.quantile(bs, 0.975))
        if stat in ("memtip", "memtip_noise"):
            se = ctl["se_b1_full" if stat == "memtip" else "se_b1_fn"].astype(float)
            row["abstain_control"] = float(((se > 1) | ~np.isfinite(se)).mean())
        rows.append(row)
    m = pd.DataFrame(rows)
    m.to_csv(os.path.join(out, "vitaldb_compare_methods.csv"), index=False)
    vt = []
    for stat, zb, zm in (("memtip", "z_full_raw", "z_memdrift_raw"), ("memtip_noise", "z_fn_raw", "z_memdrift_fn_raw")):
        v = cp.verdicts_table(d, stat, None, tn[zb], tn[zm])
        ct = pd.crosstab(d.group, v, normalize="index")
        ct.insert(0, "method", dict(cp.METHODS_ALL)[stat])
        vt.append(ct.reset_index())
    vt = pd.concat(vt, ignore_index=True)
    vt.to_csv(os.path.join(out, "vitaldb_compare_verdicts.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["method", "fa_simN1", "det_simN1", "fa_simworst", "det_simworst", "fa_real", "det_real", "auroc",
            "auroc_lo", "auroc_hi", "abstain_control"]
    print("\n=== VitalDB: false alarm in controls (fa) and detection in IOH (det) by calibration ===")
    print(m[[c for c in cols if c in m.columns]].round(3).to_string(index=False))
    print("\n=== MemTip verdicts by group (simulation thresholds, n = 900) ===")
    print(vt.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
