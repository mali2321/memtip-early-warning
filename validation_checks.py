"""Post hoc checks for Secs. IV.A, V.A and V.B. No signal fits.
Run python validation_checks.py to reproduce Table S27 and the paired test.
Pass work/vitaldb_pilot_cohort.csv to also verify the two VitalDB AUROCs
after building the cohort. Only aggregate results are written.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata
from power_sensitivity import scores, STATS

V = Path(__file__).resolve().parent / "output_v2"


def crossfit():
    # Independent simulation replicates within each scenario. Assign by
    # replicate number, so that permutations of the stored rows have no effect.
    raw = pd.read_csv(V / "compare_raw.csv")
    assert raw.key.is_unique and len(raw) == 22000
    raw["rep"] = raw.key.str.split("|", regex=False).str[-1].astype(int)
    cells = []
    for n, frame in raw.groupby("n"):
        data = {}
        for code, g in frame.groupby("code"):
            g = g.sort_values("rep")
            np.testing.assert_array_equal(g.rep.to_numpy(), np.arange(500))
            data[code] = scores(g)
        nulls = sorted(c for c in data if c.startswith("N"))
        alts = sorted(c for c in data if c.startswith("A"))
        assert len(nulls) + len(alts) == len(data)
        counts = {c: np.zeros(len(STATS), dtype=int) for c in data}
        for fold in range(5):
            test = np.arange(500) % 5 == fold
            q = np.max([np.quantile(data[c][~test], 0.95, axis=0, method="linear")
                        for c in nulls], axis=0)
            assert np.all(q > -1e9)
            for c, x in data.items():
                counts[c] += (x[test] > q).sum(axis=0)
        for c, v in counts.items():
            cells.extend((n, c, method, int(k), int(k) / 500)
                         for method, k in zip(STATS, v))
    cells = pd.DataFrame(cells, columns=["n", "code", "stat", "alarms", "rate"])
    assert len(cells) == 352
    cells.to_csv(V / "crossfit_cells.csv", index=False)
    rows = []
    for (n, method), g in cells.groupby(["n", "stat"], sort=False):
        fa = g[g.code.str.startswith("N")]
        power = g[g.code.str.startswith("A")].rate.mean()
        worst = fa.loc[fa.rate.idxmax()]
        rows.append((n, method, worst.code, worst.rate, power))
    summary = pd.DataFrame(rows, columns=["n", "stat", "worst_null", "max_fa", "power"])
    summary.to_csv(V / "crossfit_summary.csv", index=False, float_format="%.6f")
    print(summary.to_string(index=False))


def paired():
    tab = pd.read_csv(V / "paired_map_counts.csv", index_col=0).to_numpy()
    assert tab.shape == (2, 2) and tab.sum() == 250
    gain, loss = int(tab[0, 1]), int(tab[1, 0])
    p = binomtest(gain, gain + loss, p=0.5, alternative="two-sided").pvalue
    print(f"Paired alarms: +{gain}, -{loss}, exact two-sided McNemar p={p:.8f}")


def pressure(path):
    cohort = pd.read_csv(path)
    cohort = cohort[(cohort.window_min == 30) & cohort.group.isin(["IOH", "control"])]
    raw = pd.read_csv(V / "vitaldb_compare_raw.csv")
    d = cohort.merge(raw, left_on="caseid", right_on="key", validate="one_to_one")
    d = d[d.ok.astype(str).eq("True")]
    controls = sorted(d.loc[d.group == "control", "key"].astype(str))
    calib = np.random.default_rng(2026).permutation(controls)[:len(controls)//2]
    d = d[~d.key.astype(str).isin(calib)]
    pos = (d.group == "IOH").to_numpy()
    n, m = int(pos.sum()), int((~pos).sum())
    assert (n, m) == (329, 379) and np.isfinite(d.z_full).all()

    def auc(x):
        return (rankdata(x)[pos].sum() - n * (n + 1) / 2) / (n * m)

    main = auc(scores(d)[:, STATS.index("memtip")])
    ref = pd.read_csv(V / "vitaldb_compare_methods.csv").set_index("stat")
    np.testing.assert_allclose(main, ref.at["memtip", "auroc"])
    result = pd.DataFrame([[n, m, main, auc(d.z_full)]],
                          columns=["ioh", "controls", "auroc_main", "auroc_raw"])
    result.to_csv(V / "pressure_auc_sensitivity.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    crossfit()
    paired()
    if len(sys.argv) > 1:
        pressure(Path(sys.argv[1]))
