"""NGRIP application: MemTip and competitors on the stadials that precede Dansgaard-Oeschger warmings.

Usage:
    python ngrip_analyze.py DATA_DIR OUT_PREFIX [N_WORKERS]

Events: rows of Rasmussen et al. (2014) Table 2 labelled GI-x or GS-x with their GICC05 ages. A warming onset
is a GI row whose next older row is a GS row; its stadial runs from the oldest row of that consecutive run of GS
rows to the onset. Stadials older than the d18O record are cut at the record's end (flagged "truncated").
Series: d18O on the GICC05 time scale, averaged in bins of GRID years (empty bins linearly interpolated),
time running forward, ending 50 years before the onset, linear trend removed. Stadials shorter than
2250 years are left out.
Configurations: main (5-year grid, segments of 64), seg128 (5-year grid, segments of 128),
grid10 (10-year grid, segments of 32).
Test: parametric bootstrap per stadial. B series are simulated from that stadial's stationary fractional fit
(no drift), detrended and analysed like the data; p = (1 + #null >= observed) / (B + 1), one-sided.
Competitors warn at p < 0.05. MemTip full: unidentifiable if se(b1) > 1, otherwise the five-way verdict from the
b1 test and the memory-drift test at p < 0.05.
Writes OUT_PREFIX_events.csv, OUT_PREFIX_segments.csv, OUT_PREFIX_verdicts.csv, OUT_PREFIX_segments_main.npz.
"""
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import detrend  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memtip_core as mc  # noqa: E402
import comparators as cp  # noqa: E402

D18O_FILE = "NGRIP_d18O_and_dust_5cm.xls"
TABLE_FILE = "Rasmussen_et_al_2014_QSR_Table_2.xlsx"
CONFIGS = [("main", 5, 64, 99), ("seg128", 5, 128, 49), ("grid10", 10, 32, 49)]
MIN_YEARS = 2250
GAP_YEARS = 50
STATS = [("tau_var", "Rolling variance"), ("tau_ac1", "Lag-1 autocorrelation"),
         ("tau_dfa", "DFA exponent (Livina-Lenton)"), ("tau_ps", "PS exponent (Prettyman)"),
         ("mb_stat", "Morr-Boers OU red noise"), ("z_lam", "Time-varying OU (lambda only)"),
         ("z_hon", "Time-varying fGn (H only)"), ("z_full", "MemTip full (adaptive)")]
LABEL_RE = re.compile(r"\b(G[IS])-(\d+(?:\.\d+)?[a-e]?)")


def _lower(row):
    return [str(c).strip().lower() for c in row]


def load_d18o(path):
    """Return ages (yr b2k) and d18O from every sheet that has an age and a d18O column (the file splits the
    record into an upper core section, NGRIP-1, and a lower one, NGRIP-2), joined and sorted by age."""
    ages, vals = [], []
    for name, df in pd.read_excel(path, sheet_name=None, header=None).items():
        for i in range(min(40, len(df))):
            cells = _lower(df.iloc[i].values)
            ia = [j for j, c in enumerate(cells) if "age" in c and not any(k in c for k in ("mce", "err", "uncert"))]
            io = [j for j, c in enumerate(cells) if "18" in c]
            if ia and io and ia[0] != io[0]:
                age = pd.to_numeric(df.iloc[i + 1:, ia[0]], errors="coerce")
                val = pd.to_numeric(df.iloc[i + 1:, io[0]], errors="coerce")
                ok = age.notna() & val.notna()
                if ok.sum() < 100:  # a text line (e.g. the Description sheet), not a data header
                    continue
                ages.append(age[ok].values.astype(float)); vals.append(val[ok].values.astype(float))
                print(f"d18O: sheet '{name}', columns '{cells[ia[0]]}' and '{cells[io[0]]}', {int(ok.sum())} samples, "
                      f"ages {ages[-1].min():.0f}-{ages[-1].max():.0f} yr b2k")
                break
    if not ages:
        raise RuntimeError("no sheet with an age column and a d18O column; send output/ngrip_inspect.txt")
    age = np.concatenate(ages); val = np.concatenate(vals)
    order = np.argsort(age)
    return age[order], val[order]


def load_events(path):
    """Return a table of GI/GS rows with GICC05 ages (yr b2k), sorted young to old."""
    for name, df in pd.read_excel(path, sheet_name=None, header=None).items():
        if df.empty:
            continue
        # label column: the column with most GI-x / GS-x matches
        hits = df.apply(lambda col: col.map(lambda s: bool(LABEL_RE.search(str(s)))))
        jl = int(hits.sum().values.argmax())
        mask = hits.iloc[:, jl].values
        if mask.sum() < 5:
            continue
        # age column: among mostly numeric columns on the event rows, the one with the largest median
        # (ages run to tens of thousands of years; depths in metres and MCE values are much smaller)
        best_j, best_med = None, -np.inf
        for j in range(df.shape[1]):
            if j == jl:
                continue
            v = pd.to_numeric(df.iloc[mask, j], errors="coerce")
            if v.notna().mean() >= 0.8 and np.nanmedian(v) > best_med:
                best_j, best_med = j, float(np.nanmedian(v))
        if best_j is None:
            continue
        first = int(np.flatnonzero(mask)[0])
        head = [str(df.iat[i, best_j]) for i in range(max(0, first - 4), first) if pd.notna(df.iat[i, best_j])]
        rows = []
        for i in np.flatnonzero(mask):
            m = LABEL_RE.search(str(df.iat[i, jl]))
            age = pd.to_numeric(df.iat[i, best_j], errors="coerce")
            if m and np.isfinite(age):
                rows.append(dict(kind=m.group(1), label=f"{m.group(1)}-{m.group(2)}", age=float(age),
                                 text=str(df.iat[i, jl])[:40]))
        ev = pd.DataFrame(rows).drop_duplicates("label").sort_values("age").reset_index(drop=True)
        print(f"events: sheet '{name}', label column {jl}, age column {best_j} (header above: {head}), "
              f"{len(ev)} GI/GS rows; first rows:")
        print(ev.head(8).to_string(index=False))
        return ev
    raise RuntimeError("no event table found; send output/ngrip_inspect.txt")


def stadials(ev, age_max):
    """Warming onsets (GI row whose next older row is GS) and their preceding stadials."""
    out = []
    for i in range(len(ev) - 1):
        if ev.kind[i] != "GI" or ev.kind[i + 1] != "GS":
            continue
        j = i + 1
        while j + 1 < len(ev) and ev.kind[j + 1] == "GS":
            j += 1
        start = ev.age[j]
        out.append(dict(event=ev.label[i], onset_age=ev.age[i], start_age=min(start, age_max),
                        truncated=bool(start > age_max), first_stadial_row=ev.label[j]))
    return pd.DataFrame(out)


def segment_series(age, val, a_end, a_start, grid):
    """Bin means on a grid from a_start (old) to a_end (young); returns the series in forward time."""
    edges = np.arange(a_end, a_start + 1e-9, grid)
    if len(edges) < 3:
        return None
    k = (age >= edges[0]) & (age < edges[-1])
    idx = np.floor((age[k] - edges[0]) / grid).astype(int)
    nb = len(edges) - 1
    s = np.bincount(idx, weights=val[k], minlength=nb); c = np.bincount(idx, minlength=nb)
    y = np.full(nb, np.nan); y[c > 0] = s[c > 0] / c[c > 0]
    good = np.isfinite(y)
    if good.sum() < 0.8 * nb:
        return None
    y = np.interp(np.arange(nb), np.flatnonzero(good), y[good])
    return y[::-1]


def run_one(args):
    tag, x, L = args
    r = cp.analyze_all(detrend(np.asarray(x, float)), L)
    r["tag"] = tag
    return r


def analyse_config(cfg, grid, L, B, age, val, st_tab, ex, rng):
    segs, series = [], {}
    for _, s in st_tab.iterrows():
        x = segment_series(age, val, s.onset_age + GAP_YEARS, s.start_age, grid)
        n = 0 if x is None else len(x)
        keep = n * grid >= MIN_YEARS
        segs.append(dict(config=cfg, event=s.event, onset_age=s.onset_age, start_age=s.start_age,
                         truncated=s.truncated, n=n, kept=keep))
        if keep:
            series[s.event] = x
    segs = pd.DataFrame(segs)
    print(f"[{cfg}] stadials kept: {len(series)} of {len(segs)} "
          f"({', '.join(f'{e} n={len(x)}' for e, x in series.items())})", flush=True)
    obs = {r["tag"]: r for r in ex.map(run_one, [(e, x, L) for e, x in series.items()])}
    tasks = []
    for e, x in series.items():
        o = obs[e]
        if not o.get("ok"):
            continue
        path = (lambda a, h, lt, s2: (lambda u: dict(alpha=a, H=h, ltc=lt, ls2=s2)))(
            o["st_alpha"], o["st_H"], np.log(o["st_tc"]), o["st_ls2"])
        mc.UNIT_NORM = bool(o["switched"])
        X = mc.simulate_windows(path, len(x), B, rng)
        mc.UNIT_NORM = False
        tasks += [(f"{e}|{b}", X[b], L) for b in range(B)]
    if not tasks:
        return segs, pd.DataFrame(), series
    nulls = pd.DataFrame(list(ex.map(run_one, tasks, chunksize=2)))
    nulls["event"] = nulls.tag.str.split("|").str[0]
    rows = []
    for e in series:
        o = obs[e]
        nd = nulls[(nulls.event == e) & nulls.ok.astype(str).eq("True")]
        if not o.get("ok") or nd.empty:
            continue
        base = dict(config=cfg, event=e, n=len(series[e]), grid_years=grid, seg=L, B=len(nd),
                    st_alpha=o["st_alpha"], st_H=o["st_H"], tc_years=o["st_tc"] * grid, switched=o["switched"],
                    se_b1_full=o["se_b1_full"])
        pv = {}
        for stat, lab in STATS + [("z_memdrift", "MemTip memory-drift test")]:
            v = float(o[stat]) if np.isfinite(o[stat]) else -np.inf
            nv = nd[stat].astype(float).values
            nv = nv[np.isfinite(nv)]
            pv[stat] = (1 + np.sum(nv >= v)) / (len(nv) + 1)
        for stat, lab in STATS:
            if stat == "z_full":
                se = o["se_b1_full"]
                if not np.isfinite(se) or se > 1:
                    verdict = "Unidentifiable"
                else:
                    b, m = pv["z_full"] < 0.05, pv["z_memdrift"] < 0.05
                    verdict = ("Mixed mechanism" if b and m else "Stability-loss warning" if b
                               else "Memory-driven change" if m else "Stable")
            else:
                verdict = "Stability-loss warning" if pv[stat] < 0.05 else "Stable"
            rows.append(dict(base, method=lab, stat=stat, value=o[stat], p=pv[stat], verdict=verdict))
        rows.append(dict(base, method="MemTip memory-drift test", stat="z_memdrift", value=o["z_memdrift"],
                         p=pv["z_memdrift"], verdict=""))
    return segs, pd.DataFrame(rows), series


def main():
    data, prefix = sys.argv[1], sys.argv[2]
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    age, val = load_d18o(os.path.join(data, D18O_FILE))
    ev = load_events(os.path.join(data, TABLE_FILE))
    ev.to_csv(prefix + "_events.csv", index=False)
    st_tab = stadials(ev, age.max())
    print(f"warming onsets found: {len(st_tab)}: " + ", ".join(st_tab.event))
    rng = np.random.default_rng(2031)
    all_segs, all_rows = [], []
    with ProcessPoolExecutor(n_workers) as ex:
        for cfg, grid, L, B in CONFIGS:
            segs, rows, series = analyse_config(cfg, grid, L, B, age, val, st_tab, ex, rng)
            all_segs.append(segs); all_rows.append(rows)
            if cfg == "main":
                np.savez(prefix + "_segments_main.npz", **{e: x for e, x in series.items()})
            pd.concat(all_segs).to_csv(prefix + "_segments.csv", index=False)
            pd.concat(all_rows).to_csv(prefix + "_verdicts.csv", index=False)
    res = pd.concat(all_rows)
    if res.empty or "config" not in res.columns:
        print("no stadial could be analysed")
        return
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    short = {"Stability-loss warning": "WARN", "Mixed mechanism": "MIXED", "Memory-driven change": "MEMORY",
             "Stable": ".", "Unidentifiable": "ABSTAIN", "": ""}
    for cfg in res.config.unique():
        r = res[(res.config == cfg) & (res.stat != "z_memdrift")]
        tab = r.pivot_table(index="event", columns="method", values="verdict", aggfunc="first", sort=False)
        print(f"\n=== {cfg}: verdicts (p < 0.05 against a parametric bootstrap of each stadial) ===")
        print(tab.replace(short).to_string())
        par = r.drop_duplicates("event")[["event", "n", "st_alpha", "st_H", "tc_years", "switched", "se_b1_full"]]
        print(par.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
