"""Positive control: an optically trapped particle whose recovery time is set by the laser power.

Protocol: PROTOCOL_optical_trap.md (commit it before running this script).

Usage:
    python optical_trap_control.py DATA_DIR OUT_DIR [N_WORKERS]
    e.g. python optical_trap_control.py ../optical_trap_data output_v2

Downloads the three .mat files to DATA_DIR if they are missing (about 100 MB). Writes OUT_DIR/trap_raw.csv
(resumable), trap_rates.csv, trap_verdicts.csv and trap_blocks.csv and prints the decision of the protocol.
"""
import os
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.io import loadmat  # noqa: E402
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comparators as cp  # noqa: E402

URL = ("https://raw.githubusercontent.com/softmatterlab/OpticalTweezersTutorial/5954c09/"
       "sec_3_calibration/data/Data_x_positions_Exp_%s.mat")
STEP, SEG, PER_BLOCK = 7, 128, 100
CUTS = {900: (2, 2, 3), 1800: (5, 4, 5), 3600: (9, 9, 10)}
ARMS = {"slowing": ("III", "II", "I"), "speeding": ("I", "II", "III"), "constant 9.2 mW": ("III",) * 3,
        "constant 6.0 mW": ("II",) * 3, "constant 2.3 mW": ("I",) * 3}
METHODS = [m for m in cp.METHODS_ALL if m[0] != "memtip_noise"]


def load(folder):
    os.makedirs(folder, exist_ok=True)
    out = {}
    for e in ("I", "II", "III"):
        p = os.path.join(folder, f"Data_x_positions_Exp_{e}.mat")
        if not os.path.exists(p):
            print("downloading", os.path.basename(p), flush=True)
            urllib.request.urlretrieve(URL % e, p + ".part")
            os.replace(p + ".part", p)
        x = np.asarray(loadmat(p)["x"], float) * 1e9
        out[e] = (x - x.mean(0))[::STEP]
    return out


def records(D, n):
    """(key, arm, block, series); excerpts of one recording are consecutive and never reused within an arm."""
    c = [k * SEG for k in CUTS[n]]
    lens = [c[0], c[1], n - c[0] - c[1]]
    for arm, stages in ARMS.items():
        for r in range(5):
            pos = {e: 0 for e in D}
            for i in range(PER_BLOCK):
                parts = []
                for e, m in zip(stages, lens):
                    parts.append(D[e][pos[e]:pos[e] + m, r])
                    pos[e] += m
                if any(len(q) < m for q, m in zip(parts, lens)):
                    break
                yield f"{arm}|{n}|{r + 1}|{i}", arm, r + 1, np.concatenate(parts)


def work(a):
    key, arm, block, n, x = a
    out = cp.analyze_all(x, SEG)
    out.setdefault("error", "")
    out.update(key=key, arm=arm, block=block, n=n)
    return out


def wilson(k, n):
    z = norm.ppf(0.975)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def main():
    data, out = sys.argv[1], sys.argv[2]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    D = load(data)
    raw = os.path.join(out, "trap_raw.csv")
    done = set(pd.read_csv(raw, usecols=["key"]).key) if os.path.exists(raw) else set()
    todo = [(k, a, b, n, x) for n in CUTS for k, a, b, x in records(D, n) if k not in done]
    print(f"records to analyse: {len(todo)}", flush=True)
    cols = pd.read_csv(raw, nrows=0).columns.tolist() if done else None
    with ProcessPoolExecutor(nw) as ex:
        for i in range(0, len(todo), 200):
            f = pd.DataFrame(list(ex.map(work, todo[i:i + 200], chunksize=4)))
            cols = cols or f.columns.tolist()
            f.reindex(columns=cols).to_csv(raw, mode="a", header=not os.path.exists(raw), index=False)
            print(f"  {min(i + 200, len(todo))}/{len(todo)}", flush=True)
    d = pd.read_csv(raw)
    bad = ~d.ok.astype(str).eq("True")
    print("failed fits (counted as no alarm):", int(bad.sum()))
    T = pd.read_csv(os.path.join(out, "compare_thresholds.csv")).set_index(["n", "stat"])
    rates, blocks, verd = [], [], []
    for n in CUTS:
        for arm in ARMS:
            g = d[(d.n == n) & (d.arm == arm)]
            for stat, name in METHODS:
                s = cp.eff_stat(g, stat)
                for cal in ("thr_N1", "thr_worst"):
                    al = s > T.loc[(n, stat), cal]
                    p, lo, hi = wilson(al.sum(), len(g))
                    ab = float((s == cp.NEG).mean()) if stat == "memtip" else np.nan
                    rates.append(dict(n=n, arm=arm, method=name, stat=stat, calibration=cal[4:], records=len(g),
                                      alarm=p, lo=lo, hi=hi, abstain=ab))
                    if stat == "memtip":
                        for b, q in pd.Series(al, index=g.block.values).groupby(level=0):
                            blocks.append(dict(n=n, arm=arm, calibration=cal[4:], block=b, records=len(q),
                                               alarm=q.mean()))
            v = pd.Series(cp.verdicts_table(g, "memtip", None, T.loc[(n, "z_full_raw"), "thr_N1"],
                                            T.loc[(n, "z_memdrift"), "thr_N1"]))
            for k in cp.VERDICTS:
                verd.append(dict(n=n, arm=arm, verdict=k, share=float((v == k).mean())))
    R, B, V = pd.DataFrame(rates), pd.DataFrame(blocks), pd.DataFrame(verd)
    R.to_csv(os.path.join(out, "trap_rates.csv"), index=False)
    B.to_csv(os.path.join(out, "trap_blocks.csv"), index=False)
    V.to_csv(os.path.join(out, "trap_verdicts.csv"), index=False)
    pd.set_option("display.width", 220)
    for cal in ("N1", "worst"):
        print(f"\nAlarm rates, {cal} thresholds")
        print(R[R.calibration == cal].pivot_table(index=["n", "method"], columns="arm", values="alarm",
                                                  sort=False)[list(ARMS)].round(3).to_string())
    print("\nMemTip verdicts, N1 thresholds")
    print(V.pivot_table(index=["n", "arm"], columns="verdict", values="share", sort=False).round(3).to_string())
    m = R[(R.n == 3600) & (R.stat == "memtip") & (R.calibration == "N1")].set_index("arm")
    b = B[(B.n == 3600) & (B.calibration == "N1")].pivot(index="block", columns="arm", values="alarm")
    v = V[(V.n == 3600) & (V.arm == "slowing")].set_index("verdict").share
    con = [a for a in ARMS if a.startswith("constant")]
    c1 = all(m.lo["slowing"] > m.hi[a] for a in con) and int((b["slowing"] > b[con].max(axis=1)).sum()) >= 4
    c2 = v["Stability-loss warning"] > v["Memory-driven change"]
    k = float((m.alarm[con] * m.records[con]).sum())
    pooled = wilson(k, m.records[con].sum())
    c3 = pooled[2] < 0.10
    print("\nProtocol, n = 3600, N1 thresholds")
    print(m[["records", "alarm", "lo", "hi", "abstain"]].round(3).to_string())
    print("constant arms pooled: %.3f [%.3f, %.3f]" % pooled)
    print("1 detection:", bool(c1), "| 2 attribution:", bool(c2), "| 3 size:", bool(c3))
    print("DECISION:", "passed" if c1 and c2 and c3 else "partly passed" if c1 else "failed")


if __name__ == "__main__":
    main()
