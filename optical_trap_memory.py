"""Memory control: the optically trapped particle with the memory of its measured forcing changed.

Protocol: PROTOCOL_optical_trap_memory.md (commit it before running this script).

Usage:
    python optical_trap_memory.py DATA_DIR OUT_DIR [N_WORKERS]
    e.g. python optical_trap_memory.py ../optical_trap_data output_v2
    python optical_trap_memory.py --simulate OUT_DIR   (design check on a simulated OU process, n = 3600 only)

For a sampled trap x_t = phi x_{t-1} + F_t with phi = exp(-1/t_c), the force F_t is recovered from the measured
positions with the t_c of the laser power, passed through a fractional filter whose order d_t changes in time, and
fed back into the same relaxation. With d = 0 the measured record is returned unchanged.
Writes OUT_DIR/trapmem_raw.csv (resumable), trapmem_rates.csv, trapmem_verdicts.csv and trapmem_blocks.csv.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comparators as cp  # noqa: E402
from optical_trap_control import CUTS, METHODS, SEG, STEP, load, wilson  # noqa: E402

LAGS, DMAX, PER_BLOCK = 1000, 0.35, 100
FC = {"I": 116.0, "II": 300.0, "III": 481.0}  # mean corner frequencies (Hz) stated in the first protocol
PHI = {e: float(np.exp(-2 * np.pi * f * STEP * 1e-5)) for e, f in FC.items()}
POWERS = {"9.2 mW": ("III",) * 3, "6.0 mW": ("II",) * 3, "2.3 mW": ("I",) * 3}
FALL = ("III", "II", "I")
# arm: (recordings of the three stages, order of the filter at the start and at the end)
ARMS = {}
for _p, _s in POWERS.items():
    ARMS["unchanged " + _p] = (_s, 0.0, 0.0)
    ARMS["memory " + _p] = (_s, 0.0, DMAX)
ARMS["slowing"] = (FALL, 0.0, 0.0)
ARMS["slowing, memory rises"] = (FALL, 0.0, DMAX)
ARMS["slowing, memory falls"] = (FALL, DMAX, 0.0)


@lru_cache(maxsize=None)
def weights(n, d0, d1):
    d = np.linspace(d0, d1, n)
    k = np.arange(1, LAGS + 1)
    w = np.ones((n, LAGS + 1))
    w[:, 1:] = np.cumprod((k - 1 + d[:, None]) / k, axis=1)
    return w / np.sqrt((w ** 2).sum(1, keepdims=True))


def recolour(F, n, d0, d1):
    """Last n values of the force F after fractional integration of order d_t (d0 to d1), at unit gain in variance."""
    if d0 == 0 and d1 == 0:
        return F[-n:].copy()
    past = np.lib.stride_tricks.sliding_window_view(F, LAGS + 1)[-n:, ::-1]
    return (weights(n, d0, d1) * past).sum(1)


def drive(F, phi, x0):
    x = np.empty(len(F))
    for t in range(len(F)):
        x0 = phi[t] * x0 + F[t]
        x[t] = x0
    return x


def records(D, n, per_block=PER_BLOCK):
    """(key, arm, block, series). Arms that share the same stages use the same excerpts, so they are paired."""
    c = [k * SEG for k in CUTS[n]]
    lens = [c[0], c[1], n - c[0] - c[1]]
    for arm, (stages, d0, d1) in ARMS.items():
        phi = np.repeat([PHI[e] for e in stages], lens)
        for r in range(5):
            pos = {e: 1 for e in D}
            for i in range(per_block):
                F, x0 = [], None
                for s, (e, m) in enumerate(zip(stages, lens)):
                    a, b = pos[e], pos[e] + m + (LAGS if s == 0 else 0)
                    if b > len(D[e]):
                        F = None
                        break
                    x = D[e][a - 1:b, r]
                    F.append(x[1:] - PHI[e] * x[:-1])
                    if s == 0:
                        x0 = x[LAGS]
                    pos[e] = b
                if F is None:
                    break
                yield f"{arm}|{n}|{r + 1}|{i}", arm, r + 1, drive(recolour(np.concatenate(F), n, d0, d1), phi, x0)


def work(a):
    key, arm, block, n, x = a
    out = cp.analyze_all(x, SEG)
    out.setdefault("error", "")
    out.update(key=key, arm=arm, block=block, n=n)
    return out


def simulated():
    rng = np.random.default_rng(7)
    D = {}
    for e, p in PHI.items():
        m = 5 * (3600 + LAGS) * 2 + 10
        x = np.empty((m, 5))
        x[0] = rng.normal(size=5) / np.sqrt(1 - p * p)
        for t in range(1, m):
            x[t] = p * x[t - 1] + rng.normal(size=5)
        D[e] = x
    return D


def main():
    sim = sys.argv[1] == "--simulate"
    out = sys.argv[2]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    D = simulated() if sim else load(sys.argv[1])
    tag = "trapmem_sim" if sim else "trapmem"
    lengths, pb = ((3600,), 10) if sim else (tuple(CUTS), PER_BLOCK)
    raw = os.path.join(out, tag + "_raw.csv")
    done = set(pd.read_csv(raw, usecols=["key"]).key) if os.path.exists(raw) else set()
    todo = [(k, a, b, n, x) for n in lengths for k, a, b, x in records(D, n, pb) if k not in done]
    print(f"records to analyse: {len(todo)}", flush=True)
    cols = pd.read_csv(raw, nrows=0).columns.tolist() if done else None
    with ProcessPoolExecutor(nw) as ex:
        for i in range(0, len(todo), 200):
            f = pd.DataFrame(list(ex.map(work, todo[i:i + 200], chunksize=4)))
            cols = cols or f.columns.tolist()
            f.reindex(columns=cols).to_csv(raw, mode="a", header=not os.path.exists(raw), index=False)
            print(f"  {min(i + 200, len(todo))}/{len(todo)}", flush=True)
    d = pd.read_csv(raw)
    print("failed fits (counted as no alarm):", int((~d.ok.astype(str).eq("True")).sum()))
    T = pd.read_csv(os.path.join(out, "compare_thresholds.csv")).set_index(["n", "stat"])
    pool = {"unchanged, all powers": ["unchanged " + p for p in POWERS],
            "memory, all powers": ["memory " + p for p in POWERS]}
    groups = {**{a: [a] for a in ARMS}, **pool}
    rates, verd, blocks = [], [], []
    for n in lengths:
        for name, arms in groups.items():
            g = d[(d.n == n) & d.arm.isin(arms)]
            for stat, lab in METHODS:
                s = cp.eff_stat(g, stat)
                for cal in ("thr_N1", "thr_worst"):
                    al = s > T.loc[(n, stat), cal]
                    p, lo, hi = wilson(al.sum(), len(g))
                    rates.append(dict(n=n, arm=name, method=lab, stat=stat, calibration=cal[4:], records=len(g),
                                      alarm=p, lo=lo, hi=hi,
                                      abstain=float((s == cp.NEG).mean()) if stat == "memtip" else np.nan))
                    if stat == "memtip":
                        for b, q in pd.Series(al, index=g.block.values).groupby(level=0):
                            blocks.append(dict(n=n, arm=name, calibration=cal[4:], block=b, records=len(q),
                                               alarm=q.mean()))
            v = pd.Series(cp.verdicts_table(g, "memtip", None, T.loc[(n, "z_full_raw"), "thr_N1"],
                                            T.loc[(n, "z_memdrift"), "thr_N1"]))
            verd += [dict(n=n, arm=name, verdict=k, share=float((v == k).mean())) for k in cp.VERDICTS]
    R, V, B = pd.DataFrame(rates), pd.DataFrame(verd), pd.DataFrame(blocks)
    for f, k in ((R, "rates"), (V, "verdicts"), (B, "blocks")):
        f.to_csv(os.path.join(out, f"{tag}_{k}.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for cal in ("N1", "worst"):
        print(f"\nAlarm rates, {cal} thresholds")
        print(R[R.calibration == cal].pivot_table(index=["n", "arm"], columns="stat", values="alarm",
                                                  sort=False).round(3).to_string())
    print("\nMemTip verdicts, N1 thresholds")
    print(V.pivot_table(index=["n", "arm"], columns="verdict", values="share", sort=False).round(3).to_string())
    r = R[(R.n == 3600) & (R.calibration == "N1")].set_index(["arm", "stat"])
    v = V[V.n == 3600].set_index(["arm", "verdict"]).share
    mem, w, m = "memory, all powers", "Stability-loss warning", "Memory-driven change"
    others = [s for s in ("tau_var", "tau_ac1", "mb_stat", "z_lam") if r.alarm[mem, s] > 0.5]
    c0 = len(others) >= 2
    c1 = r.hi[mem, "memtip"] < 0.15
    size = {a: int(r.records[a, "memtip"]) for a in (mem, "slowing")}
    ci = {(a, k): wilson(round(v[a, k] * size[a]), size[a]) for a in size for k in (w, m)}
    c2 = ci[mem, m][1] > ci[mem, w][2] and ci["slowing", w][1] > ci["slowing", m][2]
    print("\nProtocol, n = 3600, N1 thresholds")
    print("MemTip alarm, memory changed: %.3f [%.3f, %.3f]" % tuple(r.loc[(mem, "memtip"), ["alarm", "lo", "hi"]]))
    for a, lab in ((mem, "memory changed"), ("slowing", "trap softened")):
        print("verdicts, %s: memory-driven %.3f [%.3f, %.3f], warning %.3f [%.3f, %.3f]"
              % ((lab,) + ci[a, m] + ci[a, w]))
    print("simpler methods with more than 50% alarms when memory changed:", ", ".join(others) or "none")
    print("0 informative:", bool(c0), "| 1 not misled:", bool(c1), "| 2 attribution:", bool(c2))
    print("DECISION:", "not informative" if not c0 else "passed" if c1 and c2 else "partly passed" if c1 or c2
          else "failed", "(SIMULATED DATA, not a result)" if sim else "")


if __name__ == "__main__":
    main()
