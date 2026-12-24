"""Third trap control: kinds of memory that MemTip does not model, imposed on the measured forcing or relaxation.

Protocol: PROTOCOL_optical_trap_color.md (commit it before running this script).

Usage:
    python optical_trap_color.py DATA_DIR OUT_DIR [N_WORKERS]
    e.g. python optical_trap_color.py ../optical_trap_data output_v2
    python optical_trap_color.py --simulate OUT_DIR   (simulated OU process instead of the recordings)

The force F_t is recovered from the measured positions as in optical_trap_memory.py. n = 3600, constant laser power.
  color 0.25, color 0.5   F passes an AR(1) filter whose correlation time rises from 0 to 0.25 or 0.5 t_c (unit gain)
  order falls, order rises   F is unchanged and drives a relaxation of order alpha from 1 to 0.7 or from 0.7 to 1,
                             with t_c fixed (Gruenwald-Letnikov weights, 1000 lags)
Writes OUT_DIR/trapcolor_raw.csv (resumable), trapcolor_rates.csv and trapcolor_verdicts.csv.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comparators as cp  # noqa: E402
from optical_trap_control import METHODS, SEG, load, wilson  # noqa: E402
from optical_trap_memory import LAGS, PHI, POWERS, drive, simulated  # noqa: E402

N, PER_BLOCK = 3600, 100
ARMS = ("color 0.25", "color 0.5", "order falls", "order rises")


def color(F, tau1):
    """AR(1)-filtered force; correlation time 0 before the record and 0 to tau1 (samples) along it; unit gain."""
    tau = np.r_[np.zeros(len(F) - N), np.linspace(0, tau1, N)]
    rho = np.exp(-1 / np.maximum(tau, 1e-9))
    y, y0 = np.empty(len(F)), F[0]
    for t in range(len(F)):
        y0 = rho[t] * y0 + np.sqrt(1 - rho[t] ** 2) * F[t]
        y[t] = y0
    return y[-N:]


def relax(F, tc, a0, a1):
    """Relaxation of order a0 to a1 with t_c fixed; order 1 gives the measured relaxation up to a constant factor."""
    m = len(F)
    a = np.r_[np.full(m - N, a0), np.linspace(a0, a1, N)]
    k, lam = np.arange(1, LAGS + 1), np.exp(1 / tc) - 1
    x = np.zeros(m + LAGS)
    for t in range(m):
        w = np.cumprod((k - 1 - a[t]) / k)
        x[t + LAGS] = (F[t] - w[::-1] @ x[t:t + LAGS]) / (1 + lam ** a[t])
    return x[-N:]


def work(a):
    key, arm, power, block, x = a
    phi = PHI[POWERS[power][0]]
    tc = -1 / np.log(phi)
    F = x[1:] - phi * x[:-1]
    if arm.startswith("color"):
        y = drive(color(F, float(arm.split()[1]) * tc), np.full(N, phi), x[LAGS])
    else:
        y = relax(F, tc, *((1.0, 0.7) if arm == "order falls" else (0.7, 1.0)))
    out = cp.analyze_all(y, SEG)
    out.setdefault("error", "")
    out.update(key=key, arm=arm, power=power, block=block, n=N)
    return out


def records(D, per_block):
    for arm in ARMS:
        for p, (e, _, _) in POWERS.items():
            for r in range(5):
                for i in range(per_block):
                    a = 1 + i * (N + LAGS)
                    if a + N + LAGS > len(D[e]):
                        break
                    yield f"{arm}|{p}|{r + 1}|{i}", arm, p, r + 1, D[e][a - 1:a + N + LAGS, r].copy()


def main():
    sim, out = sys.argv[1] == "--simulate", sys.argv[2]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    tag = "trapcolor_sim" if sim else "trapcolor"
    D = simulated() if sim else load(sys.argv[1])
    raw = os.path.join(out, tag + "_raw.csv")
    done = set(pd.read_csv(raw, usecols=["key"]).key) if os.path.exists(raw) else set()
    todo = [q for q in records(D, 2 if sim else PER_BLOCK) if q[0] not in done]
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
    rates, verd = [], []
    for arm in ARMS:
        for p in ("all powers", *POWERS):
            g = d[(d.arm == arm) & ((d.power == p) | (p == "all powers"))]
            for stat, lab in METHODS:
                s = cp.eff_stat(g, stat)
                for cal in ("thr_N1", "thr_worst"):
                    q, lo, hi = wilson((s > T.loc[(N, stat), cal]).sum(), len(g))
                    rates.append(dict(arm=arm, power=p, method=lab, stat=stat, calibration=cal[4:], records=len(g),
                                      alarm=q, lo=lo, hi=hi,
                                      abstain=float((s == cp.NEG).mean()) if stat == "memtip" else np.nan))
            v = pd.Series(cp.verdicts_table(g, "memtip", None, T.loc[(N, "z_full_raw"), "thr_N1"],
                                            T.loc[(N, "z_memdrift"), "thr_N1"]))
            verd += [dict(arm=arm, power=p, verdict=k, share=float((v == k).mean())) for k in cp.VERDICTS]
    R, V = pd.DataFrame(rates), pd.DataFrame(verd)
    R.to_csv(os.path.join(out, tag + "_rates.csv"), index=False)
    V.to_csv(os.path.join(out, tag + "_verdicts.csv"), index=False)
    pd.set_option("display.width", 250)
    for cal in ("N1", "worst"):
        print(f"\nAlarm rates, {cal} thresholds, n = {N}" + (" (SIMULATED DATA)" if sim else ""))
        print(R[R.calibration == cal].pivot_table(index=["arm", "power"], columns="stat", values="alarm",
                                                  sort=False).round(3).to_string())
    print("\nMemTip verdicts, N1 thresholds")
    print(V.pivot_table(index=["arm", "power"], columns="verdict", values="share", sort=False).round(3).to_string())
    print("\nProtocol: MemTip alarm rate, N1 thresholds, all powers")
    for r in R[(R.stat == "memtip") & (R.calibration == "N1") & (R.power == "all powers")].itertuples():
        print("  %-12s %.3f [%.3f, %.3f]  %s" % (r.arm, r.alarm, r.lo, r.hi,
              "misled" if r.lo > 0.10 else "not misled" if r.hi < 0.15 else "undecided"))


if __name__ == "__main__":
    main()
