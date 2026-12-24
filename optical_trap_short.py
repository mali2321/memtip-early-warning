"""Short-record control: trap recordings cut into pieces about as long as the recovery time.

Protocol: PROTOCOL_optical_trap_short.md (commit it before running this script).

Usage:
    python optical_trap_short.py DATA_DIR OUT_DIR
    e.g. python optical_trap_short.py ../optical_trap_data output_v2
    python optical_trap_short.py --simulate OUT_DIR   (simulated OU process instead of the recordings)

Writes trapshort_groups.csv, trapshort_spread.csv and trapshort_pooled.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import short_records as sr  # noqa: E402

DT, GROUPS = 1e-5, 40  # sampling interval (s); groups per recording
POWER = {"2.3 mW": ("I", 116.0, 128), "6.0 mW": ("II", 300.0, 64), "9.2 mW": ("III", 481.0, 32)}


def load(folder, e):
    if folder is None:
        fc = {v[0]: v[1] for v in POWER.values()}[e]
        phi, rng = np.exp(-2 * np.pi * fc * DT), np.random.default_rng(int(1e3 * fc))
        from scipy.signal import lfilter
        return lfilter([1], [1, -phi], rng.standard_normal((1_020_000, 5)), axis=0)[20_000:]
    return np.asarray(loadmat(os.path.join(folder, f"Data_x_positions_Exp_{e}.mat"))["x"], float) * 1e9


def main():
    sim, out = sys.argv[1] == "--simulate", sys.argv[2]
    tag = "trapshort_sim" if sim else "trapshort"
    G, P = [], []
    for p, (e, fc, n) in POWER.items():
        x, ltc = load(None if sim else sys.argv[1], e), np.log(1 / (2 * np.pi * fc * DT))
        tot = []
        for r in range(x.shape[1]):
            m = len(x) // n
            d = np.diff(x[:m * n, r].reshape(m, n), 2, axis=1)
            S = d.T @ d / m
            C = sr.cov(n, [ltc, 0.0, 0.5, 1.0], False)[0]
            th = np.array([ltc, np.log(np.trace(np.linalg.solve(C, S)) / (n - 2)), 0.5, 1.0])
            tot.append((S, th))
            for g in range(GROUPS):
                q = d[g::GROUPS]
                for k, f in sr.MODELS.items():
                    G.append(dict(power=p, recording=r + 1, group=g + 1, n=n, tc_over_T=np.exp(ltc) / n, records=len(q),
                                  model=k, error=sr.one_step(q.T @ q / len(q), n, th, f), se=sr.se(n, th, f) / len(q) ** 0.5))
        s0 = np.mean([t[1][1] for t in tot])
        S = np.mean([s / np.exp(t[1] - s0) for s, t in tot], axis=0)  # recordings brought to one noise level
        for k, f in sr.MODELS.items():
            t, ok = sr.fit(S, n, [ltc, s0, 0.5, 1.0], f)
            P.append(dict(power=p, n=n, records=5 * m, model=k, tc_calibration=np.exp(ltc), tc_fit=np.exp(t[0]),
                          log_error=t[0] - ltc, se=sr.se(n, [ltc, s0, 0.5, 1.0], f) / (5 * m) ** 0.5, H=t[2], alpha=t[3],
                          converged=ok))
    G = pd.DataFrame(G)
    G["dev"] = G.error - G.groupby(["power", "recording", "model"]).error.transform("mean")
    R = []
    rng = np.random.default_rng(3)
    dof = GROUPS / (GROUPS - 1)
    for p in (*POWER, "all powers"):
        g = G if p == "all powers" else G[G.power == p]
        w = (g.dev / g.se).to_numpy().reshape(-1, GROUPS, len(sr.MODELS))  # recordings x groups x models
        price = np.array([g[g.model == k].se.mean() for k in sr.MODELS])
        v = (w ** 2).mean(1) * dof
        b = np.array([v[rng.integers(0, len(v), len(v))].mean(0) for _ in range(4000)]) if p == "all powers" else None
        for i, k in enumerate(sr.MODELS):
            c = 1.96 * np.sqrt(0.5 / (len(v) * (GROUPS - 1)))
            o = np.sqrt(v.mean(0)[i])
            R.append(dict(power=p, model=k, spread_over_prediction=o, lo=o * (1 - c), hi=o * (1 + c),
                          boot_lo=np.nan if b is None else np.sqrt(np.percentile(b[:, i], 2.5)),
                          boot_hi=np.nan if b is None else np.sqrt(np.percentile(b[:, i], 97.5)),
                          price_predicted=np.nan if p == "all powers" else price[i] / price[0],
                          price_observed=np.nan if p == "all powers" else price[i] / price[0] * o / np.sqrt(v.mean(0)[0])))
    R, P = pd.DataFrame(R), pd.DataFrame(P)
    for f, k in ((G, "groups"), (R, "spread"), (P, "pooled")):
        f.to_csv(os.path.join(out, f"{tag}_{k}.csv"), index=False, float_format="%.6g")
    pd.set_option("display.width", 220)
    print("Spread of the estimates of log t_c between groups of short records" + (" (SIMULATED DATA)" if sim else ""))
    print(R.round(3).to_string(index=False))
    print("\nAll records of one power together, against the calibration")
    print(P.round(3).to_string(index=False))
    a = R[R.power == "all powers"].set_index("model")
    c1 = bool(((a.spread_over_prediction > 0.8) & (a.spread_over_prediction < 1.25)).all())
    b = R[R.power != "all powers"].pivot(index="power", columns="model", values="price_observed")
    c2 = bool((b["H unknown"] < 2).all() and (b["alpha,H unknown"] > 2.5).all())
    print("\n1 spread as predicted:", c1, "| 2 order of the prices:", c2)
    print("DECISION:", "passed" if c1 and c2 else "partly passed" if c1 or c2 else "failed",
          "(SIMULATED DATA, not a result)" if sim else "")


if __name__ == "__main__":
    main()
