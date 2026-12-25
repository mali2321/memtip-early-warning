"""Four checks on stored results; no new series are simulated and no recording is analysed again.

    python robustness_checks.py [output_v2]

A  abstention: MemTip's rates among decided records, and the comparison repeated with MemTip's abstention imposed on
   every competitor (thresholds recomputed with the same rule).
B  optical trap: 95% intervals that treat the source recordings as clusters (t interval on the cluster-robust error).
C  how typical the pair of Fig. 3 is.
D  independence of segments: standard error of b1 in the linearized Whittle fit when the covariance between the
   periodograms of different segments is included, relative to independent segments.
Made after all main results were known. Writes check_abstention.csv, check_clusters.csv, check_segments.csv."""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import t as student
import comparators as cp
import memtip_core as mc

OUT = sys.argv[1] if len(sys.argv) > 1 else "output_v2"
M = [m for m in cp.METHODS_ALL if m[0] != "memtip_noise"]
rd = lambda f: pd.read_csv(os.path.join(OUT, f))


def abstention():
    d = rd("compare_raw.csv")
    rows = []
    for n, g in d.groupby("n"):
        se = g.se_b1_full.astype(float).values
        dec = np.isfinite(se) & (se <= 1)
        nulls = sorted(c for c in g.code.unique() if c[0] == "N")
        alts = sorted(c for c in g.code.unique() if c[0] == "A")
        code = g.code.values
        for stat, name in M:
            s0 = cp.eff_stat(g, stat)
            for rule in ("own rule", "MemTip abstention imposed"):
                s = s0 if rule == "own rule" else np.where(dec, s0, cp.NEG)
                q = {c: np.quantile(s[code == c], .95) for c in nulls}
                t1, tw = q["N1"], max(q.values())
                fa = {c: np.mean(s[code == c] > t1) for c in nulls if c != "N1"}
                w = max(fa, key=fa.get)
                dfa = {c: np.mean(s[(code == c) & dec] > t1) for c in nulls if c != "N1" and (dec & (code == c)).sum() >= 50}
                dw = max(dfa, key=dfa.get)
                rows.append(dict(n=n, method=name, rule=rule, worst_false_alarm_N1=fa[w], worst_null=w,
                                 mean_power_WC=np.mean([np.mean(s[code == c] > tw) for c in alts]),
                                 worst_false_alarm_N1_decided=dfa[dw], worst_null_decided=dw,
                                 mean_power_WC_decided=np.mean([np.mean(s[(code == c) & dec] > tw) for c in alts
                                                                if (dec & (code == c)).sum() >= 50])))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "check_abstention.csv"), index=False)
    print("A. abstention\n", r.round(3).to_string(index=False))


def cluster_ci(a, cl):
    g = pd.DataFrame(dict(a=a, c=cl)).groupby("c").a
    p, n, G = np.mean(a), len(a), g.ngroups
    e = g.sum() - p * g.size()
    h = student.ppf(.975, G - 1) * np.sqrt(G / (G - 1) * (e ** 2).sum()) / n
    return p, max(0, p - h), min(1, p + h), G


def clusters():
    th = rd("compare_thresholds.csv")
    th = th[th.n == 3600].set_index("stat")
    rows = []
    a, b, c = rd("trap_raw.csv"), rd("trapmem_raw.csv"), rd("trapcolor_raw.csv")
    print("\narms:", sorted(a.arm.unique()), sorted(b.arm.unique()), sorted(c.arm.unique()))
    for k, d in (("first", a), ("second", b), ("third", c)):
        d = d[d.n == 3600].copy()
        if "power" not in d:
            d["power"] = d.arm.str.extract(r"([\d.]+ mW)$")[0].fillna("")
            d["arm"] = d.arm.str.replace(r"\s*[\d.]+ mW$", "", regex=True)
        for arm, g in d.groupby("arm"):
            for stat, name in M:
                s = cp.eff_stat(g, stat)
                for cal in ("thr_N1", "thr_worst"):
                    p, lo, hi, G = cluster_ci((s > th.loc[stat, cal]).astype(float), g.power + "|" + g.block.astype(str))
                    rows.append(dict(control=k, arm=arm, method=name, calibration=cal[4:], records=len(g), clusters=G,
                                     alarm=p, lo=lo, hi=hi))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "check_clusters.csv"), index=False)
    print("B. clusters\n", r[r.method.str.startswith("MemTip") | r.method.str.contains("Morr|lambda")].round(3).to_string(index=False))


def typical():
    d = rd("compare_raw.csv")
    d = d[d.n == 3600]
    tb, tm = cp.verdict_thresholds(d[d.code == "N1"])
    v = {c: cp.memtip_verdict(g.z_full, g.se_b1_full, g.z_memdrift, tb, tm) for c, g in d[d.code.isin(["N3", "A1"])].groupby("code")}
    print("\nC. verdict shares at n = 3600")
    for c in v:
        print(c, pd.Series(v[c]).value_counts(normalize=True).round(3).to_dict())
    print("memory-driven on N3 times warning on A1: %.3f" % (np.mean(v["N3"] == "Memory-driven change") * np.mean(v["A1"] == "Stability-loss warning")))


def segments(L=128, K=28, h=1e-4):
    w = 2 * np.pi * np.arange(1, L // 2) / L
    tap = np.hanning(L)
    u = (np.arange(K) + .5) / K - .5
    E = np.exp(-1j * np.outer(w, np.arange(L)))
    C = np.eye(L) - 1.0 / L                         # segment mean removed, as in the code
    B = E * tap[None] @ C
    N = 2 ** 19
    wm = np.pi * (np.arange(N) + .5) / N
    rows = []
    for al, H in ((1., .5), (1., .7), (1., .9), (.8, .7), (.8, .9)):
        for r in (.04, .1, 1., 10.):
            lt = np.log(r * L)
            f = np.concatenate([mc.f_frac(q, al, np.array([H]), lt, 0.)[0] for q in np.array_split(wm, 64)])
            # autocovariance at lags 0..K L from the midpoint rule: r(k) = 2 sum f cos(k w) dw
            F = np.fft.fft(np.r_[f, f[::-1]] * np.pi / N)
            k = np.arange(K * L + 1)
            ac = np.real(F[k] * np.exp(-1j * np.pi * k / (2 * N)))
            sp = lambda a, hh, l: np.log(mc.f_frac(w, a, np.array([hh]), l, 0.)[0])
            g = (sp(al, H, lt + h) - sp(al, H, lt - h)) / (2 * h)
            sH = (sp(al, H + h, lt) - sp(al, H - h, lt)) / (2 * h)
            sa = (sp(al, H, lt) - sp(al - h, H, lt)) / h
            o = np.ones(len(w))
            X = np.stack([np.r_[g * v, g, o, o * v, sH, sH * v, sa] for v in u]).reshape(K, 7, -1)
            X = X.transpose(0, 2, 1)
            A = np.einsum("kia,kib->ab", X, X)
            d = np.sqrt(np.diag(A))
            infl = np.linalg.solve(A / np.outer(d, d), np.eye(7)[0]) / d[0] / d   # row of A^-1 for b1
            y = X @ infl                                                         # weight of each ordinate, K x m
            S = []
            i, j = np.arange(L)[:, None], np.arange(L)[None]
            for q in range(K):
                R = ac[np.abs(q * L + j - i)]
                D1, D2 = B @ R @ B.conj().T, B @ R @ B.T
                S.append(np.abs(D1) ** 2 + np.abs(D2) ** 2)
            p = np.sqrt(np.array([np.real(np.diag(B @ ac[np.abs(j - i)] @ B.conj().T))]))[0]
            S = [s / np.outer(p, p) ** 2 for s in S]
            v0 = sum(y[a] @ S[0] @ y[a] for a in range(K))
            v1 = v0 + 2 * sum(y[a] @ S[q] @ y[a + q] for q in range(1, K) for a in range(K - q))
            rows.append(dict(alpha=al, H=H, tc_over_L=r, se_ratio=np.sqrt(v1 / v0)))
    x = pd.DataFrame(rows)
    x.to_csv(os.path.join(OUT, "check_segments.csv"), index=False)
    print("\nD. se(b1) with dependent over independent segments\n", x.round(4).to_string(index=False))


if __name__ == "__main__":
    abstention()
    clusters()
    typical()
    segments()
