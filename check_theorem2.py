"""Numerical check of Theorem 2 and Corollary 2 in the Whittle model (information matrices only, no simulation).

Usage:
    python check_theorem2.py
Writes output_v2/theorem2_fixed_m.csv, theorem2_limit.csv and corollary2_design.csv.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.special import zeta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "output_v2")
import memtip_core as mc  # noqa: E402

fails = []


def check(name, ok):
    print(("PASS   " if ok else "FAIL   ") + name)
    if not ok:
        fails.append(name)


def resid2(y, X):
    """Squared norm of y after projection off the columns of X."""
    Q, _ = np.linalg.qr(X / np.linalg.norm(X, axis=0))
    r = y - Q @ (Q.T @ y)
    r = r - Q @ (Q.T @ r)
    return float(r @ r)


def scores(a, eps, m):
    j = np.arange(1, m + 1.0)
    lw = np.log(j) - np.log(eps) / a                      # log(omega_j t_c)
    x = eps * j ** -a
    c = np.cos(np.pi * a / 2) if a < 1 else 0.0
    s = np.sin(np.pi * a / 2)
    D = 1 + 2 * c * x + x * x
    g = 2 * a * (c * x + x * x) / D
    q = (np.pi * s * x + 2 * (c * x + x * x) * lw) / D
    return g, np.ones(m), np.log(j), q


def zeta_derivs(a, N=10 ** 6):
    """zeta, zeta', zeta'' at 2a: direct sum with Euler-Maclaurin tail."""
    p, u = 2 * a, 2 * a - 1
    j = np.arange(1, N, dtype=float)
    w, L, l = j ** -p, np.log(j), np.log(N)
    t, e = N ** -u, N ** -p / 2
    z0 = w.sum() + t / u + e
    z1 = -((w * L).sum() + t * (l / u + 1 / u ** 2) + e * l)
    z2 = (w * L * L).sum() + t * (l * l / u + 2 * l / u ** 2 + 2 / u ** 3) + e * l * l
    return z0, z1, z2


def bfun(a, eps):
    return -np.log(eps) / a + np.pi / 2 * np.tan(np.pi * a / 2)


# ---------------------------------------------------------------- A: fixed m, T/t_c -> 0
rows = []
for a in (0.6, 0.8, 0.95, 1.0):
    for m in (63, 449):
        j = np.arange(1, m + 1.0)
        o, lj = np.ones(m), np.log(j)
        for eps in (1e-2, 1e-3, 1e-4, 1e-5):
            g, _, _, q = scores(a, eps, m)
            y = j ** -a if a < 1 else j ** -2.0
            v = y * (bfun(a, eps) + lj) if a < 1 else 1 / j
            rows.append(dict(alpha=a, m=m, eps=eps,
                             H_unknown=np.sqrt(g @ g / resid2(g, np.c_[o, lj])),
                             H_pred=np.sqrt(y @ y / resid2(y, np.c_[o, lj])),
                             all_unknown=np.sqrt(g @ g / resid2(g, np.c_[o, lj, q])),
                             all_pred=np.sqrt(y @ y / resid2(y, np.c_[o, lj, v]))))
A = pd.DataFrame(rows)
A.to_csv(os.path.join(OUT, "theorem2_fixed_m.csv"), index=False)
print("\nA. Standard-error factors at fixed m (known memory = 1)")
print(A.round(3).to_string(index=False))
z = A[A.eps == 1e-5]
check("A1: H, sigma unknown, formula within 1%", (abs(z.H_unknown / z.H_pred - 1) < 0.01).all())
check("A2: alpha also unknown, formula within 2%", (abs(z.all_unknown / z.all_pred - 1) < 0.02).all())

# ---------------------------------------------------------------- B: m -> infinity
rows = []
for a in (0.8, 0.9, 0.95):
    z0, z1, z2 = zeta_derivs(a)
    Dl = z0 * z2 - z1 ** 2
    for m in (10 ** 4, 10 ** 5, 10 ** 6):
        eps = 1e-6
        g, o, lj, q = scores(a, eps, m)
        b = bfun(a, eps)
        pred = np.sqrt(z0 * (b * b * z0 - 2 * b * z1 + z2) / Dl)
        rows.append(dict(alpha=a, m=m, i_ratio=np.sqrt(g @ g / resid2(g, np.c_[o, lj])),
                         ii_ratio=np.sqrt(g @ g / resid2(g, np.c_[o, lj, q])) / pred))
f1 = (1 - zeta(3) ** 2 / zeta(2) / zeta(4)) ** -0.5
for m in (10 ** 4, 10 ** 5, 10 ** 6):
    g, o, lj, q = scores(1.0, 1e-5, m)
    rows.append(dict(alpha=1.0, m=m, i_ratio=np.sqrt(g @ g / resid2(g, np.c_[o, lj])),
                     ii_ratio=np.sqrt(g @ g / resid2(g, np.c_[o, lj, q])) / f1))
B = pd.DataFrame(rows)
B.to_csv(os.path.join(OUT, "theorem2_limit.csv"), index=False)
print("\nB. Limit: both columns should fall to 1 as m grows")
print(B.round(4).to_string(index=False))
dec = B.groupby("alpha")[["i_ratio", "ii_ratio"]].apply(lambda d: (d.diff().dropna() < 0).all().all())
last = B[B.m == 10 ** 6].set_index("alpha")
check("B1: ratios fall with m", bool(dec.all()))
check("B2: (i) within 2% at m = 1e6", (abs(last.i_ratio - 1) < 0.02).all())
check("B3: (ii) within 10% at alpha 0.90 and 0.95", (abs(last.loc[[0.9, 0.95]].ii_ratio - 1) < 0.10).all())
check("B4: (iii) within 1% at alpha = 1", abs(last.loc[1.0].ii_ratio - 1) < 0.01)

# ---------------------------------------------------------------- C: MemTip design, aliased spectrum
L, K = 128, 28
W = 2 * np.pi * np.arange(1, L // 2) / L
U = (np.arange(K) + 0.5) / K - 0.5
h = 1e-4


def ls(a, H, lt):
    return np.log(mc.f_frac(W, a, np.array([H]), lt, 0.0)[0])


def se_b1(M, idx):
    M = M[np.ix_(idx, idx)]
    d = np.sqrt(np.diag(M))
    return float(np.sqrt(np.linalg.inv(M / np.outer(d, d))[0, 0]) / d[0])


rows = []
for a in (0.8, 0.95, 1.0):
    y = np.arange(1, 64.0) ** (-a if a < 1 else -2.0)
    rho = np.sqrt(y @ y / resid2(y, np.c_[np.ones(63), np.log(np.arange(1, 64.0))]))
    for H in (0.5, 0.7):
        for r in (0.1, 1.0, 10.0, 100.0):
            for B1 in (0.0, np.log(4.0)):
                M = 0
                for uk in U:
                    lt = np.log(r * L) + B1 * uk
                    g = (ls(a, H, lt + h) - ls(a, H, lt - h)) / (2 * h)
                    sH = (ls(a, H + h, lt) - ls(a, H - h, lt)) / (2 * h)
                    sa = (ls(a + h, H, lt) - ls(a - h, H, lt)) / (2 * h)
                    o = np.ones(len(W))
                    X = np.c_[g * uk, g, o, o * uk, sH, sH * uk, sa, sa * uk]
                    M = M + X.T @ X
                known = se_b1(M, [0, 1])
                rows.append(dict(alpha=a, H=H, tc_over_L=r, b1=round(B1, 3), se_known=known,
                                 se_H_drift=se_b1(M, [0, 1, 2, 3, 4, 5]),
                                 se_memtip=se_b1(M, [0, 1, 2, 3, 4, 5, 6]),
                                 se_alpha_drift=se_b1(M, list(range(8))), rho_m=rho))
C = pd.DataFrame(rows)
C["memtip_factor"] = C.se_memtip / C.se_known
C["alpha_drift_factor"] = C.se_alpha_drift / C.se_known
C.to_csv(os.path.join(OUT, "corollary2_design.csv"), index=False)
print("\nC. MemTip design (K = 28, L = 128), aliased spectrum: standard error of b1")
print(C.round(3).to_string(index=False))
z = C[C.b1 == 0]
check("C1: at constant t_c, estimating a constant alpha is free", (abs(z.se_memtip / z.se_H_drift - 1) < 1e-3).all())
big = z[z.tc_over_L == 100]
check("C2: MemTip factor within 15% of rho_m (t_c/L = 100)", (abs(big.memtip_factor / big.rho_m - 1) < 0.15).all())
p = z[z.alpha < 1].pivot_table(index=["alpha", "H"], columns="tc_over_L", values="alpha_drift_factor")
check("C3: for alpha < 1 the cost of a drift in alpha grows with t_c/L", bool((p.diff(axis=1).iloc[:, 1:] > 0).all().all()))

print("\nRESULT:", "ALL CHECKS PASSED" if not fails else "FAILED: " + "; ".join(fails))
