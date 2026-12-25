"""Corollary 2 when H itself drifts (Whittle information, no aliasing, no simulation; numpy only).
Factor on se(b1) relative to known memory, K = 28 segments of L = 128 samples.
linear log(sigma^2 c_H): the setting of the corollary. linear log sigma^2: c_H(H) adds a curved, known
amplitude course, which removes the log(t_c/L) growth when a trend in alpha is also allowed."""
import math
import numpy as np


def dlog_cH(H, h=1e-5):
    f = lambda x: math.lgamma(2 * x + 1) + math.log(math.sin(math.pi * x))
    return (f(H + h) - f(H - h)) / (2 * h)


def resid2(y, X):
    q, _ = np.linalg.qr(X / np.linalg.norm(X, axis=0))
    r = y - q @ (q.T @ y)
    r -= q @ (q.T @ r)
    return r @ r


def factor(a, ratio, H1, log_sigma2_linear, alpha_trend, L=128, K=28, H0=0.5):
    j = np.arange(1, (L - 1) // 2 + 1)
    w = 2 * np.pi * j / L
    tc = ratio * L
    c, s = (0.0 if a == 1 else math.cos(math.pi * a / 2)), math.sin(math.pi * a / 2)
    x = (w * tc) ** -a
    D = 1 + 2 * c * x + x * x
    g = 2 * a * (c * x + x * x) / D
    sa = (math.pi * s * x + 2 * (c * x + x * x) * np.log(w * tc)) / D - 2 * np.log(w)
    u = (np.arange(1, K + 1) - 0.5) / K - 0.5
    A = np.array([dlog_cH(h) if log_sigma2_linear else 0.0 for h in H0 + (H1 - H0) * (u + 0.5)])
    one, k1 = np.ones(len(j)), np.ones(K)
    N = [np.kron(k1, one), np.kron(u, one), np.kron(A, one) - 2 * np.kron(k1, np.log(w)),
         np.kron(A * u, one) - 2 * np.kron(u, np.log(w)), np.kron(k1, g), np.kron(k1, sa)]
    if alpha_trend:
        N.append(np.kron(u, sa))
    y = np.kron(u, g)
    return math.sqrt(resid2(y, np.kron(k1, g)[:, None]) / resid2(y, np.array(N).T))


print("alpha tc/L | H trend only: linear log(s2 cH), linear log s2 | alpha trend too: the same two  (H 0.50 to 0.85)")
for a in (0.8, 0.95, 1.0):
    for r in (1, 10, 100, 1000):
        v = [factor(a, r, 0.85, ls, t) for t in (False, True) for ls in (False, True)]
        print(f"{a:5} {r:5} | {v[0]:7.3f} {v[1]:7.3f} | {v[2]:7.1f} {v[3]:7.1f}")
