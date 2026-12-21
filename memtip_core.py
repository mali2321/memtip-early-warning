"""Core functions for the MemTip VitalDB pilot.

Model: D^alpha X = -lambda X + sigma * fGn(H), critical time t_c = lambda^(-1/alpha).
Time unit inside this module: one sample (VitalDB numerics: 2 s).
"""
import gzip
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gamma as G
from scipy.stats import kendalltau

KA = 10
_k = np.arange(-KA, KA + 1)
_k0 = np.array([0])
ALIAS = True       # False: no aliasing terms (signal low-pass filtered before sampling, e.g. EEG)

# Model configuration (defaults reproduce the main analysis; change only through configure()).
HMAX = 0.98        # upper bound of H; values >= 1 allow a non-stationary (fBm-like) forcing
W_MIN = 0.0        # Whittle frequencies below W_MIN (rad/sample) are left out
UNIT_NORM = False  # True: forcing spectrum |w|^(1-2H) without c_H (sigma^2 absorbs the constant)


def configure(hmax=0.98, jmin=1, seg_len=128):
    """Set the H bound and the low-frequency cut-off.
    jmin: lowest Fourier index kept in a segment of seg_len samples (1 = all frequencies).
    Call in every worker process (ProcessPoolExecutor initializer), since spawned workers
    re-import this module with the defaults."""
    global HMAX, W_MIN, UNIT_NORM, BOUNDS, VARIANTS
    HMAX = float(hmax)
    UNIT_NORM = HMAX >= 1.0
    W_MIN = 0.0 if jmin <= 1 else 2 * np.pi * (jmin - 0.5) / seg_len
    BOUNDS, VARIANTS = _make_bounds()


# ---------------------------------------------------------------- spectra
def cH(H):
    if UNIT_NORM:
        return np.ones_like(np.asarray(H, float))
    return G(2 * H + 1) * np.sin(np.pi * H) / (2 * np.pi)


def f_frac(w, alpha, H, ltc, ls2):
    """Aliased spectral density of the sampled fractional model.
    w: (nf,) angular frequencies in (0, pi]; parameters scalars or (nb,) arrays.
    Returns (nb, nf)."""
    a = np.atleast_1d(np.asarray(alpha, float)).reshape(-1, 1, 1)
    h = np.atleast_1d(np.asarray(H, float)).reshape(-1, 1, 1)
    lt = np.atleast_1d(np.asarray(ltc, float)).reshape(-1, 1, 1)
    s2 = np.exp(np.atleast_1d(np.asarray(ls2, float))).reshape(-1, 1, 1)
    lam = np.exp(-a * lt)
    ks = _k if ALIAS else _k0
    W = np.abs(w[None, :, None] + 2 * np.pi * ks[None, None, :])
    den = lam ** 2 + 2 * lam * W ** a * np.cos(np.pi * a / 2) + W ** (2 * a)
    f = (s2 * cH(h) * W ** (1 - 2 * h) / den).sum(axis=2)
    if not ALIAS:
        return f
    p = 1 - 2 * h[:, :, 0] - 2 * a[:, :, 0]
    tail = 2 * s2[:, :, 0] * cH(h[:, :, 0]) * (2 * np.pi * (KA + 0.5)) ** (p + 1) / (-(p + 1)) / (2 * np.pi)
    return f + tail


def f_ou_red(w, llam, ldth, lk2):
    """Aliased spectrum of dX = -lam X dt + kappa U dt, dU = -theta U dt + dW (Morr and Boers 2024).
    theta = lam + exp(ldth) enforces lam < theta."""
    lam = np.exp(llam)
    th = lam + np.exp(ldth)
    W = w[:, None] + 2 * np.pi * (_k if ALIAS else _k0)[None, :]
    S = np.exp(lk2) / (2 * np.pi * (lam ** 2 + W ** 2) * (th ** 2 + W ** 2))
    return S.sum(axis=1)


# ---------------------------------------------------------------- periodograms
def seg_periodograms(x, L):
    nseg = len(x) // L
    Y = x[: nseg * L].reshape(nseg, L)
    tap = np.hanning(L)
    Y = (Y - Y.mean(1, keepdims=True)) * tap
    F = np.fft.rfft(Y, axis=1)[:, 1:L // 2]
    I = np.abs(F) ** 2 / (2 * np.pi * np.sum(tap ** 2))
    w = 2 * np.pi * np.arange(1, L // 2) / L
    u = (np.arange(nseg) + 0.5) / nseg - 0.5
    keep = w >= W_MIN
    return I[:, keep], w[keep], u


# ---------------------------------------------------------------- stationary fit
def _pen(alpha, H):
    hi = HMAX + 0.005
    Hc = np.clip(H, 0.03, hi)
    viol = np.maximum(0, 1.02 - alpha - Hc)
    return Hc + viol, 1e4 * np.sum(viol ** 2) + 1e4 * np.sum((H - Hc) ** 2)


def fit_stationary(x):
    """Whittle fit of (alpha, H, log t_c, log sigma^2) to a whole standardized window."""
    I, w, _ = seg_periodograms(x, len(x))
    I = I[0]

    def nll(p):
        Hc, pen = _pen(p[0], np.array([p[1]]))
        f = f_frac(w, p[0], Hc, p[2], p[3])[0]
        return np.sum(np.log(f) + I / f) + pen

    bnds = [(0.3, 1.0), (0.05, HMAX), (np.log(0.3), np.log(1e4)), (-15, 15)]
    best = None
    for a0, h0, t0 in ((0.6, 0.85, np.log(5.0)), (0.95, 0.55, np.log(60.0)), (0.8, 0.7, np.log(20.0))):
        r = minimize(nll, [a0, h0, t0, 0.0], method="L-BFGS-B", bounds=bnds)
        if best is None or r.fun < best.fun:
            best = r
    a, H, ltc, ls2 = best.x
    return dict(alpha=a, H=H, tc=np.exp(ltc), ls2=ls2, nll=best.fun,
                gamma=2 * (a + H - 1) / a, T_over_tc=len(x) / np.exp(ltc))


# ---------------------------------------------------------------- MemTip
Z0 = (-1e-9, 1e-9)


def _make_bounds():
    b = [(0.3, 1.0), (0.05, HMAX), (-0.8, 0.8), (-15, 15), (-5, 5),
         (np.log(0.3), np.log(1e4)), (-5, 5)]
    v = {
        "basic": b[:2] + [Z0, b[3], Z0] + b[5:],
        "noise_robust": b[:2] + [Z0] + b[3:],
        "full": b,
    }
    return b, v


BOUNDS, VARIANTS = _make_bounds()


def _nll_ls(p, I, w, u, b1_free):
    alpha, h0, h1, s0, s1, b0 = p[:6]
    b1 = p[6] if b1_free else 0.0
    H = h0 + h1 * u
    Hc, pen = _pen(alpha, H)
    f = f_frac(w, alpha * np.ones(len(u)), Hc, b0 + b1 * u, s0 + s1 * u)
    return np.sum(np.log(f) + I / f) + pen


def _fit(I, w, u, bnds, starts, b1_free):
    bb = bnds if b1_free else bnds[:6]
    lo = np.array([b[0] for b in bb]); hi = np.array([b[1] for b in bb])
    best = None
    for s in starts:
        p0 = np.clip(np.array(s if b1_free else s[:6], float), lo, hi)
        r = minimize(_nll_ls, p0, args=(I, w, u, b1_free), method="L-BFGS-B", bounds=bb,
                     options=dict(maxiter=400, eps=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    return best


def _se_b1(p, I, w, u, bnds, h=1e-3):
    free = [i for i, b in enumerate(bnds) if b[1] - b[0] > 1e-6]
    k = len(free)
    Hm = np.zeros((k, k))
    for a_, i in enumerate(free):
        for b_, j in enumerate(free):
            if b_ < a_:
                continue
            ei = np.zeros(7); ej = np.zeros(7); ei[i] = h; ej[j] = h
            v = (_nll_ls(p + ei + ej, I, w, u, True) - _nll_ls(p + ei - ej, I, w, u, True)
                 - _nll_ls(p - ei + ej, I, w, u, True) + _nll_ls(p - ei - ej, I, w, u, True)) / (4 * h * h)
            Hm[a_, b_] = Hm[b_, a_] = v
    try:
        C = np.linalg.inv(Hm)
        v = C[free.index(6), free.index(6)]
        return float(np.sqrt(v)) if v > 0 else np.inf
    except np.linalg.LinAlgError:
        return np.inf


def memtip(x, L, stat):
    """Run the three MemTip variants on a standardized window x.
    stat: stationary fit dict used for starting values."""
    I, w, u = seg_periodograms(x, L)
    st = [min(max(stat["alpha"], 0.31), 1.0), min(max(stat["H"], 0.06), HMAX - 0.01), 0.0, stat["ls2"], 0.0,
          np.log(stat["tc"]), 0.0]
    starts = [st, [0.85, 0.65, 0.0, 0.0, 0.0, np.log(20.0), 0.0]]
    out = {}
    for name, bnds in VARIANTS.items():
        r0 = _fit(I, w, u, bnds, starts, False)
        # the alternative starts at the null optimum, so its likelihood is never worse
        r1 = _fit(I, w, u, bnds, [list(r0.x) + [0.0]], True)
        lr = max(0.0, 2 * (r0.fun - r1.fun))
        out[f"z_{name}"] = float(np.sign(r1.x[6]) * np.sqrt(lr))
        out[f"b1_{name}"] = float(r1.x[6])
        if name == "full":
            out["se_b1_full"] = _se_b1(r1.x, I, w, u, bnds)
            out["h1_full"] = float(r1.x[2])
            # memory-drift test: h1 free vs h1 = 0 within the b1-free full model
            bnds_noh = bnds[:2] + [Z0] + bnds[3:]
            pnoh = list(r1.x); pnoh[2] = 0.0
            rnoh = _fit(I, w, u, bnds_noh, [pnoh], True)
            lrh = max(0.0, 2 * (rnoh.fun - r1.fun))
            out["z_memdrift"] = float(np.sqrt(lrh))
    return out


# ---------------------------------------------------------------- MemTip full + measurement noise
LT2_BOUNDS = (-12.0, 3.0)  # log of the white-noise variance tau^2 (data standardized to unit variance)


def _nll_noise(p, I, w, u):
    """Full model plus a white measurement-noise floor: f = f_frac + tau^2 / (2 pi).
    p = (alpha, h0, h1, s0, s1, b0, b1, log tau^2)."""
    alpha, h0, h1, s0, s1, b0, b1, lt2 = p
    H = h0 + h1 * u
    Hc, pen = _pen(alpha, H)
    f = f_frac(w, alpha * np.ones(len(u)), Hc, b0 + b1 * u, s0 + s1 * u) + np.exp(lt2) / (2 * np.pi)
    return np.sum(np.log(f) + I / f) + pen


def _fit_noise(I, w, u, bnds, starts):
    lo = np.array([b[0] for b in bnds]); hi = np.array([b[1] for b in bnds])
    best = None
    for s in starts:
        r = minimize(_nll_noise, np.clip(np.array(s, float), lo, hi), args=(I, w, u), method="L-BFGS-B",
                     bounds=bnds, options=dict(maxiter=500, eps=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    return best


def _se_noise(p, I, w, u, bnds, idx=6, h=1e-3):
    free = [i for i, b in enumerate(bnds) if b[1] - b[0] > 1e-6]
    k = len(free)
    Hm = np.zeros((k, k))
    for a_, i in enumerate(free):
        for b_, j in enumerate(free):
            if b_ < a_:
                continue
            ei = np.zeros(len(p)); ej = np.zeros(len(p)); ei[i] = h; ej[j] = h
            v = (_nll_noise(p + ei + ej, I, w, u) - _nll_noise(p + ei - ej, I, w, u)
                 - _nll_noise(p - ei + ej, I, w, u) + _nll_noise(p - ei - ej, I, w, u)) / (4 * h * h)
            Hm[a_, b_] = Hm[b_, a_] = v
    try:
        v = np.linalg.inv(Hm)[free.index(idx), free.index(idx)]
        return float(np.sqrt(v)) if v > 0 else np.inf
    except np.linalg.LinAlgError:
        return np.inf


def memtip_noise(x, L, stat):
    """MemTip full with an added white measurement-noise term (variant "full+noise").
    Returns z_fn (signed LR z for b1), se_b1_fn, z_memdrift_fn and the fitted noise share."""
    I, w, u = seg_periodograms(x, L)
    b = list(BOUNDS) + [LT2_BOUNDS]
    b_null = b[:6] + [Z0] + b[7:]
    st = [min(max(stat["alpha"], 0.31), 1.0), min(max(stat["H"], 0.06), HMAX - 0.01), 0.0, stat["ls2"], 0.0,
          np.log(stat["tc"]), 0.0]
    starts = [st + [-4.0], st + [-1.0], [0.85, 0.65, 0.0, 0.0, 0.0, np.log(20.0), 0.0, -2.0]]
    r0 = _fit_noise(I, w, u, b_null, starts)
    r1 = _fit_noise(I, w, u, b, [list(r0.x)])
    lr = max(0.0, 2 * (r0.fun - r1.fun))
    out = dict(z_fn=float(np.sign(r1.x[6]) * np.sqrt(lr)), b1_fn=float(r1.x[6]),
               se_b1_fn=_se_noise(r1.x, I, w, u, b), lt2_fn=float(r1.x[7]))
    b_noh = b[:2] + [Z0] + b[3:]
    pnoh = list(r1.x); pnoh[2] = 0.0
    rnoh = _fit_noise(I, w, u, b_noh, [pnoh])
    out["z_memdrift_fn"] = float(np.sqrt(max(0.0, 2 * (rnoh.fun - r1.fun))))
    return out


# ---------------------------------------------------------------- Morr and Boers baseline
def morr_boers(x, L):
    """Per-segment Whittle fit of the OU-red-noise spectrum; returns minus the OLS slope
    of log(lambda) over rescaled time (positive = slowing down)."""
    I, w, u = seg_periodograms(x, L)
    ll = []
    for s in range(I.shape[0]):
        def nll(p):
            f = f_ou_red(w, *p)
            return np.sum(np.log(f) + I[s] / f)
        best = None
        for l0 in (np.log(0.02), np.log(0.2)):
            r = minimize(nll, [l0, np.log(1.0), 0.0], method="L-BFGS-B",
                         bounds=[(np.log(1e-4), np.log(3.0)), (np.log(1e-4), np.log(30.0)), (-20, 20)])
            if best is None or r.fun < best.fun:
                best = r
        ll.append(best.x[0])
    ll = np.array(ll)
    slope = np.polyfit(u, ll, 1)[0]
    return dict(mb_stat=float(-slope), mb_loglam_first=float(ll[0]), mb_loglam_last=float(ll[-1]))


# ---------------------------------------------------------------- classical EWS
def _rolling(X, win, step=5):
    R, n = X.shape
    idx = np.arange(win, n + 1, step)
    c1 = np.concatenate([np.zeros((R, 1)), np.cumsum(X, 1)], 1)
    c2 = np.concatenate([np.zeros((R, 1)), np.cumsum(X ** 2, 1)], 1)
    c3 = np.concatenate([np.zeros((R, 1)), np.cumsum(X[:, 1:] * X[:, :-1], 1)], 1)
    m = (c1[:, idx] - c1[:, idx - win]) / win
    v = (c2[:, idx] - c2[:, idx - win]) / win - m ** 2
    cov1 = (c3[:, idx - 1] - c3[:, idx - win]) / (win - 1) - m ** 2
    return v, cov1 / v


def classical(x, seed, nsur=99):
    rng = np.random.default_rng(seed)
    n = len(x); win = n // 2
    v, ac = _rolling(x[None, :], win)
    t = np.arange(v.shape[1])
    tv = kendalltau(t, v[0])[0]; ta = kendalltau(t, ac[0])[0]
    xc = x - x.mean()
    phi = np.clip(np.corrcoef(xc[1:], xc[:-1])[0, 1], -0.999, 0.999)
    s = np.sqrt(xc.var() * (1 - phi ** 2))
    e = rng.standard_normal((nsur, n)) * s
    Y = np.zeros((nsur, n)); Y[:, 0] = e[:, 0] / np.sqrt(1 - phi ** 2)
    for i in range(1, n):
        Y[:, i] = phi * Y[:, i - 1] + e[:, i]
    vs, acs = _rolling(Y, win)
    tvs = np.array([kendalltau(t, r)[0] for r in vs])
    tas = np.array([kendalltau(t, r)[0] for r in acs])
    return dict(tau_var=float(tv), tau_ac1=float(ta),
                p_var=float((1 + np.sum(tvs >= tv)) / (nsur + 1)),
                p_ac1=float((1 + np.sum(tas >= ta)) / (nsur + 1)))


# ---------------------------------------------------------------- one window
def analyze_window(args):
    """args: (key, x_raw, L, seed). Returns a flat dict of all statistics."""
    key, x, L, seed = args
    x = np.asarray(x, float)
    z = (x - x.mean()) / x.std()
    out = dict(key=key)
    try:
        st = fit_stationary(z)
        out.update({f"st_{k}": v for k, v in st.items()})
        out.update(memtip(z, L, st))
        out.update(morr_boers(z, L))
        out.update(classical(z, seed))
        out["ok"] = True
    except Exception as e:  # keep going; record the failure
        out["ok"] = False
        out["error"] = repr(e)[:200]
    return out


# ---------------------------------------------------------------- simulation (verification)
def simulate_windows(path, n, R, rng, nblk=32):
    """Locally stationary spectral synthesis of R series of length n (unit time = 1 sample).
    path(u) -> dict(alpha, H, ltc, ls2) for u in [0, 1]."""
    M = 4 * n
    wm = np.pi * (np.arange(1, M + 1) - 0.5) / M
    dw = np.pi / M
    ub = (np.arange(nblk) + 0.5) / nblk
    F = np.vstack([f_frac(wm, d["alpha"], d["H"], d["ltc"], d["ls2"]) for d in (path(v) for v in ub)])
    amp = np.sqrt(2 * F * dw)
    t = np.arange(n)
    A = amp[(t * nblk) // n]
    ph = np.outer(t, wm)
    P = np.cos(ph) * A; Q = np.sin(ph) * A
    a = rng.standard_normal((M, R)); b = rng.standard_normal((M, R))
    return (P @ a + Q @ b).T


# ---------------------------------------------------------------- data cleaning
def load_clean_map(path, step=2.0, max_gap=10.0, lo=20.0, hi=200.0, jump=40.0):
    """Read a VitalDB ART_MBP track, remove artefacts and put it on a regular grid.
    Returns (t_grid, v_grid) with NaN where the gap to the next valid sample exceeds max_gap."""
    d = pd.read_csv(path)
    d.columns = ["t", "v"]
    d = d.dropna()
    d = d[(d.v >= lo) & (d.v <= hi)]
    if len(d) < 10:
        return None, None
    t = d.t.values; v = d.v.values
    keep = np.zeros(len(v), bool); last_v = None; last_t = None
    for i in range(len(v)):
        if last_v is None or abs(v[i] - last_v) <= jump or t[i] - last_t > max_gap:
            keep[i] = True; last_v = v[i]; last_t = t[i]
    t = t[keep]; v = v[keep]
    tg = np.arange(t[0], t[-1] + 1e-9, step)
    vg = np.interp(tg, t, v)
    j = np.searchsorted(t, tg, side="right")
    j = np.clip(j, 1, len(t) - 1)
    gap = t[j] - t[j - 1]
    exact = np.isin(np.round(tg, 3), np.round(t, 3))
    vg[(gap > max_gap) & ~exact] = np.nan
    return tg, vg


def first_ioh(tg, vg, thr=65.0, min_dur=60.0, step=2.0):
    """Start time of the first run with MAP < thr lasting >= min_dur (NaN breaks a run)."""
    need = int(round(min_dur / step))
    low = (vg < thr) & ~np.isnan(vg)
    run = 0
    for i, b in enumerate(low):
        run = run + 1 if b else 0
        if run >= need:
            return tg[i - need + 1]
    return np.nan
