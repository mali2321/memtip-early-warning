"""Competitor early-warning methods and the shared per-series analysis used in batch 3.

Every statistic is oriented so that large positive values mean "warning". Thresholds are always set by
calibration (simulated nulls or a parametric bootstrap), never by nominal p-values.

Competitors
- tau_var, tau_ac1: Kendall tau trend of rolling variance and lag-1 autocorrelation (window n/2).
- tau_dfa: Kendall tau trend of the DFA2 scaling exponent in sliding windows, scales 10-100 samples
  (Livina and Lenton 2007, Geophys. Res. Lett. 34, L03712).
- tau_ps: Kendall tau trend of the power-spectrum scaling exponent beta, frequencies 0.01-0.1 cycles per
  sample (Prettyman, Kuna and Livina 2018, EPL 121, 10002; 2022, Environ. Res. Lett. 17, 035004).
- z_lam: likelihood-ratio z for a linear trend in log t_c of a Markov OU model (alpha = 1, H = 0.5) with a
  drifting noise level; frequentist analogue of time-varying OU models (Ditlevsen and Ditlevsen 2023,
  Nat. Commun. 14, 4254; Myrvoll-Nilsen, Hallali and Rypdal 2025, Earth Syst. Dynam. 16, 1539).
- z_hon: likelihood-ratio z for a linear trend in H of fractional Gaussian noise with a drifting noise
  level; frequentist analogue of the time-varying fGn model of Sorbye, Myrvoll-Nilsen and Rue (2026,
  arXiv:2602.09731).
- mb_stat: Morr and Boers (2024) OU red-noise fit (memtip_core.morr_boers).
MemTip full uses the boundary-triggered adaptive model (extended fit when the main fit puts H >= 0.975).

Pre-processing (version 2, default): every series is winsorized at median +- CLIP_K * 1.4826 * MAD before it
is standardized, and every method sees the clipped series. CLIP_K = 4 by default; set the environment
variable MEMTIP_CLIP_K=0 to reproduce version 1 (no clipping). See sim_robust_tails.py for the evidence.
"""
import os

import numpy as np
from scipy.optimize import minimize
from scipy.special import gamma as G
from scipy.stats import kendalltau

import memtip_core as mc

H_SWITCH = 0.975
CLIP_K = float(os.environ.get("MEMTIP_CLIP_K", "4"))
VERDICTS = ["Stability-loss warning", "Mixed mechanism", "Memory-driven change", "Stable", "Unidentifiable"]


# ---------------------------------------------------------------- sliding-window indicators
def _windows(n, frac=0.5, nwin=41):
    win = int(n * frac)
    starts = np.unique(np.linspace(0, n - win, nwin).astype(int))
    return win, starts


def _tau(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 5:
        return np.nan
    return float(kendalltau(np.arange(len(v))[ok], v[ok])[0])


def classical_taus(x):
    win = len(x) // 2
    v, ac = mc._rolling(x[None, :], win)
    return dict(tau_var=_tau(v[0]), tau_ac1=_tau(ac[0]))


def dfa2_exponent(y, scales):
    """DFA of order 2: slope of log F(s) on log s."""
    prof = np.cumsum(y - y.mean())
    F = []
    for s in scales:
        m = len(prof) // s
        Y = prof[: m * s].reshape(m, s).T
        A = np.vander(np.arange(s, dtype=float), 3)
        coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
        F.append(np.sqrt(np.mean((Y - A @ coef) ** 2)))
    return np.polyfit(np.log(scales), np.log(F), 1)[0]


def dfa_tau(x, smin=10, smax=100):
    win, starts = _windows(len(x))
    hi = max(smin + 2, min(smax, win // 4))
    scales = np.unique(np.round(np.logspace(np.log10(smin), np.log10(hi), 8)).astype(int))
    return _tau([dfa2_exponent(x[s:s + win], scales) for s in starts])


def ps_exponent(y, fmin=0.01, fmax=0.1):
    """Power-spectrum scaling exponent beta (P ~ f^-beta) from a tapered periodogram."""
    L = len(y)
    tap = np.hanning(L)
    F = np.fft.rfft((y - y.mean()) * tap)
    f = np.arange(len(F)) / L
    k = (f >= fmin) & (f <= fmax)
    return -np.polyfit(np.log(f[k]), np.log(np.abs(F[k]) ** 2), 1)[0]


def ps_tau(x):
    win, starts = _windows(len(x))
    return _tau([ps_exponent(x[s:s + win]) for s in starts])


# ---------------------------------------------------------------- lambda-only model
def lambda_only(x, L, ltc0=np.log(20.0)):
    """OU (alpha = 1, H = 0.5) with linear log t_c and linear log sigma^2 over segments; LR test of b1."""
    I, w, u = mc.seg_periodograms(x, L)
    one, half = (1.0 - 1e-9, 1.0), (0.5 - 1e-9, 0.5 + 1e-9)
    bnds = [one, half, mc.Z0, (-15, 15), (-5, 5), (np.log(0.3), np.log(1e4)), (-5, 5)]
    starts = [[1.0, 0.5, 0.0, 0.0, 0.0, ltc0, 0.0], [1.0, 0.5, 0.0, 0.0, 0.0, np.log(5.0), 0.0]]
    r0 = mc._fit(I, w, u, bnds, starts, False)
    r1 = mc._fit(I, w, u, bnds, [list(r0.x) + [0.0]], True)
    lr = max(0.0, 2 * (r0.fun - r1.fun))
    return dict(z_lam=float(np.sign(r1.x[6]) * np.sqrt(lr)), lam_b1=float(r1.x[6]))


# ---------------------------------------------------------------- H-only model (fGn)
_K = np.arange(-10, 11)


def f_fgn(w, H, ls2):
    """Spectral density of fractional Gaussian noise, aliasing sum |k| <= 10 plus an integral tail.
    H, ls2: (nb,) arrays; returns (nb, nf)."""
    h = np.atleast_1d(np.asarray(H, float)).reshape(-1, 1, 1)
    s2 = np.exp(np.atleast_1d(np.asarray(ls2, float))).reshape(-1, 1)
    W = np.abs(w[None, :, None] + 2 * np.pi * _K[None, None, :])
    S = (W ** (-2 * h - 1)).sum(axis=2)
    hh = h[:, :, 0]
    tail = 2 * (2 * np.pi) ** (-2 * hh - 1) * 10.5 ** (-2 * hh) / (2 * hh)
    c = G(2 * hh + 1) * np.sin(np.pi * hh) / (2 * np.pi)
    return s2 * c * 2 * (1 - np.cos(w))[None, :] * (S + tail)


def _nll_h(p, I, w, u):
    h0, h1, s0, s1 = p
    H = h0 + h1 * u
    Hc = np.clip(H, 0.02, 0.99)
    f = f_fgn(w, Hc, s0 + s1 * u)
    return np.sum(np.log(f) + I / f) + 1e4 * np.sum((H - Hc) ** 2)


def h_only(x, L, h_start=0.7):
    """fGn with linear H and linear log sigma^2 over segments; LR test of the H slope."""
    I, w, u = mc.seg_periodograms(x, L)
    b = [(0.02, 0.99), (-0.8, 0.8), (-15, 15), (-5, 5)]
    b0 = [b[0], mc.Z0, b[2], b[3]]

    def fit(bnds, starts):
        lo = np.array([q[0] for q in bnds]); hi = np.array([q[1] for q in bnds])
        best = None
        for s in starts:
            r = minimize(_nll_h, np.clip(s, lo, hi), args=(I, w, u), method="L-BFGS-B", bounds=bnds,
                         options=dict(maxiter=400))
            if best is None or r.fun < best.fun:
                best = r
        return best

    s20 = float(np.log(np.mean(I)))
    r0 = fit(b0, [[h_start, 0.0, s20, 0.0], [0.5, 0.0, s20, 0.0], [0.9, 0.0, s20, 0.0]])
    r1 = fit(b, [list(r0.x)])
    lr = max(0.0, 2 * (r0.fun - r1.fun))
    return dict(z_hon=float(np.sign(r1.x[1]) * np.sqrt(lr)), hon_h0=float(r1.x[0]), hon_h1=float(r1.x[1]))


# ---------------------------------------------------------------- all methods on one series
def clip_mad(x, k):
    """Winsorize a series at median +- k * 1.4826 * MAD (no change if k <= 0 or MAD = 0)."""
    if k <= 0:
        return x
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return x if mad <= 0 else np.clip(x, med - k * mad, med + k * mad)


def analyze_all(x, L, noise=False):
    """Clip (CLIP_K), standardize x and run adaptive MemTip full plus every competitor. Returns a flat dict.
    noise=True also fits the MemTip full + measurement-noise variant (memtip_core.memtip_noise)."""
    x = clip_mad(np.asarray(x, float), CLIP_K)
    z = (x - x.mean()) / x.std()
    out = {}
    try:
        mc.configure(0.98, 1, L)
        mc.VARIANTS = {"full": mc.BOUNDS}
        st = mc.fit_stationary(z)
        switched = bool(st["H"] >= H_SWITCH)
        if switched:
            mc.configure(1.45, 1, L)
            mc.VARIANTS = {"full": mc.BOUNDS}
            st = mc.fit_stationary(z)
        out.update({f"st_{k}": v for k, v in st.items()})
        out.update(mc.memtip(z, L, st))
        if noise:
            out.update(mc.memtip_noise(z, L, st))
        mc.configure(0.98, 1, L)
        out["switched"] = switched
        out.update(mc.morr_boers(z, L))
        out.update(classical_taus(z))
        out["tau_dfa"] = dfa_tau(z)
        out["tau_ps"] = ps_tau(z)
        out.update(lambda_only(z, L, float(np.clip(np.log(st["tc"]), np.log(0.5), np.log(5e3)))))
        out.update(h_only(z, L, float(np.clip(st["H"], 0.05, 0.95))))
        out["ok"] = True
    except Exception as e:  # record the failure and go on
        mc.configure(0.98, 1, L)
        out["ok"] = False
        out["error"] = repr(e)[:200]
    return out


METHODS_ALL = [("tau_var", "Rolling variance"), ("tau_ac1", "Lag-1 autocorrelation"),
               ("tau_dfa", "DFA exponent (Livina-Lenton)"), ("tau_ps", "PS exponent (Prettyman)"),
               ("mb_stat", "Morr-Boers OU red noise"), ("z_lam", "Time-varying OU (lambda only)"),
               ("z_hon", "Time-varying fGn (H only)"), ("memtip", "MemTip full (adaptive)"),
               ("memtip_noise", "MemTip full + noise")]
NEG = -1e9


def eff_stat(df, stat):
    """Alarm statistic per row; MemTip variants give NEG when they abstain (se(b1) > 1) or fail."""
    if stat in ("memtip", "memtip_noise"):
        zc, sc_ = ("z_full", "se_b1_full") if stat == "memtip" else ("z_fn", "se_b1_fn")
        s = df[zc].astype(float).values.copy()
        se = df[sc_].astype(float).values
        s[~(np.isfinite(se) & (se <= 1.0))] = NEG
    else:
        s = df[stat].astype(float).values.copy()
    s[~np.isfinite(s)] = NEG
    return s


def verdicts_table(df, stat, thr, thr_b=None, thr_m=None):
    """Verdict per row: five-way for MemTip variants, warning / stable for the others."""
    if stat == "memtip":
        return memtip_verdict(df.z_full, df.se_b1_full, df.z_memdrift, thr_b, thr_m)
    if stat == "memtip_noise":
        return memtip_verdict(df.z_fn, df.se_b1_fn, df.z_memdrift_fn, thr_b, thr_m)
    return np.where(eff_stat(df, stat) > thr, "Stability-loss warning", "Stable")


def verdict_thresholds(ref, variant="memtip", q=0.95, se_max=1.0):
    """Thresholds (thr_b, thr_m) for the five-way MemTip verdict, set on the calibration rows `ref`.

    Both are q-quantiles of abstention-aware statistics: a row whose se(b1) exceeds se_max, or whose fit
    failed, counts as no signal (NEG), exactly as in eff_stat. thr_b therefore equals the MemTip alarm
    threshold, and the share of 'Stability-loss warning' plus 'Mixed mechanism' verdicts equals the alarm
    rate reported for the same rows. thr_m is the same rule applied to |z_memdrift|.
    """
    zc, sc_, mc_ = (("z_full", "se_b1_full", "z_memdrift") if variant == "memtip"
                    else ("z_fn", "se_b1_fn", "z_memdrift_fn"))
    se = ref[sc_].astype(float).values
    ok = np.isfinite(se) & (se <= se_max)
    out = []
    for col, use_abs in ((zc, False), (mc_, True)):
        s = ref[col].astype(float).values.copy()
        if use_abs:
            s = np.abs(s)
        s[~ok | ~np.isfinite(s)] = NEG
        out.append(float(np.quantile(s, q)))
    return out[0], out[1]


def memtip_verdict(z_full, se, z_md, thr_b, thr_m, se_max=1.0):
    """Five-way MemTip verdict (same rule as analyze_pilot.py and eeg_compare.py)."""
    z_full = np.asarray(z_full, float); se = np.asarray(se, float); z_md = np.abs(np.asarray(z_md, float))
    stab = z_full > thr_b
    mem = z_md > thr_m
    return np.where(~np.isfinite(se) | (se > se_max), "Unidentifiable",
                    np.where(stab & ~mem, "Stability-loss warning",
                             np.where(stab & mem, "Mixed mechanism",
                                      np.where(mem, "Memory-driven change", "Stable"))))
