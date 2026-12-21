"""EEG application, step 2: MemTip, Morr-Boers and classical indicators per window and channel.

Usage:
    python eeg_analyze.py WORK_DIR OUT_CSV [N_WORKERS] [FMIN=1] [FMAX=45] [EXCLUDE=5-15]

Whittle likelihood on 1 min blocks of averaged 2 s periodograms (block weight = number of good
segments), frequencies FMIN..FMAX Hz without the EXCLUDE band (rhythmic alpha/sigma peaks are not
part of the aperiodic model; EXCLUDE=none keeps them). No aliasing terms (the signal is band-limited).
MemTip uses the boundary-triggered adaptive model: the extended fit (H <= 1.45) replaces the main
fit (H <= 0.98) when the main stationary fit puts H at its bound. Time unit: one sample (1/256 s).
Classical indicators: Kendall tau trend of per-segment variance and lag-8 (31 ms) autocorrelation.
Resumable: rerun the same command after an interruption.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memtip_core as mc  # noqa: E402

FS = 256
SEG = 512
CFG = {}
COLS = ["key", "channel", "st_alpha", "st_H", "st_tc", "st_ls2", "st_gamma", "st_chi",
        "z_basic", "b1_basic", "z_noise_robust", "b1_noise_robust", "z_full", "b1_full", "se_b1_full",
        "h1_full", "z_memdrift", "adaptive_switched", "mb_stat", "tau_var", "tau_ac1", "n_blocks", "ok", "error"]


def init(fmin, fmax, excl):
    mc.ALIAS = False
    mc.configure(0.98, 1, SEG)
    hz = np.arange(1, SEG // 2) * FS / SEG
    keep = (hz >= fmin) & (hz <= fmax)
    if excl is not None:
        keep &= ~((hz >= excl[0]) & (hz <= excl[1]))
    CFG["keep"] = keep
    CFG["w"] = 2 * np.pi * np.arange(1, SEG // 2)[keep] / SEG


# ------------------------------------------------------------------ weighted Whittle
def nll_w(p, I, w, u, Kw, b1_free):
    alpha, h0, h1, s0, s1, b0 = p[:6]
    b1 = p[6] if b1_free else 0.0
    Hc, pen = mc._pen(alpha, h0 + h1 * u)
    f = mc.f_frac(w, alpha * np.ones(len(u)), Hc, b0 + b1 * u, s0 + s1 * u)
    return np.sum(Kw[:, None] * (np.log(f) + I / f)) + pen


def fit_w(I, w, u, Kw, bnds, starts, b1_free):
    bb = bnds if b1_free else bnds[:6]
    lo = np.array([b[0] for b in bb]); hi = np.array([b[1] for b in bb])
    best = None
    for s in starts:
        p0 = np.clip(np.array(s if b1_free else s[:6], float), lo, hi)
        r = minimize(nll_w, p0, args=(I, w, u, Kw, b1_free), method="L-BFGS-B", bounds=bb,
                     options=dict(maxiter=400, eps=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    return best


def se_b1_w(p, I, w, u, Kw, bnds, h=1e-3):
    free = [i for i, b in enumerate(bnds) if b[1] - b[0] > 1e-6]
    k = len(free); Hm = np.zeros((k, k))
    for a_, i in enumerate(free):
        for b_, j in enumerate(free):
            if b_ < a_:
                continue
            ei = np.zeros(7); ej = np.zeros(7); ei[i] = h; ej[j] = h
            v = (nll_w(p + ei + ej, I, w, u, Kw, True) - nll_w(p + ei - ej, I, w, u, Kw, True)
                 - nll_w(p - ei + ej, I, w, u, Kw, True) + nll_w(p - ei - ej, I, w, u, Kw, True)) / (4 * h * h)
            Hm[a_, b_] = Hm[b_, a_] = v
    try:
        C = np.linalg.inv(Hm); v = C[free.index(6), free.index(6)]
        return float(np.sqrt(v)) if v > 0 else np.inf
    except np.linalg.LinAlgError:
        return np.inf


def fit_stationary_w(Ibar, w, Ktot):
    def nll(p):
        Hc, pen = mc._pen(p[0], np.array([p[1]]))
        f = mc.f_frac(w, p[0], Hc, p[2], p[3])[0]
        return Ktot * np.sum(np.log(f) + Ibar / f) + pen
    bnds = [(0.3, 1.0), (0.05, mc.HMAX), (np.log(0.3), np.log(1e4)), (-15, 15)]
    best = None
    for a0, h0, t0 in ((0.6, 0.85, np.log(5.0)), (0.95, 0.55, np.log(20.0)), (0.8, 0.7, np.log(60.0))):
        r = minimize(nll, [a0, h0, t0, 0.0], method="L-BFGS-B", bounds=bnds)
        if best is None or r.fun < best.fun:
            best = r
    a, H, ltc, ls2 = best.x
    return dict(alpha=a, H=H, tc=np.exp(ltc), ls2=ls2, gamma=2 * (a + H - 1) / a, chi=2 * H + 2 * a - 1)


def memtip_w(I, w, u, Kw, stat):
    st = [min(max(stat["alpha"], 0.31), 1.0), min(max(stat["H"], 0.06), mc.HMAX - 0.01), 0.0, stat["ls2"], 0.0,
          np.log(stat["tc"]), 0.0]
    starts = [st, [0.85, 0.65, 0.0, stat["ls2"], 0.0, np.log(10.0), 0.0]]
    out = {}
    for name, bnds in mc.VARIANTS.items():
        r0 = fit_w(I, w, u, Kw, bnds, starts, False)
        r1 = fit_w(I, w, u, Kw, bnds, [list(r0.x) + [0.0]], True)
        lr = max(0.0, 2 * (r0.fun - r1.fun))
        out[f"z_{name}"] = float(np.sign(r1.x[6]) * np.sqrt(lr))
        out[f"b1_{name}"] = float(r1.x[6])
        if name == "full":
            out["se_b1_full"] = se_b1_w(r1.x, I, w, u, Kw, bnds)
            out["h1_full"] = float(r1.x[2])
            bnds_noh = bnds[:2] + [mc.Z0] + bnds[3:]
            pnoh = list(r1.x); pnoh[2] = 0.0
            rnoh = fit_w(I, w, u, Kw, bnds_noh, [pnoh], True)
            out["z_memdrift"] = float(np.sign(r1.x[2]) * np.sqrt(max(0.0, 2 * (rnoh.fun - r1.fun))))
    return out


def morr_boers_w(I, w, u):
    ll = []
    for s in range(I.shape[0]):
        def nll(p):
            f = mc.f_ou_red(w, *p)
            return np.sum(np.log(f) + I[s] / f)
        best = None
        for l0 in (np.log(0.02), np.log(0.2)):
            r = minimize(nll, [l0, np.log(1.0), 0.0], method="L-BFGS-B",
                         bounds=[(np.log(1e-4), np.log(3.0)), (np.log(1e-4), np.log(30.0)), (-20, 20)])
            if best is None or r.fun < best.fun:
                best = r
        ll.append(best.x[0])
    return float(-np.polyfit(u, np.array(ll), 1)[0])


# ------------------------------------------------------------------ one window
def analyze_file(path):
    key = os.path.basename(path)[:-4]
    Z = np.load(path)
    I_all, K_all = Z["I"], Z["K"]
    rows = []
    for c, ch in enumerate(Z["chans"]):
        if not Z["chan_ok"][c]:
            continue
        r = dict(key=key, channel=str(ch))
        try:
            vb = K_all[c] >= 10
            nblk = len(vb)
            u = ((np.arange(nblk) + 0.5) / nblk - 0.5)[vb]
            I = I_all[c][vb][:, CFG["keep"]].astype(float)
            Kw = K_all[c][vb].astype(float)
            w = CFG["w"]
            Ibar = (I * Kw[:, None]).sum(0) / Kw.sum()
            mc.configure(0.98, 1, SEG)
            st = fit_stationary_w(Ibar, w, Kw.sum())
            switched = st["H"] >= 0.975
            if switched:
                mc.configure(1.45, 1, SEG)
                st = fit_stationary_w(Ibar, w, Kw.sum())
            r.update({f"st_{k}": v for k, v in st.items()})
            r.update(memtip_w(I, w, u, Kw, st))
            r["adaptive_switched"] = bool(switched)
            mc.configure(0.98, 1, SEG)
            r["mb_stat"] = morr_boers_w(I, w, u)
            g = Z["good"][c]
            t = np.arange(len(g))[g]
            r["tau_var"] = float(kendalltau(t, Z["segvar"][c][g])[0])
            r["tau_ac1"] = float(kendalltau(t, Z["segac"][c][g])[0])
            r["n_blocks"] = int(vb.sum())
            r["ok"] = True
        except Exception as e:  # record and continue
            r["ok"] = False
            r["error"] = repr(e)[:150]
        rows.append(r)
    return rows


def main():
    work, out_csv = sys.argv[1], sys.argv[2]
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    fmin = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    fmax = float(sys.argv[5]) if len(sys.argv) > 5 else 45.0
    ex = sys.argv[6] if len(sys.argv) > 6 else "5-15"
    excl = None if ex == "none" else tuple(float(v) for v in ex.split("-"))
    idx = pd.read_csv(os.path.join(work, "eeg_windows.csv"))
    keys = idx[idx.ok].key.tolist()
    done = set()
    if os.path.exists(out_csv):
        done = set(pd.read_csv(out_csv, usecols=["key"]).key)
    todo = [os.path.join(work, "eeg_windows", k + ".npz") for k in keys if k not in done]
    print(f"band {fmin}-{fmax} Hz, excluded {excl}; windows {len(keys)}, to do {len(todo)}, workers {n_workers}",
          flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(n_workers, initializer=init, initargs=(fmin, fmax, excl)) as exe:
        for i, rows in enumerate(exe.map(analyze_file, todo), 1):
            pd.DataFrame(rows).reindex(columns=COLS).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv),
                                                            index=False)
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} windows, {time.time() - t0:.0f} s", flush=True)
    print("finished")


if __name__ == "__main__":
    main()
