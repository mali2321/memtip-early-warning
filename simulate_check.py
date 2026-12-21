"""Step 7: verify the pipeline on simulated 30 min windows with known truth.

Usage:
    python simulate_check.py OUT_CSV [N_PER_SCENARIO] [N_WORKERS] [HMAX] [JMIN]

Scenarios (one sample = 2 s, window = 900 samples, segments of 128):
  S1 stable Markov:            alpha 1, H 0.5, t_c 5 samples
  S5 stable, memory drifts:    alpha 1, H 0.55 -> 0.90, t_c 5
  S7 tipping, Markov:          alpha 1, H 0.5, t_c 3 -> 12 (b1 = log 4 = 1.39)
  S8 stable, drifting forcing: alpha 1, H 1.2 (non-stationary forcing, as in VitalDB), t_c 5
HMAX and JMIN set the fitted model (defaults 0.98 and 1 = main analysis).
S1, S5 and S7 use the same random draws as before; S8 is drawn last.
Prints parameter recovery and the share of windows with z > 1.645 for each method.
"""
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memtip_core as mc  # noqa: E402

N = 900
L4 = np.log(4.0)


def s1(u):
    return dict(alpha=1.0, H=0.5, ltc=np.log(5.0), ls2=0.0)


def s5(u):
    return dict(alpha=1.0, H=0.55 + 0.35 * u, ltc=np.log(5.0), ls2=0.0)


def s7(u):
    return dict(alpha=1.0, H=0.5, ltc=np.log(3.0) + L4 * u, ls2=0.0)


def s8(u):
    return dict(alpha=1.0, H=1.2, ltc=np.log(5.0), ls2=0.0)


SCEN = {"S1 stable Markov": s1, "S5 stable, memory drifts": s5, "S7 tipping Markov": s7,
        "S8 stable, drifting forcing": s8}


def main():
    out_csv = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    hmax = float(sys.argv[4]) if len(sys.argv) > 4 else 0.98
    jmin = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    print(f"fitted model: HMAX={hmax}, JMIN={jmin}", flush=True)
    rng = np.random.default_rng(2026)
    rows = []
    for name, path in SCEN.items():
        # generation: c_H normalisation for H < 1, unit normalisation for the H > 1 scenario
        mc.UNIT_NORM = name.startswith("S8")
        X = mc.simulate_windows(path, N, reps, rng)
        mc.UNIT_NORM = False
        args = [(f"{name}|{i}", X[i], 128, 5000 + i) for i in range(reps)]
        with ProcessPoolExecutor(n_workers, initializer=mc.configure, initargs=(hmax, jmin, 128)) as ex:
            res = list(ex.map(mc.analyze_window, args))
        for r in res:
            r["scenario"] = name
        rows += res
        print(f"{name}: done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out_csv, index=False)
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, os.path.join(here, "summarize_simcheck.py"), out_csv], check=False)


if __name__ == "__main__":
    main()
