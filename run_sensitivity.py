"""Sensitivity analysis A: per-window analyses under an extended model.

Usage:
    python run_sensitivity.py WINDOWS_NPZ OUT_CSV HMAX JMIN [SEG_LEN] [N_WORKERS]

HMAX: upper bound of H (0.98 = main analysis; 1.45 allows a non-stationary forcing).
JMIN: lowest Fourier index kept per segment (1 = all; 3 drops periods longer than
      about SEG_LEN / 2.5 samples, i.e. the slow drift). Applied to MemTip and Morr-Boers.
Resumable, like run_windows.py.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memtip_core as mc  # noqa: E402


def main():
    win_path, out_csv = sys.argv[1], sys.argv[2]
    hmax, jmin = float(sys.argv[3]), int(sys.argv[4])
    seg_len = int(sys.argv[5]) if len(sys.argv) > 5 else 128
    n_workers = int(sys.argv[6]) if len(sys.argv) > 6 else max(1, (os.cpu_count() or 2) - 1)
    W = np.load(win_path)
    keys = list(W.keys())
    done = set()
    if os.path.exists(out_csv):
        done = set(pd.read_csv(out_csv)["key"].astype(str))
    todo = [k for k in keys if k not in done]
    print(f"HMAX={hmax}, JMIN={jmin}; windows: {len(keys)}, done: {len(done)}, to do: {len(todo)}, "
          f"workers: {n_workers}", flush=True)
    args = [(k, W[k], seg_len, 1000 + keys.index(k)) for k in todo]
    chunk = 40
    t0 = time.time()
    with ProcessPoolExecutor(n_workers, initializer=mc.configure, initargs=(hmax, jmin, seg_len)) as ex:
        for s in range(0, len(args), chunk):
            res = list(ex.map(mc.analyze_window, args[s:s + chunk]))
            pd.DataFrame(res).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
            print(f"{min(s + chunk, len(args))}/{len(args)} done, {time.time() - t0:.0f} s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
