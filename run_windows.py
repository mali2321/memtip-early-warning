"""Step 3-5: per-window analyses (stationary fit, MemTip, Morr-Boers, classical EWS).

Usage:
    python run_windows.py WINDOWS_NPZ OUT_CSV [SEG_LEN] [N_WORKERS]

SEG_LEN defaults to 128 samples (4.3 min at 2 s). Resumable: windows already in
OUT_CSV are skipped; results are appended every 40 windows.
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
    seg_len = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    n_workers = int(sys.argv[4]) if len(sys.argv) > 4 else max(1, (os.cpu_count() or 2) - 1)
    W = np.load(win_path)
    keys = list(W.keys())
    done = set()
    if os.path.exists(out_csv):
        done = set(pd.read_csv(out_csv)["key"].astype(str))
    todo = [k for k in keys if k not in done]
    print(f"windows: {len(keys)}, already done: {len(done)}, to do: {len(todo)}, workers: {n_workers}", flush=True)
    args = [(k, W[k], seg_len, 1000 + keys.index(k)) for k in todo]
    chunk = 40
    t0 = time.time()
    with ProcessPoolExecutor(n_workers) as ex:
        for s in range(0, len(args), chunk):
            res = list(ex.map(mc.analyze_window, args[s:s + chunk]))
            pd.DataFrame(res).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
            print(f"{min(s + chunk, len(args))}/{len(args)} done, {time.time() - t0:.0f} s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
