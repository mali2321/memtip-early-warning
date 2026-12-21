"""Remove a least-squares linear trend from every window.

Usage:
    python detrend_windows.py WINDOWS_NPZ OUT_NPZ

Tests whether the weak classical and Morr-Boers signal before IOH comes from MAP drifting
towards the threshold (a mean trend) rather than from slowing down. Missing samples stay missing.
"""
import sys

import numpy as np

W = np.load(sys.argv[1])
out = {}
for k in W.files:
    x = np.asarray(W[k], float)
    t = np.arange(len(x), dtype=float)
    ok = np.isfinite(x)
    b = np.polyfit(t[ok], x[ok], 1)
    out[k] = x - np.polyval(b, t)
np.savez_compressed(sys.argv[2], **out)
print(f"{len(out)} windows detrended -> {sys.argv[2]}")
