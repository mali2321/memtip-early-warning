"""EEG application, step 1: pre-ictal and interictal windows from CHB-MIT.

Usage:
    python eeg_build.py DATA_DIR WORK_DIR [N_WORKERS]

Definitions (all fixed in advance):
  channels   the 18 standard bipolar double-banana derivations; a file lacking any of them is skipped
  seizures   'leading' seizures only: at least 90 min after the end of the previous seizure of the case
  pre-ictal  30 min ending 60 s before seizure onset (same lead as the VitalDB analysis)
  interictal 30 min windows (two per file at most) from downloaded seizure-free files, with every
             sample at least 2 h from any seizure of the case
  coverage   a window may span consecutive files if the gap between them is at most 10 s
  segments   2 s (512 samples at 256 Hz), Hann taper; 30 segments are averaged into 1 min blocks
  artefacts  a segment is bad if its peak-to-peak amplitude exceeds 800 uV or its SD is below 1 uV;
             a block needs >= 10 good segments, a channel >= 24 valid blocks, a window >= 12 channels
Each channel is winsorized at median +- CLIP_K * 1.4826 * MAD over its good segments (version 2 default,
CLIP_K = 4; MEMTIP_CLIP_K=0 reproduces version 1) and scaled by its SD over good samples before the
periodograms and the per-segment statistics. Artefact flags are computed on the unclipped signal.
Writes WORK_DIR/eeg_windows/<key>.npz and WORK_DIR/eeg_windows.csv.
"""
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

FS = 256
SEG = 512
BLK = 30
WIN_S = 1800
LEAD_S = 60
GAP_OK = 10.0
LEADING_GAP = 90 * 60
INTER_DIST = 2 * 3600
CLIP_K = float(os.environ.get("MEMTIP_CLIP_K", "4"))
STD18 = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4",
         "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ"]


# ------------------------------------------------------------------ EDF
def edf_header(path):
    with open(path, "rb") as f:
        h = f.read(256)
        ns = int(h[252:256].decode().strip())
        nrec = int(h[236:244].decode().strip())
        dur = float(h[244:252].decode().strip())
        hh = f.read(256 * ns).decode("latin-1")

    def field(off, width):
        return [hh[off + i * width: off + (i + 1) * width].strip() for i in range(ns)]

    labels = field(0, 16)
    o = 16 * ns + 80 * ns + 8 * ns
    pmin = np.array(field(o, 8), float); o += 8 * ns
    pmax = np.array(field(o, 8), float); o += 8 * ns
    dmin = np.array(field(o, 8), float); o += 8 * ns
    dmax = np.array(field(o, 8), float); o += 8 * ns + 80 * ns
    spr = np.array(field(o, 8), int)
    return dict(ns=ns, nrec=nrec, dur=dur, labels=labels, pmin=pmin, pmax=pmax, dmin=dmin, dmax=dmax,
                spr=spr, hdr_bytes=256 * (ns + 1))


def edf_read(path, chans, t0, t1):
    """Physical signals (uV) of the named channels between t0 and t1 seconds from file start."""
    h = edf_header(path)
    idx = []
    # duplicated derivations carry a suffix such as T8-P8-0; strip it
    up = [re.sub(r"-\d+$", "", lab.upper()) for lab in h["labels"]]
    for c in chans:
        if c not in up:
            return None
        idx.append(up.index(c))
    spr = h["spr"]
    if np.any(spr[idx] != FS * h["dur"]):
        return None
    rec_len = int(spr.sum())
    r0 = int(np.floor(t0 / h["dur"])); r1 = int(np.ceil(t1 / h["dur"]))
    r1 = min(r1, h["nrec"])
    if r1 <= r0:
        return None
    with open(path, "rb") as f:
        f.seek(h["hdr_bytes"] + r0 * rec_len * 2)
        raw = np.fromfile(f, dtype="<i2", count=(r1 - r0) * rec_len)
    raw = raw[: (raw.size // rec_len) * rec_len].reshape(-1, rec_len)
    offs = np.concatenate([[0], np.cumsum(spr)])
    out = []
    for i in idx:
        d = raw[:, offs[i]:offs[i + 1]].reshape(-1).astype(float)
        g = (h["pmax"][i] - h["pmin"][i]) / (h["dmax"][i] - h["dmin"][i])
        out.append((d - h["dmin"][i]) * g + h["pmin"][i])
    X = np.vstack(out)
    a = int(round((t0 - r0 * h["dur"]) * FS)); b = a + int(round((t1 - t0) * FS))
    return X[:, a:b]


# ------------------------------------------------------------------ summary files
def hms(s):
    p = [int(v) for v in s.strip().split(":")]
    return p[0] * 3600 + p[1] * 60 + p[2]


def parse_summary(path):
    """Files in order with absolute start/end (s) and absolute seizure intervals."""
    txt = open(path, encoding="latin-1").read()
    files = []
    for blk in re.split(r"\n\s*\n", txt):
        m = re.search(r"File Name:\s*(\S+)", blk)
        if not m:
            continue
        st = re.search(r"File Start Time:\s*([\d:]+)", blk)
        en = re.search(r"File End Time:\s*([\d:]+)", blk)
        if not st or not en:
            continue
        on = [int(v) for v in re.findall(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", blk)]
        off = [int(v) for v in re.findall(r"Seizure\s*\d*\s*End Time:\s*(\d+)", blk)]
        files.append(dict(name=m.group(1), s=hms(st.group(1)), e=hms(en.group(1)), sz=list(zip(on, off))))
    day = 0; prev_end = None
    for f in files:
        s = f["s"] + day
        if prev_end is not None and s < prev_end - 6 * 3600:
            day += 86400; s += 86400
        e = f["e"] + day
        if e < s:
            e += 86400
        f["abs_s"], f["abs_e"] = s, e
        f["abs_sz"] = [(s + a, s + b) for a, b in f["sz"]]
        prev_end = e
    return files


# ------------------------------------------------------------------ window features
def window_features(X):
    """X: (18, WIN_S*FS) uV. Returns block-averaged periodograms and per-segment statistics."""
    nseg = X.shape[1] // SEG
    Y = X[:, : nseg * SEG].reshape(X.shape[0], nseg, SEG)
    ptp = Y.max(2) - Y.min(2)
    sd = Y.std(2)
    good = (ptp <= 800) & (sd >= 1)
    if CLIP_K > 0:  # winsorize each channel using its good segments only
        Y = Y.astype(float)  # copy: X is left unchanged
        for c in range(Y.shape[0]):
            if good[c].any():
                v = Y[c][good[c]]
                med = np.median(v)
                mad = 1.4826 * np.median(np.abs(v - med))
                if mad > 0:
                    np.clip(Y[c], med - CLIP_K * mad, med + CLIP_K * mad, out=Y[c])
    lag = 8  # 31 ms at 256 Hz
    Yc = Y - Y.mean(2, keepdims=True)
    segvar = (Yc ** 2).mean(2)
    segac = (Yc[:, :, lag:] * Yc[:, :, :-lag]).mean(2) / np.maximum(segvar, 1e-12)
    tap = np.hanning(SEG)
    nblk = nseg // BLK
    I = np.full((X.shape[0], nblk, SEG // 2 - 1), np.nan, np.float32)
    K = np.zeros((X.shape[0], nblk), int)
    for c in range(X.shape[0]):
        if good[c].sum() < 10:
            continue
        scale = np.sqrt(np.mean(segvar[c, good[c]]))
        F = np.fft.rfft(Yc[c] / scale * tap, axis=1)[:, 1:SEG // 2]
        P = np.abs(F) ** 2 / (2 * np.pi * np.sum(tap ** 2))
        for b in range(nblk):
            gb = good[c, b * BLK:(b + 1) * BLK]
            K[c, b] = gb.sum()
            if K[c, b] > 0:
                I[c, b] = P[b * BLK:(b + 1) * BLK][gb].mean(0)
    return I, K, segvar.astype(np.float32), segac.astype(np.float32), good


def build_one(task):
    key, case, kind, pieces, out_path = task
    try:
        parts = []
        for path, t0, t1 in pieces:
            X = edf_read(path, STD18, t0, t1)
            if X is None:
                return dict(key=key, ok=False, reason="channels or read")
            parts.append(X)
        X = np.hstack(parts)
        if X.shape[1] < WIN_S * FS * 0.98:
            return dict(key=key, ok=False, reason="short")
        X = X[:, : WIN_S * FS]
        I, K, sv, sa, good = window_features(X)
        chan_ok = (K >= 10).sum(1) >= 24
        if chan_ok.sum() < 12:
            return dict(key=key, ok=False, reason="artefacts")
        np.savez_compressed(out_path, I=I, K=K, segvar=sv, segac=sa, good=good, chan_ok=chan_ok,
                            chans=np.array(STD18))
        return dict(key=key, ok=True, reason="", n_chan=int(chan_ok.sum()),
                    good_share=float(good[chan_ok].mean()))
    except Exception as e:  # record and continue
        return dict(key=key, ok=False, reason=repr(e)[:150])


def pieces_for(files_dl, a, b, data_dir, case):
    """File pieces covering absolute interval [a, b), or None if not covered."""
    out = []; t = a
    for f in files_dl:
        if f["abs_e"] <= t or f["abs_s"] >= b:
            continue
        if f["abs_s"] > t + GAP_OK:
            return None
        s0 = max(t, f["abs_s"]) - f["abs_s"]; s1 = min(b, f["abs_e"]) - f["abs_s"]
        out.append((os.path.join(data_dir, case, f["name"]), s0, s1))
        t = f["abs_s"] + s1
        if t >= b - 1e-6:
            return out
    return None


def main():
    data_dir, work = sys.argv[1], sys.argv[2]
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    out_dir = os.path.join(work, "eeg_windows")
    os.makedirs(out_dir, exist_ok=True)
    tasks, meta = [], []
    for case in sorted(d for d in os.listdir(data_dir) if d.startswith("chb")):
        sp = os.path.join(data_dir, case, f"{case}-summary.txt")
        if not os.path.exists(sp):
            continue
        files = parse_summary(sp)
        dl = [f for f in files if os.path.exists(os.path.join(data_dir, case, f["name"]))]
        allsz = sorted(z for f in files for z in f["abs_sz"])
        # pre-ictal windows of leading seizures
        prev_end = -np.inf
        for k, (on, off) in enumerate(allsz):
            if on - prev_end >= LEADING_GAP:
                b = on - LEAD_S; a = b - WIN_S
                pcs = pieces_for(dl, a, b, data_dir, case)
                if pcs:
                    key = f"{case}_pre{k:02d}"
                    tasks.append((key, case, "preictal", pcs, os.path.join(out_dir, key + ".npz")))
                    meta.append(dict(key=key, case=case, group="preictal", onset_abs=on))
            prev_end = max(prev_end, off)
        # interictal windows
        for f in dl:
            if f["sz"]:
                continue
            for j in range(2):
                a = f["abs_s"] + j * WIN_S; b = a + WIN_S
                if b > f["abs_e"]:
                    break
                if any(not (b + INTER_DIST <= s or a - INTER_DIST >= e) for s, e in allsz):
                    continue
                key = f"{case}_int_{f['name'][:-4]}_{j}"
                tasks.append((key, case, "interictal", [(os.path.join(data_dir, case, f["name"]),
                                                         j * WIN_S, (j + 1) * WIN_S)],
                              os.path.join(out_dir, key + ".npz")))
                meta.append(dict(key=key, case=case, group="interictal", onset_abs=np.nan))
    print(f"candidate windows: {len(tasks)} "
          f"({sum(m['group'] == 'preictal' for m in meta)} pre-ictal)", flush=True)
    with ProcessPoolExecutor(n_workers) as ex:
        res = list(ex.map(build_one, tasks, chunksize=2))
    d = pd.DataFrame(meta).merge(pd.DataFrame(res), on="key")
    d.to_csv(os.path.join(work, "eeg_windows.csv"), index=False)
    print(d.groupby(["group", "ok"]).size().to_string())
    print("reasons for exclusion:\n", d[~d.ok].reason.value_counts().to_string())
    print("usable windows per case:\n", d[d.ok].groupby(["case", "group"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
