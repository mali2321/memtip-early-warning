"""Replication cohort: pre-ictal and interictal windows from the Siena Scalp EEG Database.

Usage:
    python siena_build.py DATA_DIR WORK_DIR [N_WORKERS]

Writes WORK_DIR/eeg_windows/<key>.npz and WORK_DIR/eeg_windows.csv in the same format as
eeg_build.py, so that eeg_analyze.py, eeg_compare.py and eeg_levels.py run unchanged on WORK_DIR.

Differences from the CHB-MIT build, forced by the data:
  - signals are monopolar at 512 Hz: the 18 double-banana derivations are formed by subtraction
    (T3/T4/T5/T6 = T7/T8/P7/P8) and resampled to 256 Hz (polyphase, anti-alias filter);
  - header dates are anonymised, so the order of files is unknown: seizure distances are computed
    within each file, from the header start time and the clock times of the seizure list;
  - all non-overlapping interictal windows of a file are used (every sample >= 2 h from any
    seizure of that file).
Pre-ictal: 30 min ending 60 s before the earliest annotated onset (clinical or electrical) of a seizure
that starts >= 90 min after the end of the previous seizure in the same file.
"""
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eeg_build as eb  # noqa: E402

FS_IN = 512
TIME = re.compile(r"(\d{1,2})\s*[.:]\s*(\d{2})\s*[.:]\s*(\d{2})")
PAIRS = [("FP1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"), ("FP1", "F3"), ("F3", "C3"), ("C3", "P3"),
         ("P3", "O1"), ("FP2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"), ("FP2", "F8"), ("F8", "T4"),
         ("T4", "T6"), ("T6", "O2"), ("FZ", "CZ"), ("CZ", "PZ")]


def secs(m):
    h, mi, s = (int(v) for v in m.groups())
    return h * 3600 + mi * 60 + s


def header_info(path):
    with open(path, "rb") as f:
        h = f.read(256)
    t = TIME.search(h[176:184].decode("latin-1"))
    info = eb.edf_header(path)
    return secs(t), info


def parse_list(path):
    """[(file name or None, onset clock s, end clock s)]; the earliest time on a start line is the onset."""
    out, cur, pending = [], None, None
    for line in open(path, encoding="latin-1"):
        fm = re.search(r"File name:\s*(\S+)", line)
        if fm:
            cur = fm.group(1)
            continue
        if re.search(r"registration", line, re.I):
            continue
        times = [secs(m) for m in TIME.finditer(line)]
        if not times:
            continue
        if re.search(r"start\s*time", line, re.I):
            pending = min(times)
        elif re.search(r"end\s*time", line, re.I) and pending is not None:
            out.append((cur, pending, times[0]))
            pending = None
    return out


def read_bipolar(path, info, t0, t1):
    labels = [re.sub(r"^EEG\s+", "", lab).upper() for lab in info["labels"]]
    need = sorted({c for p in PAIRS for c in p})
    idx = {}
    for c in need:
        if c not in labels:
            return None
        idx[c] = labels.index(c)
    spr = info["spr"]
    if any(spr[i] != FS_IN * info["dur"] for i in idx.values()):
        return None
    rec_len = int(spr.sum())
    r0 = int(np.floor(t0 / info["dur"])); r1 = min(int(np.ceil(t1 / info["dur"])), info["nrec"])
    with open(path, "rb") as f:
        f.seek(info["hdr_bytes"] + r0 * rec_len * 2)
        raw = np.fromfile(f, dtype="<i2", count=(r1 - r0) * rec_len)
    raw = raw[: (raw.size // rec_len) * rec_len].reshape(-1, rec_len)
    offs = np.concatenate([[0], np.cumsum(spr)])
    mono = {}
    for c, i in idx.items():
        d = raw[:, offs[i]:offs[i + 1]].reshape(-1).astype(float)
        g = (info["pmax"][i] - info["pmin"][i]) / (info["dmax"][i] - info["dmin"][i])
        mono[c] = (d - info["dmin"][i]) * g + info["pmin"][i]
    a = int(round((t0 - r0 * info["dur"]) * FS_IN)); b = a + int(round((t1 - t0) * FS_IN))
    X = np.vstack([mono[p][a:b] - mono[q][a:b] for p, q in PAIRS])
    return resample_poly(X, 1, 2, axis=1)


def build_one(task):
    key, path, t0, t1, out_path = task
    try:
        _, info = header_info(path)
        X = read_bipolar(path, info, t0, t1)
        if X is None:
            return dict(key=key, ok=False, reason="channels or read")
        if X.shape[1] < eb.WIN_S * eb.FS * 0.98:
            return dict(key=key, ok=False, reason="short")
        X = X[:, : eb.WIN_S * eb.FS]
        I, K, sv, sa, good = eb.window_features(X)
        chan_ok = (K >= 10).sum(1) >= 24
        if chan_ok.sum() < 12:
            return dict(key=key, ok=False, reason="artefacts")
        np.savez_compressed(out_path, I=I, K=K, segvar=sv, segac=sa, good=good, chan_ok=chan_ok,
                            chans=np.array(eb.STD18))
        return dict(key=key, ok=True, reason="", n_chan=int(chan_ok.sum()), good_share=float(good[chan_ok].mean()))
    except Exception as e:  # record and continue
        return dict(key=key, ok=False, reason=repr(e)[:150])


def main():
    root, work = sys.argv[1], sys.argv[2]
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    out_dir = os.path.join(work, "eeg_windows")
    os.makedirs(out_dir, exist_ok=True)
    tasks, meta, sz_log = [], [], []
    for pn in sorted(d for d in os.listdir(root) if d.startswith("PN")):
        files = {}
        for fn in sorted(f for f in os.listdir(os.path.join(root, pn)) if f.endswith(".edf")):
            p = os.path.join(root, pn, fn)
            st, info = header_info(p)
            files[fn] = dict(path=p, start=st, dur=info["nrec"] * info["dur"])
        lp = os.path.join(root, pn, f"Seizures-list-{pn}.txt")
        seiz = {fn: [] for fn in files}
        for name, on, off in (parse_list(lp) if os.path.exists(lp) else []):
            cands = ([name] if name in files else []) + [f for f in files if f != name]
            for fn in cands:
                o = (on - files[fn]["start"]) % 86400
                e = (off - files[fn]["start"]) % 86400
                if o <= files[fn]["dur"]:
                    seiz[fn].append((o, max(e, o)))
                    sz_log.append(dict(case=pn, file=fn, listed_file=name, onset_offset_s=o))
                    break
            else:
                sz_log.append(dict(case=pn, file=None, listed_file=name, onset_offset_s=np.nan))
        for fn, f in files.items():
            ss = sorted(seiz[fn])
            prev_end = -np.inf
            for k, (o, e) in enumerate(ss):
                b = o - eb.LEAD_S; a = b - eb.WIN_S
                if o - prev_end >= eb.LEADING_GAP and a >= 0:
                    key = f"{pn}_{fn[:-4]}_pre{k:02d}"
                    tasks.append((key, f["path"], a, b, os.path.join(out_dir, key + ".npz")))
                    meta.append(dict(key=key, case=pn, group="preictal", clock_h=((f["start"] + a) % 86400) / 3600))
                prev_end = max(prev_end, e)
            j = 0
            while (j + 1) * eb.WIN_S <= f["dur"]:
                a, b = j * eb.WIN_S, (j + 1) * eb.WIN_S
                if all(b + eb.INTER_DIST <= o or a - eb.INTER_DIST >= e for o, e in ss):
                    key = f"{pn}_{fn[:-4]}_int{j:02d}"
                    tasks.append((key, f["path"], a, b, os.path.join(out_dir, key + ".npz")))
                    meta.append(dict(key=key, case=pn, group="interictal", clock_h=((f["start"] + a) % 86400) / 3600))
                j += 1
    sl = pd.DataFrame(sz_log)
    sl.to_csv(os.path.join(work, "siena_seizures_parsed.csv"), index=False)
    print(f"seizures parsed: {len(sl)}, placed in a file: {int(sl.file.notna().sum())}")
    print(f"candidate windows: {len(tasks)} ({sum(m['group'] == 'preictal' for m in meta)} pre-ictal)", flush=True)
    with ProcessPoolExecutor(n_workers) as ex:
        res = list(ex.map(build_one, tasks, chunksize=1))
    d = pd.DataFrame(meta).merge(pd.DataFrame(res), on="key")
    d.to_csv(os.path.join(work, "eeg_windows.csv"), index=False)
    print(d.groupby(["group", "ok"]).size().to_string())
    if (~d.ok).any():
        print("reasons for exclusion:\n", d[~d.ok].reason.value_counts().to_string())
    print("usable windows per case:\n", d[d.ok].groupby(["case", "group"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
