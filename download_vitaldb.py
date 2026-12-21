"""Download VitalDB numeric tracks for the MemTip pilot (intraoperative hypotension).

Cohort: all cases with an invasive arterial pressure numeric track (Solar8000/ART_MBP).
Tracks: arterial pressure (mean, systolic, diastolic), heart rate, and vasoactive
infusion rates (used later to exclude intervention segments).
Source: VitalDB open API (https://api.vitaldb.net), CC BY 4.0, no data use agreement.

Usage:
    python3 download_vitaldb.py [OUT_DIR]

OUT_DIR defaults to ./vitaldb_data. It receives cases.csv, trks.csv, labs.csv,
a tracks/ folder with one gzipped CSV per (case, track), and tracks/manifest.csv.
The script is resumable: files already downloaded are skipped.
Requirements: Python >= 3.8 and pandas.
"""
import os
import sys
import gzip
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "vitaldb_data"
TRACK_DIR = os.path.join(OUT_DIR, "tracks")
API = "https://api.vitaldb.net/"
TRACKS = [
    "Solar8000/ART_MBP", "Solar8000/ART_SBP", "Solar8000/ART_DBP", "Solar8000/HR",
    "Orchestra/PHEN_RATE", "Orchestra/NEPI_RATE", "Orchestra/EPI_RATE",
    "Orchestra/DOPA_RATE", "Orchestra/DOBU_RATE", "Orchestra/NTG_RATE",
    "Orchestra/VASO_RATE", "Orchestra/MRN_RATE",
]
N_WORKERS = 8


def get(url, retries=4):
    """Return the (decompressed) body of url, retrying on network errors."""
    err = ""
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "memtip-research"})
            data = urllib.request.urlopen(req, timeout=120).read()
            try:
                data = gzip.decompress(data)
            except OSError:
                pass
            return data
        except Exception as e:  # network error: back off and retry
            err = repr(e)[:200]
            time.sleep(2 ** k)
    raise RuntimeError(f"download failed: {url}: {err}")


def fetch_track(tid, path):
    """Download one track to a gzipped CSV; returns (ok, bytes or error text)."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True, os.path.getsize(path)
    try:
        data = get(API + tid)
    except RuntimeError as e:
        return False, str(e)
    with gzip.open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)
    return True, len(data)


def main():
    os.makedirs(TRACK_DIR, exist_ok=True)
    # 1. metadata tables
    for name in ["cases", "trks", "labs"]:
        p = os.path.join(OUT_DIR, name + ".csv")
        if not os.path.exists(p):
            with open(p, "wb") as f:
                f.write(get(API + name))
            print(f"saved {p}", flush=True)
    # 2. cohort and track list
    trks = pd.read_csv(os.path.join(OUT_DIR, "trks.csv"))
    cohort = set(trks.loc[trks.tname == "Solar8000/ART_MBP", "caseid"])
    jobs = trks[trks.caseid.isin(cohort) & trks.tname.isin(TRACKS)].copy()
    jobs["file"] = [os.path.join(TRACK_DIR, f"{c}__{t.replace('/', '_')}.csv.gz")
                    for c, t in zip(jobs.caseid, jobs.tname)]
    print(f"cohort cases: {len(cohort)}, track files: {len(jobs)}", flush=True)
    # 3. parallel download
    status = []
    t0 = time.time()
    with ThreadPoolExecutor(N_WORKERS) as ex:
        futs = {ex.submit(fetch_track, r.tid, r.file): r for r in jobs.itertuples()}
        for i, fu in enumerate(as_completed(futs), 1):
            r = futs[fu]
            ok, info = fu.result()
            status.append((r.caseid, r.tname, r.tid, os.path.basename(r.file), ok, info))
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)
    man = pd.DataFrame(status, columns=["caseid", "tname", "tid", "file", "ok", "info"])
    man.to_csv(os.path.join(TRACK_DIR, "manifest.csv"), index=False)
    print(f"finished: {man.ok.sum()} ok, {(~man.ok).sum()} failed, {time.time() - t0:.0f}s", flush=True)
    if (~man.ok).any():
        print("Some downloads failed; run the same command again to retry them.", flush=True)


if __name__ == "__main__":
    main()
