"""Download the CHB-MIT Scalp EEG Database subset for the EEG application.

Source: CHB-MIT Scalp EEG Database v1.0.0, PhysioNet, doi:10.13026/C2K01R
(open access, Open Data Commons Attribution License v1.0).

Usage:
    python download_chbmit.py OUT_DIR [N_THREADS=4] [N_INTERICTAL_PER_CASE=3]

Downloads RECORDS, RECORDS-WITH-SEIZURES, SUBJECT-INFO, SHA256SUMS.txt, each case's summary
file (seizure onset and end times), every EDF that contains a seizure, the EDF that precedes it
in the same case (pre-ictal context), and up to N interictal EDFs per case that are neither a
seizure file nor adjacent to one (random choice, seed 2026). Every EDF is checked against
SHA256SUMS.txt. Resumable: rerun the same command after an interruption.
"""
import hashlib
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://physionet.org/files/chbmit/1.0.0/"
UA = {"User-Agent": "memtip-replication/1.0"}


def fetch(rel, out_dir, sha=None, tries=4):
    dest = os.path.join(out_dir, rel)
    if os.path.exists(dest) and (sha is None or sha256(dest) == sha):
        return rel, "exists", os.path.getsize(dest)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    part = dest + ".part"
    for k in range(tries):
        try:
            req = urllib.request.Request(BASE + rel, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            if sha is not None and sha256(part) != sha:
                raise IOError("checksum mismatch")
            os.replace(part, dest)
            return rel, "ok", os.path.getsize(dest)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return rel, "missing (404)", 0
            err = e
        except Exception as e:  # network error or checksum mismatch: retry
            err = e
        time.sleep(5 * (k + 1))
    return rel, f"failed: {err!r}"[:120], 0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_lines(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def main():
    out = sys.argv[1]
    n_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    n_inter = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    os.makedirs(out, exist_ok=True)
    for rel in ("RECORDS", "RECORDS-WITH-SEIZURES", "SUBJECT-INFO", "SHA256SUMS.txt"):
        print(fetch(rel, out))
    records = read_lines(os.path.join(out, "RECORDS"))
    seiz = set(read_lines(os.path.join(out, "RECORDS-WITH-SEIZURES")))
    sums = {}
    for ln in read_lines(os.path.join(out, "SHA256SUMS.txt")):
        parts = ln.split()
        if len(parts) >= 2:
            sums[parts[-1].lstrip("*./")] = parts[0]

    by_case = {}
    for r in records:
        by_case.setdefault(r.split("/")[0], []).append(r)
    rng = random.Random(2026)
    want = []
    for case, files in sorted(by_case.items()):
        want.append(f"{case}/{case}-summary.txt")
        idx_seiz = [i for i, f in enumerate(files) if f in seiz]
        chosen = set()
        for i in idx_seiz:
            chosen.add(files[i])
            if i > 0:
                chosen.add(files[i - 1])
        adjacent = {j for i in idx_seiz for j in (i - 1, i, i + 1)}
        pool = [f for j, f in enumerate(files) if j not in adjacent]
        chosen.update(rng.sample(pool, min(n_inter, len(pool))))
        want += [f for f in files if f in chosen]
        want += [f + ".seizures" for f in files if f in seiz]
    edfs = [w for w in want if w.endswith(".edf")]
    print(f"cases: {len(by_case)}, EDF files to fetch: {len(edfs)} "
          f"(seizure files: {len(seiz)}); about {len(edfs) * 55 / 1024:.0f} GB at roughly 55 MB per file", flush=True)
    with open(os.path.join(out, "download_manifest.txt"), "w") as f:
        f.write("\n".join(want) + "\n")

    t0 = time.time(); total = 0; bad = []
    with ThreadPoolExecutor(n_threads) as ex:
        futs = [ex.submit(fetch, w, out, sums.get(w) if w.endswith(".edf") else None) for w in want]
        for i, fu in enumerate(futs, 1):
            rel, status, size = fu.result()
            total += size
            if status not in ("ok", "exists"):
                bad.append((rel, status))
            if i % 10 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} files, {total / 2**30:.1f} GB, {time.time() - t0:.0f} s", flush=True)
    print(f"finished: {len(want) - len(bad)} ok, {len(bad)} not fetched")
    for rel, status in bad:
        print("  ", rel, status)


if __name__ == "__main__":
    main()
