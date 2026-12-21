"""Download the Siena Scalp EEG Database (replication cohort for the EEG application).

Source: Detti P. Siena Scalp EEG Database v1.0.0, PhysioNet, doi:10.13026/5d4a-j060 (CC BY 4.0);
original publication: Detti, Vatti, Zabalo Manrique de Lara, Processes 2020, 8(7), 846.

Usage:
    python download_siena.py OUT_DIR [N_THREADS=2]

Fetches SHA256SUMS.txt and then every file it lists (about 20 GB), checking each against its
checksum. Resumable: rerun the same command after an interruption.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import download_chbmit as dl  # noqa: E402

dl.BASE = "https://physionet.org/files/siena-scalp-eeg/1.0.0/"


def main():
    out = sys.argv[1]
    n_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    os.makedirs(out, exist_ok=True)
    print(dl.fetch("SHA256SUMS.txt", out))
    sums = {}
    for ln in dl.read_lines(os.path.join(out, "SHA256SUMS.txt")):
        parts = ln.split()
        if len(parts) >= 2:
            sums[parts[-1].lstrip("*./")] = parts[0]
    want = sorted(sums)
    print(f"files to fetch: {len(want)}", flush=True)
    t0 = time.time(); total = 0; bad = []
    with ThreadPoolExecutor(n_threads) as ex:
        futs = [ex.submit(dl.fetch, w, out, sums[w]) for w in want]
        for i, fu in enumerate(futs, 1):
            rel, status, size = fu.result()
            total += size
            if status not in ("ok", "exists"):
                bad.append((rel, status))
            if i % 5 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} files, {total / 2**30:.1f} GB, {time.time() - t0:.0f} s", flush=True)
    print(f"finished: {len(want) - len(bad)} ok, {len(bad)} not fetched")
    for rel, status in bad:
        print("  ", rel, status)


if __name__ == "__main__":
    main()
