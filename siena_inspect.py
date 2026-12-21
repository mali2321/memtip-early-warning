"""Inspect the Siena Scalp EEG files before building the replication windows (reads headers only).

Usage:
    python siena_inspect.py DATA_DIR

Prints, for every EDF: start date and time from the header, duration, sampling rate and channel labels;
and, for every patient, the seizure onsets and ends parsed from Seizures-list-PNxx.txt.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eeg_build as eb  # noqa: E402

TIME = r"(\d{1,2})\s*[.:]\s*(\d{2})\s*[.:]\s*(\d{2})"


def header_start(path):
    with open(path, "rb") as f:
        h = f.read(256)
    return h[168:176].decode("latin-1").strip(), h[176:184].decode("latin-1").strip()


def parse_list(path):
    txt = open(path, encoding="latin-1").read()
    out = []
    for blk in re.split(r"\n\s*\n\s*\n", txt):
        fm = re.search(r"File name:\s*(\S+)", blk)
        st = re.search(r"(?:Seizure\s+)?[Ss]tart time:\s*" + TIME, blk)
        en = re.search(r"(?:Seizure\s+)?[Ee]nd time:\s*" + TIME, blk)
        if st and "Registration" not in blk[max(0, st.start() - 14):st.start()]:
            out.append(dict(file=fm.group(1) if fm else "?", start=":".join(st.groups()),
                            end=":".join(en.groups()) if en else "?"))
    return out


def main():
    root = sys.argv[1]
    for pn in sorted(d for d in os.listdir(root) if d.startswith("PN")):
        print(f"\n===== {pn}")
        for fn in sorted(f for f in os.listdir(os.path.join(root, pn)) if f.endswith(".edf")):
            p = os.path.join(root, pn, fn)
            h = eb.edf_header(p)
            d, t = header_start(p)
            fs = h["spr"][0] / h["dur"]
            print(f"{fn}: start {d} {t}, {h['nrec'] * h['dur'] / 3600:.2f} h, fs {fs:g}, "
                  f"{h['ns']} signals: {', '.join(h['labels'])}")
        lp = os.path.join(root, pn, f"Seizures-list-{pn}.txt")
        if os.path.exists(lp):
            for s in parse_list(lp):
                print(f"   seizure: file {s['file']}, start {s['start']}, end {s['end']}")


if __name__ == "__main__":
    main()
