"""Feasibility of the propofol-induction natural experiment in VitalDB (no signal analysis).

Usage:
    python propofol_feasibility.py VITALDB_DIR EEG_DIR OUT_CSV [N_CASES=30]
    e.g. python propofol_feasibility.py ../vitaldb_data ../vitaldb_eeg output/propofol_feasibility.csv 30

Eligible cases have the tracks BIS/EEG1_WAV (frontal EEG, 128 Hz), BIS/BIS and Orchestra/PPF20_CE (propofol
effect-site concentration of the target-controlled infusion pump) in trks.csv. N_CASES of them (seed 2033)
are downloaded from the VitalDB API (https://api.vitaldb.net, CC BY 4.0) into EEG_DIR/tracks/.
For each case the script reports only timing and data-quality quantities, which are needed to write the
pre-registration: EEG minutes before the infusion starts, induction length (Ce > 0 until BIS first < 60),
share of valid EEG samples during induction, Ce at that time, and whether a 10 min maintenance window with
stable Ce (range < 0.3 ug/ml) and valid EEG exists at least 10 min later. No EEG spectrum is computed.
"""
import gzip
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

API = "https://api.vitaldb.net/"
EEG, BIS, CE = "BIS/EEG1_WAV", "BIS/BIS", "Orchestra/PPF20_CE"
FS = 128.0


def get(url, retries=4):
    err = ""
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "memtip-research"})
            data = urllib.request.urlopen(req, timeout=300).read()
            try:
                data = gzip.decompress(data)
            except OSError:
                pass
            return data
        except Exception as e:  # network error: back off and retry
            err = repr(e)[:200]
            time.sleep(2 ** k)
    raise RuntimeError(f"download failed: {url}: {err}")


def fetch(tid, path):
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        data = get(API + tid)
        with gzip.open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    return path


def read_track(path, wave=False):
    d = pd.read_csv(path)
    t = pd.to_numeric(d.iloc[:, 0], errors="coerce").values
    v = pd.to_numeric(d.iloc[:, 1], errors="coerce").values
    if wave and np.isnan(t).mean() > 0.5:  # time given only now and then: rebuild it from the sampling rate
        t0 = np.nanmin(t) if np.isfinite(t).any() else 0.0
        t = t0 + np.arange(len(v)) / FS
    ok = np.isfinite(t)
    return t[ok], v[ok]


def valid_share(t, v, a, b, vmax=400.0):
    k = (t >= a) & (t < b)
    if k.sum() == 0:
        return 0.0
    x = v[k]
    good = np.isfinite(x) & (np.abs(x) < vmax)
    return float(good.mean() * min(1.0, k.sum() / ((b - a) * FS)))


def one_case(cid, files):
    row = dict(caseid=cid)
    te, ve = read_track(files[EEG], wave=True)
    tb, vb = read_track(files[BIS])
    tc, vc = read_track(files[CE])
    row["eeg_fs_est"] = float(1.0 / np.median(np.diff(te))) if len(te) > 10 else np.nan
    pos = np.flatnonzero(np.isfinite(vc) & (vc > 0.05))
    if len(pos) == 0:
        row["note"] = "Ce never > 0"
        return row
    t_ce0 = tc[pos[0]]
    good_e = np.flatnonzero(np.isfinite(ve) & (ve != 0))
    t_eeg0 = te[good_e[0]] if len(good_e) else np.nan
    lowbis = np.flatnonzero((tb > t_ce0) & np.isfinite(vb) & (vb > 0) & (vb < 60))
    t_loc = tb[lowbis[0]] if len(lowbis) else np.nan
    row.update(t_ce_start=t_ce0, t_eeg_start=t_eeg0, t_bis60=t_loc,
               eeg_min_before_infusion=(t_ce0 - t_eeg0) / 60.0, induction_min=(t_loc - t_ce0) / 60.0,
               ce_at_bis60=float(np.interp(t_loc, tc, np.nan_to_num(vc))) if np.isfinite(t_loc) else np.nan)
    if np.isfinite(t_loc):
        row["eeg_valid_induction"] = valid_share(te, ve, t_ce0, t_loc)
        row["eeg_valid_5min_before"] = valid_share(te, ve, t_ce0 - 300, t_ce0)
        # maintenance: first 10 min window starting >= 10 min after BIS < 60 with stable Ce and valid EEG
        found = np.nan
        for a in np.arange(t_loc + 600, min(tc.max(), te.max()) - 600, 60):
            k = (tc >= a) & (tc < a + 600) & np.isfinite(vc)
            if k.sum() < 5 or np.ptp(vc[k]) >= 0.3:
                continue
            if valid_share(te, ve, a, a + 600) >= 0.9:
                found = (a - t_loc) / 60.0
                break
        row["maintenance_min_after_bis60"] = found
    return row


def main():
    vdir, edir, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    n_cases = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    trks = pd.read_csv(os.path.join(vdir, "trks.csv"))
    have = trks.groupby("caseid").tname.apply(set)
    elig = sorted(c for c, s in have.items() if EEG in s and BIS in s and CE in s)
    print(f"cases with {EEG}: {(trks.tname == EEG).sum()}, with {CE}: {(trks.tname == CE).sum()}, "
          f"with all three tracks: {len(elig)}", flush=True)
    if not elig:
        names = trks.tname[trks.tname.str.contains("BIS|PPF", regex=True)].value_counts().head(20)
        print("track names containing BIS or PPF:\n" + names.to_string())
        return
    cases = pd.read_csv(os.path.join(vdir, "cases.csv"))
    if "ane_type" in cases.columns:
        ga = set(cases.loc[cases.ane_type.astype(str).str.contains("General", case=False), "caseid"])
        elig = [c for c in elig if c in ga]
        print(f"  of these under general anaesthesia: {len(elig)}")
    pick = list(np.random.default_rng(2033).permutation(elig)[:n_cases])
    os.makedirs(os.path.join(edir, "tracks"), exist_ok=True)
    rows = []
    for i, cid in enumerate(pick, 1):
        files = {}
        try:
            for name in (EEG, BIS, CE):
                tid = trks.loc[(trks.caseid == cid) & (trks.tname == name), "tid"].iloc[0]
                files[name] = fetch(tid, os.path.join(edir, "tracks", f"{cid}__{name.replace('/', '_')}.csv.gz"))
            rows.append(one_case(int(cid), files))
        except Exception as e:  # keep going; record the failure
            rows.append(dict(caseid=int(cid), note=repr(e)[:150]))
        print(f"  {i}/{len(pick)} case {cid}: done", flush=True)
    d = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    d.to_csv(out_csv, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["caseid", "eeg_fs_est", "eeg_min_before_infusion", "induction_min", "ce_at_bis60", "eeg_valid_5min_before",
            "eeg_valid_induction", "maintenance_min_after_bis60", "note"]
    print(d[[c for c in show if c in d.columns]].round(2).to_string(index=False))
    if "induction_min" in d.columns:
        ok = ((d.eeg_min_before_infusion >= 1) & (d.induction_min >= 2) & (d.eeg_valid_induction >= 0.9))
        print(f"\nEEG >= 1 min before infusion, induction >= 2 min, valid EEG >= 90% during induction: "
              f"{int(ok.sum())} of {len(d)}")
        print(f"  ... and a stable-Ce maintenance window: {int((ok & d.maintenance_min_after_bis60.notna()).sum())}")
        print("induction minutes, quartiles:", np.nanpercentile(d.induction_min, [25, 50, 75]).round(1))


if __name__ == "__main__":
    main()
