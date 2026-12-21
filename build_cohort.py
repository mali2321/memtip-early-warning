"""Step 1-2: clean arterial pressure series and build event / control windows.

Usage:
    python build_cohort.py DATA_DIR WORK_DIR [N_WORKERS]

DATA_DIR: folder written by download_vitaldb.py (cases.csv, trks.csv, tracks/).
WORK_DIR: receives clean/ (one npz per case), clean_info.csv,
          windows30.npz, windows60.npz and vitaldb_pilot_cohort.csv.

Definitions (see the analysis plan):
- MAP cleaning: keep 20-200 mmHg, drop jumps > 40 mmHg from the last kept value
  within 10 s, regular 2 s grid, gaps > 10 s left missing.
- IOH: MAP < 65 mmHg for >= 60 s. Only the first episode counts.
- Window: W minutes ending 1 min before IOH onset; the first 15 min of the record
  are an induction buffer, so onset must be >= 15 + W + 1 min after record start.
- Controls: no IOH anywhere; window end drawn from the IOH onset-time distribution
  (seed 2026) so that event and control windows sit at similar times.
- Excluded: > 5 % missing samples in the window, or any vasoactive infusion rate > 0
  in the window. Remaining gaps are filled by linear interpolation.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memtip_core as mc  # noqa: E402

STEP_S = 2.0
LEAD_S = 60.0
BUFFER_S = 900.0
MAX_NAN = 0.05
SEED = 2026


def clean_one(args):
    cid, track_dir, clean_dir = args
    tg, vg = mc.load_clean_map(os.path.join(track_dir, f"{cid}__Solar8000_ART_MBP.csv.gz"))
    if tg is None:
        return dict(caseid=cid)
    np.savez_compressed(os.path.join(clean_dir, f"{cid}.npz"), t=tg, v=vg)
    return dict(caseid=cid, t0=tg[0], t_end=tg[-1], onset=mc.first_ioh(tg, vg),
                nan_frac=float(np.isnan(vg).mean()))


def infusion_on(cid, a, b, inf_tracks, track_dir):
    """True if any vasoactive infusion rate > 0 between times a and b (seconds)."""
    for f in inf_tracks.loc[inf_tracks.caseid == cid, "file"]:
        d = pd.read_csv(os.path.join(track_dir, f))
        d.columns = ["t", "r"]
        d = d.dropna()
        before = d[d.t <= a].tail(1)
        inside = d[(d.t > a) & (d.t <= b)]
        if (before.r > 0).any() or (inside.r > 0).any():
            return True
    return False


def build(info, w_min, clean_dir, inf_tracks, track_dir, rng):
    n = int(w_min * 60 / STEP_S)
    rows, wins = [], {}
    for r in info.itertuples():
        rec = dict(caseid=r.caseid, window_min=w_min, group="", reason="")
        if pd.isna(r.t0):
            rec.update(group="excluded", reason="no valid MAP")
        elif not pd.isna(r.onset):
            off = r.onset - r.t0
            if off < BUFFER_S + n * STEP_S + LEAD_S:
                rec.update(group="excluded", reason="first IOH too early")
            else:
                end = r.onset - LEAD_S
                rec.update(group="IOH", win_start=end - n * STEP_S, win_end=end, onset_offset_s=off)
        else:
            rec.update(group="pending_control")
        rows.append(rec)
    rows = pd.DataFrame(rows)
    offs = rows.loc[rows.group == "IOH", "onset_offset_s"].values
    inf = info.set_index("caseid")
    for i in rows.index[rows.group == "pending_control"]:
        r = inf.loc[rows.at[i, "caseid"]]
        cand = offs[offs <= r.t_end - r.t0]
        if len(cand) == 0:
            rows.loc[i, ["group", "reason"]] = ["excluded", "control record too short"]
            continue
        off = rng.choice(cand)
        end = r.t0 + off - LEAD_S
        rows.loc[i, ["group", "win_start", "win_end", "onset_offset_s"]] = ["control", end - n * STEP_S, end, off]
    for i in rows.index[rows.group.isin(["IOH", "control"])]:
        cid = rows.at[i, "caseid"]
        a, b = rows.at[i, "win_start"], rows.at[i, "win_end"]
        z = np.load(os.path.join(clean_dir, f"{cid}.npz"))
        t, v = z["t"], z["v"]
        x = v[(t >= a) & (t < b)]
        if len(x) < n:
            rows.loc[i, ["group", "reason"]] = ["excluded", "window outside record"]
            continue
        x = x[:n]
        nanf = np.isnan(x).mean()
        if nanf > MAX_NAN:
            rows.loc[i, ["group", "reason"]] = ["excluded", "window >5% missing"]
            continue
        if infusion_on(cid, a, b, inf_tracks, track_dir):
            rows.loc[i, ["group", "reason"]] = ["excluded", "vasoactive infusion in window"]
            continue
        if nanf > 0:
            idx = np.arange(n)
            ok = ~np.isnan(x)
            x = np.interp(idx, idx[ok], x[ok])
        rows.loc[i, "nan_frac"] = nanf
        wins[str(cid)] = x
    return rows, wins


def main():
    data_dir, work_dir = sys.argv[1], sys.argv[2]
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    track_dir = os.path.join(data_dir, "tracks")
    clean_dir = os.path.join(work_dir, "clean")
    os.makedirs(clean_dir, exist_ok=True)
    man = pd.read_csv(os.path.join(track_dir, "manifest.csv"))
    cids = sorted(man.loc[man.tname == "Solar8000/ART_MBP", "caseid"].unique())
    print(f"cleaning {len(cids)} cases with {n_workers} workers", flush=True)
    with ProcessPoolExecutor(n_workers) as ex:
        info = pd.DataFrame(list(ex.map(clean_one, [(c, track_dir, clean_dir) for c in cids], chunksize=40)))
    info.to_csv(os.path.join(work_dir, "clean_info.csv"), index=False)
    print(f"usable MAP: {info.t0.notna().sum()}, with IOH: {info.onset.notna().sum()}", flush=True)
    inf_tracks = man[man.tname.str.contains("_RATE")]
    rng = np.random.default_rng(SEED)
    cohorts = []
    for w_min in (30, 60):
        rows, wins = build(info, w_min, clean_dir, inf_tracks, track_dir, rng)
        np.savez_compressed(os.path.join(work_dir, f"windows{w_min}.npz"), **wins)
        cohorts.append(rows)
        print(f"{w_min} min windows:", rows.group.value_counts().to_dict(), flush=True)
        print("  exclusions:", rows.loc[rows.group == "excluded", "reason"].value_counts().to_dict(), flush=True)
    pd.concat(cohorts).to_csv(os.path.join(work_dir, "vitaldb_pilot_cohort.csv"), index=False)


if __name__ == "__main__":
    main()
