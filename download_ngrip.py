"""Download the NGRIP 5 cm d18O record and the Rasmussen et al. (2014) event table, and describe both files.

Usage:
    python download_ngrip.py DATA_DIR INSPECT_TXT

Sources (Niels Bohr Institute, Centre for Ice and Climate, https://www.iceandclimate.nbi.ku.dk/data/):
  NGRIP_d18O_and_dust_5cm.xls          d18O at 5 cm resolution on the GICC05 time scale, 0-60 ka b2k
  Rasmussen_et_al_2014_QSR_Table_2.xlsx Table 2 of Rasmussen et al. (2014), Quat. Sci. Rev. 106, 14-28
INSPECT_TXT lists each sheet and its first rows, so that the parser in ngrip_analyze.py can be checked.
Needs xlrd (for .xls) and openpyxl (for .xlsx).
"""
import os
import sys
import urllib.request

import pandas as pd

BASE = "https://www.iceandclimate.nbi.ku.dk/data/"
FILES = ["NGRIP_d18O_and_dust_5cm.xls", "Rasmussen_et_al_2014_QSR_Table_2.xlsx"]


def fetch(name, folder):
    path = os.path.join(folder, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"{name}: already present ({os.path.getsize(path)} bytes)")
        return path
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "Mozilla/5.0 (research download)"})
    with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
        f.write(r.read())
    os.replace(path + ".part", path)
    print(f"{name}: downloaded ({os.path.getsize(path)} bytes)")
    return path


def describe(path, fh, nrows=14):
    sheets = pd.read_excel(path, sheet_name=None, header=None)
    fh.write(f"\n##### {os.path.basename(path)}: {len(sheets)} sheet(s)\n")
    for name, df in sheets.items():
        fh.write(f"\n--- sheet '{name}': {df.shape[0]} rows x {df.shape[1]} columns\n")
        fh.write(df.head(nrows).to_string(max_colwidth=40) + "\n")


def main():
    folder, txt = sys.argv[1], sys.argv[2]
    os.makedirs(folder, exist_ok=True)
    os.makedirs(os.path.dirname(txt) or ".", exist_ok=True)
    paths = [fetch(n, folder) for n in FILES]
    with open(txt, "w", encoding="utf-8") as fh:
        for p in paths:
            describe(p, fh)
    print("file description written to", txt)


if __name__ == "__main__":
    main()
