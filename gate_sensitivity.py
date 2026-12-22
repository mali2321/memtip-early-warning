"""Post hoc sensitivity to the abstention cutoff. Uses the original in-model records only."""
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    folder = Path(__file__).resolve().parent / "output_v2"
    d = pd.read_csv(folder/"compare_raw.csv")
    rows = []
    for n, g in d.groupby("n"):
        for limit in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            x = g.copy()
            x["abstain"] = ~np.isfinite(x.se_b1_full) | (x.se_b1_full > limit)
            x["score"] = x.z_full.where(~x.abstain & np.isfinite(x.z_full), -1e9)
            nulls = x.code.str.startswith("N")
            q = x[nulls].groupby("code").score.quantile(0.95)
            threshold = q.max()
            if threshold <= -1e9:
                continue
            x["alarm"] = x.score > threshold
            bycode = x.groupby("code")[["abstain", "alarm"]].mean()
            alt = bycode.loc[bycode.index.str.startswith("A")]
            rows.append([n, limit, threshold, q.idxmax(), alt.alarm.mean(), alt.abstain.mean()])
    out = pd.DataFrame(rows,columns=["n","limit","threshold","binding_null","power","abstention"])
    ref = pd.read_csv(folder/"compare_summary.csv")
    expected = ref[(ref.stat=="memtip") & ref.code.str.startswith("A")].groupby("n")[["alarm_worstcal","abstain"]].mean()
    assert np.allclose(out[out.limit==1][["power","abstention"]],expected)
    out.to_csv(folder/"gate_sensitivity.csv",index=False,float_format="%.12g")
    print(out.to_string(index=False))

if __name__=="__main__":
    main()
