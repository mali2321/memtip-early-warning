"""Post hoc paired power sensitivity (Table S24). Run with the replication package's output_v2 directory as the
argument. Uses stored scores only: thresholds are re-estimated in every bootstrap draw (5000 draws, resampling
within each null and alternative scenario, the same row indices for both methods), so the intervals include the
variability of the finite calibration sample, unlike Table S22. Not pre-registered; descriptive only.
Writes designs.csv, scenarios.csv and paired_recalibration.csv beside this file or in the optional second argument.

Usage:
    python power_sensitivity.py output_v2 output_v2/power_sensitivity
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

B, BATCH, SEED = 5000, 100, 20261222
STATS = ['memtip', 'z_lam', 'mb_stat', 'tau_var', 'tau_ac1', 'tau_dfa', 'tau_ps', 'z_hon']
CORE_N = ['N1','N2','N3','N4','N5','N6']
CORE_A = ['A1','A2','A3','A4']
def scores(raw):
    raw = raw.copy()
    se = raw.se_b1_full
    raw['memtip'] = raw.z_full.where(np.isfinite(se) & (se <= 1), -1e9)
    x = raw[STATS].to_numpy(float)
    return np.where(np.isfinite(x), x, -1e9)
def bootstrap(data, nulls, alts, rng):
    # Pair methods on each record. Draw independently within each scenario.
    # Recompute the maximum of the 95th percentiles on every draw.
    diffs = []
    for _ in range(B // BATCH):
        def draw(c):
            x = data[c][:,:2]
            return x[rng.integers(0, len(x), size=(BATCH, len(x)))]
        q = np.maximum.reduce([np.quantile(draw(c), .95, axis=1, method='linear') for c in nulls])
        p = np.mean([(draw(c) > q[:,None,:]).mean(axis=1) for c in alts], axis=0)
        diffs.extend(p[:,0] - p[:,1])
    assert len(diffs) == B
    return np.quantile(diffs, [.025, .975], method='linear')
def main(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(folder/'compare_raw.csv')
    published = pd.read_csv(folder/'compare_summary.csv').set_index(['n','code','stat'])
    th = pd.read_csv(folder/'compare_thresholds.csv').set_index(['n','stat'])
    assert len(df) == 22000 and df.key.is_unique
    rng = np.random.default_rng(SEED)
    powers, intervals, cells = [], [], []
    for n, frame in df.groupby('n', sort=True):
        data = {c:scores(g) for c,g in frame.groupby('code')}
        assert all(len(a) == 500 for a in data.values())
        nn = sorted(c for c in data if c.startswith('N'))
        aa = sorted(c for c in data if c.startswith('A'))
        designs = [('as_reported',nn,aa)]
        if n == 900:
            designs += [('common_alternatives_only',nn,CORE_A), ('common_nulls_and_alternatives',CORE_N,CORE_A)]
        for design, nulls, alts in designs:
            qs = np.array([np.quantile(data[c], .95, axis=0, method='linear') for c in nulls])
            q = qs.max(axis=0)
            probs = {c:(arr>q).mean(axis=0) for c,arr in data.items()}
            mean = np.mean([probs[c] for c in alts], axis=0)
            for i, stat in enumerate(STATS):
                if design == 'as_reported':
                    np.testing.assert_allclose(q[i], th.loc[(n,stat),'thr_worst'], atol=1e-12, rtol=0)
                    for c in data:
                        np.testing.assert_allclose(probs[c][i], published.loc[(n,c,stat),'alarm_worstcal'], atol=1e-12, rtol=0)
                powers.append([n,design,stat, ' '.join(nulls),' '.join(alts),nulls[qs[:,i].argmax()],q[i],mean[i]])
            for c in alts:
                cells.append([n,design,c,*probs[c],probs[c][0]-probs[c][1]])
            if design != 'common_alternatives_only':
                lo,hi = bootstrap(data,nulls,alts,rng)
                intervals.append([n,design,mean[0],mean[1],mean[0]-mean[1],lo,hi])
    def save(rows, cols, name):
        d = pd.DataFrame(rows,columns=cols.split())
        d.to_csv(out/(name+'.csv'), index=False, float_format='%.12g')
        return d
    save(powers,'n design stat nulls alternatives binding_null threshold mean_power','designs')
    save(cells,'n design scenario '+' '.join(STATS)+' difference_memtip_minus_lambda','scenarios')
    print(save(intervals,'n design memtip lambda_only difference recalibrated_p025 recalibrated_p975','paired_recalibration').to_string(index=False))
    print('Verified all 352 original alarm rates and 32 thresholds.')
if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent)
