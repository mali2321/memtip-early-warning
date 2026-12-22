"""Post hoc sensitivity. Recompute CHB-MIT AUROCs and held-out rates, linking chb01 and chb21.
Also tabulate paired alerts on the same evaluation backgrounds as Table V. No new fits.
Run from the replication_package folder after the two primary score files are available.
"""
from pathlib import Path
import numpy as np, pandas as pd
import sys
r=Path(__file__).resolve().parent
v=r/'output_v2'
sys.path.insert(0,str(r))
import eeg_compare as ec,comparators as cp
g=pd.read_csv(v/'eeg_windows.csv')
def aucboot(d,grouping):
 rng=np.random.default_rng(2026)
 cid=pd.factorize(d[grouping])[0]
 k=cid.max()+1
 pos=d.group.values=='preictal'
 out=[]
 for name,lab in ec.METHODS:
  x=d[name].to_numpy()
  assert np.isfinite(x).all()
  p=x[pos];q=x[~pos]
  diffs=p[:,None]-q[None,:]
  U=(diffs>0)+0.5*(diffs==0)
  m=np.eye(k)[cid]
  A=m[pos].T@U@m[~pos]
  ix=rng.integers(k,size=(2000,k))
  W=np.array([np.bincount(z,minlength=k) for z in ix])
  top=np.sum((W@A)*W,axis=1)
  den=(W@m[pos].sum(0))*(W@m[~pos].sum(0))
  lo,hi=np.nanquantile(top/den,[.025,.975])
  ds=d.copy()
  ds['case']=d[grouping]
  alarm=x>ec.loco_threshold(ds,name).to_numpy()
  out.append([lab,U.mean(),lo,hi,alarm[pos].mean(),alarm[~pos].mean()])
 return pd.DataFrame(out,columns=['method','auroc','auroc_lo','auroc_hi','det','fa'])
g['patient']=g.case.replace({'chb21':'chb01'})
x=aucboot(g,'case')
y=aucboot(g,'patient')
z=pd.read_csv(v/'eeg_methods.csv')
assert np.allclose(x.iloc[:,1:],z[['auroc','auroc_lo','auroc_hi','detection','false_alarm']])

y["n_preictal"] = (g.group=="preictal").sum()
y["n_interictal"] = (g.group=="interictal").sum()
y.to_csv(v/"eeg_person_methods.csv",index=False)
print(y.round(5))
d=pd.read_csv(v/"semisynth_raw.csv",dtype={"key":str})
keys=d.loc[d.arm=="base","key"].tolist()
assert len(set(keys))==500
calib=np.random.default_rng(2028).permutation(keys)[:250]
base=d[(d.arm=="base") & d.key.isin(calib)]
ev=d[~d.key.isin(calib)].copy()
thr=np.quantile(cp.eff_stat(base,"memtip"),.95)
ev["alarm"]=cp.eff_stat(ev,"memtip")>thr
paired=ev.pivot(index="key",columns="arm",values="alarm")
assert paired.shape==(250,4) and not paired.isna().any().any()
expected=pd.read_csv(v/"semisynth_summary.csv").query("stat=='memtip'").set_index("arm")
assert np.allclose(paired.mean(),expected.loc[paired.columns,"alarm_real"])
out=pd.crosstab(paired.base,paired.slowing)
print(out)
out.to_csv(v/"paired_map_counts.csv")
