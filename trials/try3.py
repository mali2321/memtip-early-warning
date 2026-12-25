import os,sys
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[_v]="1"
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
import optical_trap_memory as m, comparators as cp
L=m.LAGS
def colour(F,n,t0,t1):
    """exponentially correlated force, correlation time t0->t1 samples over the last n values, unit variance gain"""
    tau=np.r_[np.full(len(F)-n,t0),np.linspace(t0,t1,n)]
    rho=np.where(tau>0,np.exp(-1/np.maximum(tau,1e-9)),0.); y=np.empty(len(F)); y0=F[0]
    for t in range(len(F)):
        y0=rho[t]*y0+np.sqrt(1-rho[t]**2)*F[t]; y[t]=y0
    return y[-n:]
def relax(F,n,tc,a0,a1):
    """fractional relaxation of order a0->a1 with t_c fixed; a=1 is the measured relaxation"""
    N=len(F); a=np.r_[np.full(N-n,a0),np.linspace(a0,a1,n)]; k=np.arange(1,L+1); l1=np.exp(1/tc)-1
    x=np.zeros(N+L)
    for t in range(N):
        w=np.cumprod((k-1-a[t])/k)
        x[t+L]=(F[t]-w@x[t+L-1::-1][:L] if t+L-1>=L else F[t])/(1+l1**a[t])
    return x[-n:]
def job(a):
    arm,x=a; o=cp.analyze_all(x,128); o['arm']=arm; return o
if __name__=="__main__":
    D=m.simulated(); n=3600; jobs=[]
    for p,(e,_,_) in m.POWERS.items():
        tc=-1/np.log(m.PHI[e])
        for r in range(5):
            for i in range(10):
                q=1+i*(n+L); x=D[e][q-1:q+n+L,r]; F=x[1:]-m.PHI[e]*x[:-1]; phi=np.full(n,m.PHI[e])
                jobs+=[("colour .25 "+p,m.drive(colour(F,n,0,.25*tc),phi,x[L])),("colour .5 "+p,m.drive(colour(F,n,0,.5*tc),phi,x[L])),
                       ("alpha 1-.7 "+p,relax(F,n,tc,1.,.7))]
    with ProcessPoolExecutor(2) as ex: d=pd.DataFrame(list(ex.map(job,jobs,chunksize=4)))
    d.to_csv("out/try3.csv",index=False)
    T=pd.read_csv("out/compare_thresholds.csv").set_index(["n","stat"]); g0=[(a,g) for a,g in d.groupby("arm")]
    g0+=[(k+" ALL",d[d.arm.str.startswith(k)]) for k in("colour .25","colour .5","alpha")]
    for c in("thr_N1","thr_worst"):
        print(c);print(pd.DataFrame({a:{s:(cp.eff_stat(g,s)>T.loc[(n,s),c]).mean() for s,_ in m.METHODS} for a,g in g0}).T.round(2).to_string())
    print(pd.DataFrame({a:pd.Series(cp.verdicts_table(g,"memtip",None,T.loc[(n,"z_full_raw"),"thr_N1"],T.loc[(n,"z_memdrift"),"thr_N1"])).value_counts(normalize=True) for a,g in g0}).T.fillna(0).round(2).to_string())
    print("DONE")
