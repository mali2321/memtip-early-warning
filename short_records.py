"""Many records, each about as long as the recovery time or shorter: exact Gaussian likelihood of the second differences.

Usage:
    python short_records.py [OUT_DIR=output_v2] [REPLICATES=400]

Simulation check of Theorem 3. For M independent records of n = 64 samples the pooled maximum-likelihood estimate of
log t_c is computed with memory known, with H and sigma unknown, and with alpha, H and sigma unknown. M is chosen so
that the predicted standard error of the pooled estimate is 0.15. Writes short_records.csv. "ratio_iqr" is the
observed spread (interquartile range / 1.349) over the predicted standard error. The library part is used by
optical_trap_short.py.
"""
import os
import sys
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(_v,"1")
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import toeplitz, cho_factor, cho_solve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_information as ei
ei.KA=12
_c={}
def basis(n):
    if n not in _c:
        w,q=ei.nodes(n); N=n-2
        _c[n]=(w,q*2*np.abs(2*np.sin(w/2))**4,np.cos(np.outer(w,np.arange(N))))
    return _c[n]
def cov(n,th,deriv=True):
    """th=(log tc, s, H, alpha); covariance of second differences and derivatives"""
    w,q,C=basis(n); F=ei.spectra(w,th[3],th[2],th[0])*q*np.exp(th[1]); R=F@C
    return [toeplitz(R[i]) for i in ((0,1,0,2,3) if deriv else (0,))]
def info(n,th):
    S,*D=cov(n,th); c=cho_factor(S,lower=True); W=[cho_solve(c,d) for d in D]
    return np.array([[.5*np.sum(a*b.T) for b in W] for a in W])
def se(n,th,free):
    I=info(n,th)[np.ix_(free,free)]; return np.sqrt(np.linalg.inv(I)[0,0])
MODELS={"known":[0],"H unknown":[0,1,2],"alpha,H unknown":[0,1,2,3]}
def fit(Sm,n,th0,free,it=60):
    """MLE from the mean outer product Sm of the records; returns theta, converged"""
    th=np.array(th0,float); lo=np.array([np.log(.5),-60,.02,.55]); hi=np.array([np.log(1e6),60,.98,1.6])
    def nll(t,full=False):
        if np.any(t<lo) or np.any(t>hi) or t[2]+t[3]<=1.02: return (np.inf,)*2 if full else np.inf
        M=cov(n,t,full)
        try: c=cho_factor(M[0],lower=True)
        except Exception: return (np.inf,)*2 if full else np.inf
        f=np.log(np.diag(c[0])).sum()+.5*np.trace(cho_solve(c,Sm))
        if not full: return f
        W=[cho_solve(c,d) for d in M[1:]]; E=cho_solve(c,Sm-M[0])
        g=np.array([.5*np.sum(a*E.T) for a in W]); I=np.array([[.5*np.sum(a*b.T) for b in W] for a in W]); return f,(g,I)
    f=nll(th)
    for k in range(it):
        f,(g,I)=nll(th,True); g=g[free]; J=I[np.ix_(free,free)]; d=np.sqrt(np.diag(J)); st=np.linalg.solve(J/np.outer(d,d),g/d)/d
        if abs(st[0])<1e-5: return th,True
        a=min(1,1.5/max(abs(st[0]),1e-9)); ok=False
        while a>1e-6:
            t=th.copy(); t[free]+=a*st
            if nll(t)<f+1e-13: ok=True; break
            a/=2
        if not ok: return th,g@st<1e-10
        th=t
    return th,False
def wishart_mean(n,th,M,rng):
    L=np.linalg.cholesky(cov(n,th,False)[0]); N=n-2; A=np.tril(rng.standard_normal((N,N)),-1); A[np.diag_indices(N)]=np.sqrt(rng.chisquare(M-np.arange(N)))
    B=L@A; return B@B.T/M


def one_step(Sm,n,th0,free):
    """One Fisher-scoring step for log t_c from th0: linear in the data, so free of runaway estimates"""
    S,*D=cov(n,th0); c=cho_factor(S,lower=True); W=[cho_solve(c,D[i]) for i in free]; E=cho_solve(c,Sm-S)
    g=np.array([.5*np.sum(a*E.T) for a in W]); I=np.array([[.5*np.sum(a*b.T) for b in W] for a in W]); return np.linalg.solve(I,g)[0]

def _cell(q):
    al,r,k,R,seed=q; n=64; th=np.array([np.log(r*n),0.,.5,al]); f=MODELS[k]; s=se(n,th,f); rng=np.random.default_rng(seed)
    M=int(max(4*n,np.ceil((s/.15)**2))); e=[]; bad=0
    for _ in range(R):
        t,ok=fit(wishart_mean(n,th,M,rng),n,th,f); e.append(t[0]-th[0]); bad+=not ok
    q1,m,q3=np.percentile(e,[25,50,75])
    return dict(alpha=al,H=.5,n=n,tc_over_T=r,model=k,records=M,replicates=R,se_one_record=s,ratio_iqr=(q3-q1)/1.349*M**.5/s,ratio_sd=np.std(e,ddof=1)*M**.5/s,median_error=m,not_converged=bad)

if __name__=="__main__":
    out=sys.argv[1] if len(sys.argv)>1 else "output_v2"; R=int(sys.argv[2]) if len(sys.argv)>2 else 400
    J=[(al,r,k,R,100+i) for i,(al,r,k) in enumerate((al,r,k) for al in (1.,.8) for r in (1,10,30) for k in MODELS)]
    with ProcessPoolExecutor() as ex: d=pd.DataFrame(list(ex.map(_cell,J)))
    d["price"]=d.se_one_record/d.groupby(["alpha","tc_over_T"]).se_one_record.transform("first")
    d.to_csv(os.path.join(out,"short_records.csv"),index=False,float_format="%.5g"); pd.set_option("display.width",200); print(d.round(3).to_string(index=False))
