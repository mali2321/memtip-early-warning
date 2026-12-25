"""Pooled maximum likelihood for many records, each shorter than the recovery time (exact Gaussian, second differences)."""
import os
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(_v,"1")
import numpy as np
from scipy.linalg import toeplitz, cho_factor, cho_solve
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
