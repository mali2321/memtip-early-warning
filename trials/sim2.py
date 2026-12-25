from short_core import *; from concurrent.futures import ProcessPoolExecutor; import pandas as pd
OPT=[("2.3 mW",137.2,128),("6.0 mW",53.05,64),("9.2 mW",33.09,32)]
def a(q):
    kind,al,r,n,k,M,R,seed=q; th=np.array([np.log(r*n),0.,.5,al]); f=MODELS[k]; s=se(n,th,f); rng=np.random.default_rng(seed)
    M=M or int(max(4*n,np.ceil((s/.15)**2))); e=[];h=[];bad=0
    for _ in range(R):
        t,ok=fit(wishart_mean(n,th,M,rng),n,th,f); e.append(t[0]-th[0]); bad+=not ok
    e=np.array(e); q1,q3=np.percentile(e,[25,75])
    return dict(kind=kind,alpha=al,tc_over_T=round(r,2),n=n,model=k,M=M,R=R,ratio_sd=e.std(ddof=1)*M**.5/s,ratio_iqr=(q3-q1)/1.349*M**.5/s,se_group=s/M**.5,bias=e.mean(),median=np.median(e),maxabs=abs(e).max(),notconv=bad)
if __name__=="__main__":
    J=[("limit",al,r,64,k,0,400,100+i) for i,(al,r,k) in enumerate((al,r,k) for al in(1.,.8) for r in (1,10,30) for k in MODELS)]
    J+=[("design G=%d"%G,1.,tc/n,n,k,5*(10**6//n)//G,300,500+j+G) for G in(10,20,40) for j,((p,tc,n),k) in enumerate((o,k) for o in OPT for k in MODELS)]
    with ProcessPoolExecutor(2) as ex: d=pd.DataFrame(list(ex.map(a,J)))
    d.to_csv("sim2.csv",index=False); print(d.round(3).to_string()); print("DONE")
