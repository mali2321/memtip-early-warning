import sys; from short_core import *; from concurrent.futures import ProcessPoolExecutor; import pandas as pd
R=int(sys.argv[1]) if len(sys.argv)>1 else 60
def job(a):
    al,r,n,target,seed=a; th=np.array([np.log(r*n),0.,.5,al]); rng=np.random.default_rng(seed); out=[]
    s={k:se(n,th,f) for k,f in MODELS.items()}
    for k,f in MODELS.items():
        M=int(max(4*n,np.ceil((s[k]/target)**2))); e=[];bad=0
        for _ in range(R):
            t,ok=fit(wishart_mean(n,th,M,rng),n,th,f); e.append(t[0]-th[0]); bad+=not ok
        e=np.array(e); out.append(dict(alpha=al,tc_over_T=r,n=n,model=k,records=M,se_pred_one=s[k],se_obs_one=e.std(ddof=1)*np.sqrt(M),ratio=e.std(ddof=1)*np.sqrt(M)/s[k],bias=e.mean(),notconv=bad))
    return out
if __name__=="__main__":
    J=[(al,r,64,.15,i*10+j) for i,al in enumerate((1.,.8)) for j,r in enumerate((.5,1,3,10,30))]
    with ProcessPoolExecutor(2) as ex: d=pd.DataFrame([q for o in ex.map(job,J) for q in o])
    d["price_obs"]=d.se_obs_one/d.groupby(["alpha","tc_over_T"]).se_obs_one.transform("first"); d["price_pred"]=d.se_pred_one/d.groupby(["alpha","tc_over_T"]).se_pred_one.transform("first")
    d.to_csv("sim.csv",index=False); print(d.round(3).to_string()); print("DONE")
