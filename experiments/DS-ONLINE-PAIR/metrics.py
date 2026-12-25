"""World-balanced metrics and pre-registered paired intervals."""
import numpy as np

POINTS=(100,300,1000,5000,10000)
PROBES=("combination","primitive","k1","k2")
BOOT_SEED=9619925
REPEATS=10000

def ba(y,p):
    y,p=np.asarray(y),np.asarray(p)
    if not np.any(y==1) or not np.any(y==-1):
        raise ValueError("probe missing class")
    return float(((p[y==1]==1).mean()+(p[y==-1]==-1).mean())*.5)

def indices(n):
    return np.random.default_rng(BOOT_SEED).integers(n,size=(REPEATS,n))

def contrast(delta,idx,alpha=.05):
    d=np.asarray(delta,dtype=float)
    means=d[idx].mean(axis=1)
    return {"world_differences":d.tolist(),"mean":float(d.mean()),
            "interval":np.quantile(means,[alpha/2,1-alpha/2]).tolist()}

def primary(delta,idx):
    r=contrast(delta,idx,.0125)
    r["ordinary_95"]=contrast(delta,idx)["interval"]
    r["supported"]=r["mean"]>=.01 and r["interval"][0]>0
    return r

def equivalent(delta,idx):
    r=contrast(delta,idx,.025)
    r["equivalent"]=r["interval"][0]>-.01 and r["interval"][1]<.01
    return r

def retention(initial,final,idx):
    d=np.asarray(final)-np.asarray(initial)
    r=contrast(d,idx)
    r.update(initial=np.asarray(initial).tolist(),losses_over_5pp=int((d<-.05).sum()),
             guard_pass=bool(np.all(d>=-.05)))
    return r

def time_to_quality(points,values,costs):
    for i in range(len(points)-1):
        if values[i]>=.90 and values[i+1]>=.90:
            return {"point":points[i],"confirmed_at":points[i+1],"cost":costs[i+1],"censored":False}
    return {"point":None,"cost":costs[-1],"censored":True}

