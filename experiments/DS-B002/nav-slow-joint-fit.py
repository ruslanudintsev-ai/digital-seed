"""Joint calibration of existing slow-state hypotheses to three source protocols.
Prediction uses analytic piecewise-constant voltage and archived fast-current ratios.
Interleaved held-out protocol points test interpolation, not independent cells."""
import json,numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from pathlib import Path
p=Path(__file__).parent
ref=json.loads((p/"nav-slow-reference.json").read_text(encoding="utf-8-sig"))["results"]
replay=json.loads((p/"nav-slow-current-replay.json").read_text(encoding="utf-8-sig"))["rows"]
rng=np.random.default_rng(719)
kinds=("entry","recovery","voltage")
rows=[]
for cond in ("control","mouse_PRRT2"):
    data={k:ref["nav12_"+k][cond] for k in kinds}
    x={k:np.array([a["x"] for a in data[k]]) for k in kinds}
    y={k:np.array([a["mean"] for a in data[k]]) for k in kinds}
    fast={k:np.array([z["ratio"] for z in next(r for r in replay if r["condition"]==cond and r["label"]=="baseline" and r["kind"]==k and r["dt_ms"]==.05)["points"]]) for k in kinds}
    def predict(q,n):
        a=q[:5*n].reshape(n,5);weights=np.ones(1) if n==1 else np.array([q[-1],1-q[-1]])
        floor,half,slope,log0,log120=a.T
        def steady(v):return floor[:,None]+(1-floor[:,None])*expit((half[:,None]-np.atleast_1d(v))/slope[:,None])
        def step(s,v,t):
            f=np.clip((np.atleast_1d(v)+120)/120,0,1)
            tau=np.exp(log120[:,None]+(log0-log120)[:,None]*f)
            ss=steady(v)
            return ss+(s-ss)*np.exp(-np.atleast_1d(t)/tau)
        s0=steady(-120)
        at=np.sum(weights[:,None]*s0,axis=0)[0]
        out={}
        for k in kinds:
            v=x[k] if k=="voltage" else 0
            d=x[k] if k=="entry" else 5000 if k=="recovery" else 10000
            gap=x[k] if k=="recovery" else 10
            s=step(step(s0,v,d),-120,gap)
            z=fast[k]*np.sum(weights[:,None]*s,axis=0)/at
            # The voltage series is normalized to its most negative conditioning.
            # Its first point is always retained in training.
            out[k]=z/z[0] if k=="voltage" else z
        return out
    for n in (1,2):
        low=np.tile([0,-110,1,np.log(1),np.log(1)],n);high=np.tile([.99,-10,40,np.log(1e5),np.log(1e5)],n)
        if n==2:low=np.r_[low,0];high=np.r_[high,1]
        for split in ("all","heldout"):
            train={k:(np.ones(len(x[k]),dtype=bool) if split=="all" else np.arange(len(x[k]))%3!=1) for k in kinds}
            def loss(q):
                pr=predict(q,n)
                return np.concatenate([(pr[k][train[k]]-y[k][train[k]])/np.sqrt(train[k].sum()) for k in kinds])
            best=None
            for _ in range(18):
                start=rng.uniform(low,high)
                fit=least_squares(loss,start,bounds=(low,high),max_nfev=1500)
                if best is None or fit.cost<best.cost:best=fit
            pred=predict(best.x,n)
            rows.append(dict(condition=cond,populations=n,split=split,params=best.x.tolist(),cost=float(best.cost),curves={k:dict(train_rmse=float(np.sqrt(np.mean((pred[k][train[k]]-y[k][train[k]])**2))),test_rmse=float(np.sqrt(np.mean((pred[k][~train[k]]-y[k][~train[k]])**2))) if split=="heldout" else None,points=[dict(x=float(xx),observed=float(yy),predicted=float(pp),train=bool(tr)) for xx,yy,pp,tr in zip(x[k],y[k],pred[k],train[k])]) for k in kinds}))
print(json.dumps(dict(protocol="Bounded one-/two-population slow availability with monotone logistic equilibrium, log-linear tau(-120..0mV), exact piecewise clamp state transitions; use measured aggregate model fast-current ratios as approximation. Each protocol equal mean-square weight. 18 deterministic random restarts; all-point calibration and held-out every third point (index mod 3=1). Voltage normalized to first (training) point. No cell output targets; held-out points from same cohort, not independent biological validation. Two components do not establish molecular subtypes.",rows=rows),indent=2,allow_nan=False))