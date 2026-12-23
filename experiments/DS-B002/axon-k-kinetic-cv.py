"""Leave-one-recording-out comparison of one vs two exponential models.
No individual identifiers or raw traces exported. Only five recordings;
this tests whether kinetics generalize at group level, not channel identity.
"""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
root=Path(sys.argv[1]);man=json.loads((root/"manifest.json").read_text(encoding="utf-8-sig"))
def verify(name):
    p=root/name;f=next(x for x in man["files"] if x["name"]==name)
    with p.open("rb") as r:assert hashlib.file_digest(r,"md5").hexdigest()==f["computed_md5"]
    return p
traces={}
# Sample at 1 ms plus endpoint; fixed sampling selection, all four repeats.
with verify("t_Kv_long_inactivation_psd.csv").open(newline="") as f:
    for r in csv.DictReader(f):
        t=float(r["time_point"])
        if abs(t-round(t))>1e-7:continue
        key=r["trace_id"].rsplit("_pulse_",1)[0]
        v=float(r["normalized_trace"])
        traces.setdefault(key,{}).setdefault(t,[]).append(v)
keys=sorted(traces)
t=np.array(sorted(traces[keys[0]]))
Y=np.array([[np.mean(traces[k][x]) for x in t] for k in keys])
assert Y.shape==(5,2900)
with verify("t_Kv_recovery_psd.csv").open(newline="") as f: rec=list(csv.DictReader(f))
d=np.array([100,300,1000,3000])
R=np.array([[float(next(z["normalized_amp"] for z in rec if z["exp_id"]==k and float(z["time_point"])==x)) for x in d] for k in keys])
def decay(t,p,n):
    if n==1:
        a,tau=p;return 1-a+a*np.exp(-t/tau)
    a,f,ts,tf=p;b=(1-a)*f
    return 1-a-b+a*np.exp(-t/ts)+b*np.exp(-t/tf)
def recovery(d,p,n):
    # Same fitted starting deficit as supplied by training inactivation endpoint.
    if n==1:
        a,tau=p;return 1-a*np.exp(-d/tau)
    a,f,ts,tf=p;b=(1-a)*f
    return 1-a*np.exp(-d/ts)-b*np.exp(-d/tf)
def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
rows=[]
for j in range(5):
    train=np.arange(5)!=j
    y=Y[train].mean(axis=0)
    r=R[train].mean(axis=0)
    for n in (1,2):
        ini=[.55,500] if n==1 else [.35,.35,1300,120]
        lo=[0,1] if n==1 else [0,0,1,1]
        hi=[1,30000] if n==1 else [1,1,30000,30000]
        p=least_squares(lambda p:decay(t,p,n)-y,ini,bounds=(lo,hi)).x
        q=least_squares(lambda p:np.r_[recovery(d,p,n)-r,recovery(np.array([0.]),p,n)-y[-1]],ini,bounds=(lo,hi)).x
        rows.append(dict(fold=j+1,components=n,train_decay_rmse=rmse(decay(t,p,n),y),test_decay_rmse=rmse(decay(t,p,n),Y[j]),test_recovery_rmse=rmse(recovery(d,q,n),R[j]),test_end_current=float(Y[j,-1]),pred_end_current=float(decay(t,p,n)[-1]),test_recovery=R[j].tolist(),pred_recovery=recovery(d,q,n).tolist()))
print(json.dumps(dict(protocol="5 leave-one-recording-out folds; fixed 1ms time grid, 4 repeated pulses per recording, fit on mean of four training records. Recovery fit includes training mean end-current anchor. No independent source; same small study. Test errors on individual held-out records.",rows=rows,mean={str(n):{k:float(np.mean([r[k] for r in rows if r["components"]==n])) for k in ("train_decay_rmse","test_decay_rmse","test_recovery_rmse")} for n in (1,2)}),indent=2))