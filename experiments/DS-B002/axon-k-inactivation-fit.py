"""Reproduce Mittermaier Fig2d aggregate two-exponential fits.
No fit to Digital Seed spiking behavior; no individual identifiers exported.
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit
root=Path(sys.argv[1]); manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8-sig"))
def verified(name):
    f=next(f for f in manifest["files"] if f["name"]==name);p=root/name
    with p.open("rb") as r: digest=hashlib.file_digest(r,"md5").hexdigest()
    assert digest==f["computed_md5"];return p,digest
p,digest=verified("t_Kv_long_inactivation_psd.csv")
sums={};counts={};traces=set()
with p.open(newline="") as f:
    for row in csv.DictReader(f):
        t=float(row["time_point"]);i=float(row["normalized_trace"])
        sums[t]=sums.get(t,0.)+i;counts[t]=counts.get(t,0)+1;traces.add(row["trace_id"])
t=np.array(sorted(sums));y=np.array([sums[x]/counts[x] for x in t])
# Author R code uses aggregate timepoint means and 1-based rows 144900:145000
# to estimate the post-conditioning starting point of the recovery curve.
y0=float(np.mean(y[144899:145000]))
def down(t,a,b,slow,fast):return a*np.exp(-t/slow)+b*np.exp(-t/fast)+1-a-b
def up(t,a,b,slow,fast):return 1-a*np.exp(-t/slow)-b*np.exp(-t/fast)
pd,_=curve_fit(down,t,y,p0=[.55,.2,1500,150],maxfev=20000)
p2,digest2=verified("t_Kv_recovery_psd.csv")
with p2.open(newline="") as f: rows=list(csv.DictReader(f))
rt=np.array([0.]+[float(r["time_point"]) for r in rows]);ry=np.array([y0]+[float(r["normalized_amp"]) for r in rows])
pu,_=curve_fit(up,rt,ry,p0=[.55,.2,1500,150],maxfev=20000)
def result(p,t,y,func):
    a,b,ts,tf=map(float,p)
    if ts<tf:a,b,ts,tf=b,a,tf,ts
    return dict(slow_amplitude=a,fast_amplitude=b,tau_slow_ms=ts,tau_fast_ms=tf,residual=1-a-b,rmse=float(np.sqrt(np.mean((func(t,*p)-y)**2))))
print(json.dumps(dict(source="10.6084/m9.figshare.24793218.v1; author Fig2d Rmd fit replay in SciPy, aggregate trace rows not biological n",files={p.name:digest,p2.name:digest2},trace_count=len(traces),timepoints=len(t),rows=sum(counts.values()),min_trace_count=min(counts.values()),max_trace_count=max(counts.values()),time_range_ms=[float(t[0]),float(t[-1])],recovery_anchor=y0,inactivation=result(pd,t,y,down),recovery=result(pu,rt,ry,up),recovery_n=len(rt)-1),indent=2,allow_nan=False))