"""Test cohort overlap and within-recording heterogeneity of axonal current.
Identifiers are used locally for matching, never exported."""
import csv, hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit
root=Path(sys.argv[1]);man=json.loads((root/"manifest.json").read_text(encoding="utf-8-sig"))
def load(name):
    p=root/name; m=next(f for f in man["files"] if f["name"]==name)
    with p.open("rb") as f:assert hashlib.file_digest(f,"md5").hexdigest()==m["computed_md5"]
    return p
def groups(name):
    with load(name).open(newline="") as f:
        rows=list(csv.DictReader(f))
    out={}
    for r in rows:out.setdefault(r["exp_id"],[]).append(r)
    return out
act=groups("t_Kv_activation_voltage_psd.csv")
ina=groups("t_Kv_inactivation_voltage_psd.csv")
rec=groups("t_Kv_recovery_psd.csv")
tox=groups("t_Kv_toxin_psd.csv")
# Time grid is common across sweeps as independently checked previously.
# Aggregate each recording's individual pulses separately, preserving mean trace.
p=load("t_Kv_long_inactivation_psd.csv")
t=None;store={}
with p.open(newline="") as f:
    for r in csv.DictReader(f):
        tid=r["trace_id"];v=float(r["normalized_trace"]);x=float(r["time_point"])
        if tid not in store:store[tid]=([],[])
        store[tid][0].append(x);store[tid][1].append(v)
by={}
for key,(time,values) in store.items():
    a=np.asarray(time);v=np.asarray(values)
    if t is None:t=a
    assert np.array_equal(a,t)
    by.setdefault(key.rsplit("_pulse_",1)[0],[]).append(v)
def fitfun(t,a,f,ts,tf):
    b=(1-a)*f
    return 1-a-b+a*np.exp(-t/ts)+b*np.exp(-t/tf)
res=[]
for key,vs in sorted(by.items()):
    y=np.mean(vs,axis=0)
    # bounded nonnegative amplitudes and nonnegative residual.
    popt,_=curve_fit(fitfun,t[::20],y[::20],p0=[.35,.24,1330,120],bounds=([0,0,1,1],[1,1,20000,20000]),maxfev=20000)
    a,f,ts,tf=map(float,popt); b=(1-a)*f
    if ts<tf:a,b,ts,tf=b,a,tf,ts
    r=dict(n_pulses=len(vs),end_mean=float(np.mean(y[144899:145000])),tau_slow_ms=ts,tau_fast_ms=tf,residual=1-a-b,slow_tau_at_bound=bool(ts>19999))
    if key in rec:r["recovery"]=[dict(delay_ms=float(x["time_point"]),normalized=float(x["normalized_amp"])) for x in rec[key]]
    if key in ina:
        a0={float(x["inactivation_pulse_amp"]):float(x["current_amp"]) for x in ina[key]}
        r["inactivation_0_over_minus80"]=a0[0]/a0[-80]
    if key in tox:r["toxin_block"]=float(tox[key][0]["toxin_block"])
    res.append(r)
sets={k:set(v) for k,v in (("activation",act),("inactivation",ina),("recovery",rec),("toxin",tox),("long",by))}
overlap={k:{j:len(v&u) for j,u in sets.items()} for k,v in sets.items()}
print(json.dumps(dict(source=man["doi"],recording_counts={k:len(v) for k,v in sets.items()},overlap=overlap,per_recording=res,protocol="Per-recording average time series, bounded nonnegative exponential amplitudes and tau; no identifiers. Same experiment ID is not proof of identical cells across protocols. Per-recording fits exploratory."),indent=2,allow_nan=False))