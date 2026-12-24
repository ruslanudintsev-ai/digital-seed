"""Bounded kinetic fits to isolated human expressed channel data, not cell outcomes."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
ref=json.loads(Path(__file__).with_name("nav-slow-reference.json").read_text(encoding="utf-8-sig"))["results"]
rows=[]
# Single slow relaxation: availability 0..1, measured normalized currents may exceed one.
for iso in ("nav12","nav16"):
    for condition in ref[iso+"_entry"]:
        e=ref[iso+"_entry"][condition];r=ref[iso+"_recovery"][condition]
        t=np.array([z["x"] for z in e]);y=np.array([z["mean"] for z in e])
        d=np.array([z["x"] for z in r]);v=np.array([z["mean"] for z in r])
        def predict(p):
            low,te,tr=p
            entry=low+(1-low)*np.exp(-t/te)
            start=low+(1-low)*np.exp(-5000/te)
            recovery=1-(1-start)*np.exp(-d/tr)
            return entry,recovery
        def loss(p):
            a,b=predict(p);return np.r_[(a-y)/np.sqrt(len(y)),(b-v)/np.sqrt(len(v))]
        fit=least_squares(loss,[.1,1000,500],bounds=([0,1,1],[1,1e5,1e5]))
        a,b=predict(fit.x)
        rows.append(dict(isoform=iso,condition=condition,s_inf_0=float(fit.x[0]),tau_entry_0_ms=float(fit.x[1]),tau_recovery_minus120_ms=float(fit.x[2]),entry_rmse=float(np.sqrt(np.mean((a-y)**2))),recovery_rmse=float(np.sqrt(np.mean((b-v)**2))),entry=[dict(time=float(x),measured=float(yy),predicted=float(aa)) for x,yy,aa in zip(t,y,a)],recovery=[dict(time=float(x),measured=float(yy),predicted=float(aa)) for x,yy,aa in zip(d,v,b)]))
# Fit voltage data separately, finite 10s conditioning approximated as steady-state.
for cond,rs in ref["nav12_voltage"].items():
    x=np.array([z["x"] for z in rs]);y=np.array([z["mean"] for z in rs])
    def fitfun(p):
        half,k,b=p;return b+(1-b)/(1+np.exp((x-half)/k))
    p=least_squares(lambda p:fitfun(p)-y,[-50,8,.01],bounds=([-120,1,0],[0,50,1])).x
    for row in rows:
        if row["isoform"]=="nav12" and row["condition"]==cond:row["voltage_fit"]=dict(half_mv=float(p[0]),slope_mv=float(p[1]),floor=float(p[2]),rmse=float(np.sqrt(np.mean((fitfun(p)-y)**2))))
print(json.dumps(dict(protocol="Fit one bounded slow gate for 0mV entry and -120mV recovery, linked state after 5s. Fit Nav1.2 10s voltage data separately as approximate steady state. Human expressed isoform conditions; calibration only, no neuronal spiking targets. No full tau(V) is measured; do not assume identical voltage dependence for Nav1.6.",rows=rows),indent=2,allow_nan=False))