"""Voltage-clamp replay of measured Allen membrane waveform; no fit or model change."""
import argparse
import json
from pathlib import Path
from math import exp, expm1
import numpy as np
from scipy.signal import find_peaks
from .allen_protocol import audit, physical
from .na_recovery_reference import human_reference, stable_rate
from .neuron import hh_rates


def gates(v, configuration, temperature=34.):
    a,b=hh_rates(v)[0]; c,d=hh_rates(v)[1]
    m,mt=a/(a+b),1/(a+b); h,ht=c/(c+d),1/(c+d)
    if configuration in ("human","human_m"):
        rate1=stable_rate(v,-58.59235606617833,.2139849270413559,9.21455371864071)
        rate2=stable_rate(-v,58.59235606617833,.2139849270413559,9.21455371864071)
        m=1/(1+exp((-42.29145668954657-v)/10.231152896063074))
        mt=1/(2.3**((temperature-25)/10)*(rate1+rate2))
    if configuration in ("human","human_h"):
        x=human_reference(v,temperature)
        h,ht=x["available_inf"],x["tau_ms"]
    return m,mt,h,ht


def clamp(v,dt,configuration,temperature=34.):
    if dt<=0 or configuration not in ("hh","human","human_m","human_h"):
        raise ValueError("Invalid clamp parameters")
    v=np.asarray(v,dtype=float)
    m,_,h,_=gates(float(v[0]),configuration,temperature)
    out=np.empty((len(v),3))
    out[0]=(m,h,m**3*h*(53-v[0]))
    for i in range(1,len(v)):
        voltage=float(v[i]); mi,mt,hi,ht=gates(voltage,configuration,temperature)
        m+=(mi-m)*(-expm1(-dt/mt))
        h+=(hi-h)*(-expm1(-dt/ht))
        out[i]=(m,h,m**3*h*(53-voltage))
    return out


def run(v,dt,peak_indices,configuration):
    states=clamp(v,dt,configuration)
    rows=[]
    for k in peak_indices:
        l=max(0,k-round(2/dt)); r=min(len(v),k+round(2/dt)+1)
        idx=l+int(np.argmax(states[l:r,2]))
        rows.append(dict(peak_ms=float(k*dt),normalized_current_proxy=float(states[idx,2]),
                         h_2ms_before_voltage_peak=float(states[l,1])))
    first=rows[0]["normalized_current_proxy"]
    if first<=0:raise ArithmeticError("Nonpositive initial current")
    for row in rows:row["relative_peak"]=row["normalized_current_proxy"]/first
    return rows


def execute(path):
    import h5py
    protocol=audit(path)
    row=next(x for x in protocol["sweeps"] if x["classification"]=="recognized"
             and x["phases"]["main"]["duration_ms"]==1000
             and abs(x["phases"]["main"]["current_pA"]-240)<.01)
    m=row["phases"]["main"]; dt=1000/row["rate_hz"]
    with h5py.File(path) as f:
        g=next(g for g in f["acquisition"].values() if int(g.attrs["sweep_number"])==row["sweep"])
        # Use entire history, not reset between action potentials.
        v=physical(g["data"],"volts",1000)[:m["end_index"]]
    pks,_=find_peaks(v[m["start_index"]:],height=0,prominence=25,distance=round(1/dt))
    pks+=m["start_index"]
    models={}
    for config in ("hh","human_m","human_h","human"):
        primary=run(v,dt,pks,config)
        refined=np.interp(np.arange(2*len(v)-1)*dt/2,np.arange(len(v))*dt,v)
        fine=run(refined,dt/2,2*pks,config)
        models[config]=dict(events=primary,
            last3_relative_mean=float(np.mean([r["relative_peak"] for r in primary[-3:]])),
            max_relative_resolution_delta=max(abs(a["relative_peak"]-b["relative_peak"]) for a,b in zip(primary,fine)))
    return dict(scope="one Allen current-clamp waveform used as imposed voltage; predicted Na normalized current, not measured current; no fit",
        sha256=protocol["sha256"],sweep=row["sweep"],dt_ms=dt,temperature_human_rates_c=34,
        common_reversal_mv=53,peak_count=len(pks),models=models)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("file",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(execute(a.file),indent=2,allow_nan=False)+"\n",encoding="utf8")
