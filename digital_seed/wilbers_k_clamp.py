"""Ideal voltage-command replay of archived first-five potassium AP protocol."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from .ion_reference import verified_rows,number,summary
from .k_recovery_replay import gates,advance,current
from .neuron import hh_rates
from .wilbers_na_clamp import WAVE_SHA1

def waveform(directory):
    p=directory/"H_wide.csv"
    if hashlib.sha1(p.read_bytes()).hexdigest()!=WAVE_SHA1:raise ValueError("waveform hash")
    v=np.loadtxt(p,delimiter=",",skiprows=1)
    v=v[round(199*125):round(307*125)+1]
    peaks,_=find_peaks(v,prominence=50)
    if len(peaks)!=5:raise ValueError("AP count")
    return v,peaks

def ratios(v,peaks,dt,model):
    if model=="HH":
        a,b=hh_rates(float(v[0]))[2]; state=(a/(a+b),)
    else:state=gates(float(v[0]))
    vals=np.empty(len(v))
    vals[0]=current(state,float(v[0]),model)
    for j in range(1,len(v)):
        x=float(v[j]);state=advance(state,x,dt,model);vals[j]=current(state,x,model)
    amps=[float(max(vals[max(0,k-round(1/dt)):min(len(v),k+round(2/dt)+1)])) for k in peaks]
    if amps[0]<=0:raise ValueError("nonpositive initial peak")
    return [a/amps[0] for a in amps]

def reference(directory):
    p=directory/"318543-amps_k.csv"
    if hashlib.sha1(p.read_bytes()).hexdigest()!="7b7c6906d39fae9382f20deb310621fa48c07cf0":raise ValueError("CSV hash")
    with p.open() as f: rows=list(csv.DictReader(f))
    data=verified_rows(directory/"K_data_fig2.xlsx")
    human=[summary(number(r.get(f"amp_h_n_{i}")) for r in data if r.get("species")=="H") for i in range(1,6)]
    archived=[float(r["amp"]) for r in rows if r["species"]=="H" and int(r["APnr"])<=5]
    if max(abs(a-b["mean"]) for a,b in zip(archived,human))>1e-10:raise ValueError("reference mismatch")
    return human

def execute(directory):
    v,peaks=waveform(directory)
    ref=reference(directory)
    measured=[r["mean"] for r in ref]
    models={}
    for m in ("HH","human"):
        coarse=ratios(v,peaks,.008,m)
        fine_v=np.interp(np.arange(2*len(v)-1)*.004,np.arange(len(v))*.008,v)
        fine=ratios(fine_v,2*peaks,.004,m)
        models[m]={"ratios_dt_008":coarse,"ratios_dt_004":fine,
                   "mae_pp":100*sum(abs(a-b) for a,b in zip(fine,measured))/5,
                   "max_refinement_pp":100*max(abs(a-b) for a,b in zip(coarse,fine))}
    return {"scope":"first five APs, ideal command not native NEURON; archived human command and human normalized current reference, exact biological waveform variant uncertain",
            "source":"Dataverse v3 H_wide.csv, 318542-apclamp_k.py, 318543-amps_k.csv, K_data_fig2.xlsx; both source file checksums verified",
            "crop_ms":[199,307],"temperature_human_c":34,"voltage_shift_mv":0,"ek_mv":-101,
            "measured":ref,"models":models}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(execute(a.directory),indent=2,allow_nan=False)+"\n",encoding="utf8")