"""Exploratory K AP-clamp sensitivity: source crop, history, voltage offset, peak window."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from .wilbers_k_clamp import reference,WAVE_SHA1
from .k_recovery_replay import gates,advance,current
from .neuron import hh_rates

def execute(directory):
    p=directory/"H_wide.csv"
    if hashlib.sha1(p.read_bytes()).hexdigest()!=WAVE_SHA1:raise ValueError("waveform checksum")
    raw=np.loadtxt(p,delimiter=",",skiprows=1)[:round(307*125)+1]
    peaks,_=find_peaks(raw,prominence=50)
    if len(peaks)!=5:raise ValueError("peak count")
    ref=[r["mean"] for r in reference(directory)]
    rows=[]
    dt=.008
    for start_ms in (0,199):
        start=round(start_ms*125)
        for offset in (0,-10):
            v=raw[start:]+offset
            pks=peaks-start
            for model in ("HH","human"):
                if model=="HH":
                    a,b=hh_rates(float(v[0]))[2]; state=(a/(a+b),)
                else:state=gates(float(v[0]))
                vals=np.empty(len(v))
                vals[0]=current(state,float(v[0]),model)
                for j in range(1,len(v)):
                    x=float(v[j]);state=advance(state,x,dt,model);vals[j]=current(state,x,model)
                for lo,hi in ((1,2),(1,4),(2,7)):
                    amps=[float(max(vals[max(0,k-round(lo/dt)):min(len(v),k+round(hi/dt)+1)])) for k in pks]
                    ratios=[a/amps[0] for a in amps]
                    rows.append({"model":model,"crop_start_ms":start_ms,"offset_mv":offset,"peak_window_ms":[-lo,hi],
                                 "ratios":ratios,"mae_pp":100*sum(abs(a-b) for a,b in zip(ratios,ref))/5})
    return {"scope":"sensitivity only, not model selection; -10 mV is hypothetical for K; longer history uses archived prehistory without resets",
            "source":"H_wide.csv checksum verified; 318543-amps_k.csv, K_data_fig2.xlsx", "dt_ms":dt,"rows":rows}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(execute(a.directory),indent=2,allow_nan=False)+"\n",encoding="utf8")