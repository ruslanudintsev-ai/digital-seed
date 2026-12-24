"""Replay the archived Wilbers H_wide command, using independent analytic gates."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from .allen_na_clamp import clamp
from .ion_reference import verified_rows,number,summary

WAVE_SHA1="e209550ce746483de580459f7d8e40de91ec3667"

def waveform(directory):
    p=directory/"H_wide.csv"
    if hashlib.sha1(p.read_bytes()).hexdigest()!=WAVE_SHA1:
        raise ValueError("Waveform checksum mismatch")
    v=np.loadtxt(p,delimiter=",",skiprows=1)-10
    peaks,_=find_peaks(v,prominence=50)
    if len(peaks)!=240:
        raise ValueError("Unexpected AP count")
    # Same initial crop as author's published first-five code.
    first=round(199*125)
    last=peaks[199]+round(7*125)+1
    return v[first:last],peaks[:200]-first

def relative_currents(v,dt,peaks,configuration,refinements=(53,141)):
    state=clamp(v,dt,configuration)
    result={}
    for reversal in refinements:
        inward=state[:,0]**3*state[:,1]*(reversal-v)
        heights=[]
        for k in peaks:
            l=max(0,k-round(2/dt));r=min(len(v),k+round(2/dt)+1)
            heights.append(float(np.max(inward[l:r])))
        if heights[0]<=0:raise ArithmeticError("Initial current not positive")
        result[str(reversal)]=(np.asarray(heights)/heights[0]).tolist()
    return result

def reference(directory):
    rows=verified_rows(directory/"Na_data_fig2.xlsx")
    return {s:[summary(number(r.get(f"relative_amp_Hwide_{i}")) for r in rows
                          if r["Filename"].startswith(s)) for i in range(1,201)]
            for s in ("H","M")}

def execute(directory):
    v,peaks=waveform(directory);dt=.008
    ref=reference(directory)
    result={}
    for config in ("hh","human_m","human_h","human"):
        ratios=relative_currents(v,dt,peaks,config)
        # convergence on original first-five window; keep waveform history
        stop=peaks[4]+round(7/dt)+1
        small=v[:stop]
        refined=np.interp(np.arange(2*len(small)-1)*dt/2,np.arange(len(small))*dt,small)
        fine=relative_currents(refined,dt/2,2*peaks[:5],config)
        result[config]={}
        for reversal,values in ratios.items():
            measured=np.array([r["mean"] for r in ref["H"]])
            result[config][reversal]=dict(relative_peaks=values,
                mae_all200=float(np.mean(np.abs(np.array(values)-measured))),
                first5_max_resolution_delta=float(np.max(np.abs(np.array(values[:5])-fine[reversal]))))
        print(config,[(k, round(x["relative_peaks"][199],4),round(x["mae_all200"],4)) for k,x in result[config].items()],flush=True)
    return dict(scope="archived Hwide waveform, first 200 of 240 APs, direct normalized current reference; not native NEURON reproduction",
                source_sha1=WAVE_SHA1,dt_ms=dt,source_crop_start_ms=199,temperature_human_c=34,
                voltage_shift_mv=-10,reversals_mv=[53,141],measured=ref,models=result)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(execute(a.directory),indent=2,allow_nan=False)+"\n",encoding="utf8")
