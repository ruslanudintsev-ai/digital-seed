"""Measure adaptation signatures in the verified Allen single-cell pilot.

Spikes are somatic voltage observations, not measurements of channel currents.
No model calibration or causal attribution is performed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks, savgol_filter
from .allen_protocol import audit, physical


def measure(v, rate, dv_threshold=20., smooth_ms=.22):
    v=np.asarray(v,dtype=float)
    dt=1000/rate
    window=max(5,round(smooth_ms/dt))
    if window%2==0: window+=1
    dv=savgol_filter(v,window,3,deriv=1,delta=dt)
    peaks,_=find_peaks(v,height=0,prominence=25,distance=max(1,round(1/dt)))
    events=[]
    for i,k in enumerate(peaks):
        lo=max(0,k-round(5/dt))
        if i: lo=max(lo,peaks[i-1]+1)
        crossings=np.flatnonzero(dv[lo:k]>=dv_threshold)
        onset=lo+crossings[0] if len(crossings) else None
        hi=min(len(v),k+1+round(10/dt))
        if i+1<len(peaks): hi=min(hi,peaks[i+1])
        events.append(dict(peak_ms=float(k*dt),peak_mv=float(v[k]),
                           threshold_mv=float(v[onset]) if onset is not None else None,
                           upstroke_mv_ms=float(np.max(dv[onset:k+1])) if onset is not None else None,
                           postpeak_min_mv=float(np.min(v[k+1:hi])) if hi>k+1 else None))
    result=dict(count=len(events),events=events,early_late=None)
    if len(events)>=6:
        def compare(key):
            a=[x[key] for x in events[:3]]; b=[x[key] for x in events[-3:]]
            if any(x is None for x in a+b): return None
            x,y=float(np.mean(a)),float(np.mean(b))
            return dict(early=x,late=y,change=y-x)
        result["early_late"]={key:compare(key) for key in
            ("threshold_mv","upstroke_mv_ms","peak_mv","postpeak_min_mv")}
        isi=np.diff(peaks)*dt
        if len(isi)>=6:
            result["early_late"]["isi_ms"]=dict(early=float(np.mean(isi[:3])),
                late=float(np.mean(isi[-3:])),change=float(np.mean(isi[-3:])-np.mean(isi[:3])))
    return result


def execute(path):
    import h5py
    protocol=audit(path)
    rows=[]
    with h5py.File(path) as f:
        acq={int(g.attrs["sweep_number"]):g for g in f["acquisition"].values()}
        for row in protocol["sweeps"]:
            if row["classification"]!="recognized": continue
            m=row["phases"]["main"]
            if m["duration_ms"]!=1000 or m["current_pA"]<=0: continue
            v=physical(acq[row["sweep"]]["data"],"volts",1000)[m["start_index"]:m["end_index"]]
            result=measure(v,row["rate_hz"])
            sensitivity=[]
            for cutoff in (10.,20.,30.):
                for smoothing in (.14,.22,.30):
                    alt=measure(v,row["rate_hz"],cutoff,smoothing)
                    sensitivity.append(dict(dv_threshold_mv_ms=cutoff,smooth_ms=smoothing,
                                            early_late=alt["early_late"]))
            rows.append(dict(sweep=row["sweep"],current_pA=m["current_pA"],**result,
                             sensitivity=sensitivity))
    return dict(scope="one known Allen current-clamp pilot; exploratory AP shape and interval signatures, not ionic currents or causal identification",
                source_sha256=protocol["sha256"],derivative="Savitzky-Golay polynomial order 3",
                primary_dv_threshold_mv_ms=20.,primary_smooth_ms=.22,postpeak_window_ms=10,
                rows=sorted(rows,key=lambda x:x["current_pA"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("file",type=Path); p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(execute(a.file),indent=2,allow_nan=False)+"\n",encoding="utf8")
