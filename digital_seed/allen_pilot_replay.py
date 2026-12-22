"""Exploratory Allen pilot replay with untouched default LIF/HH models.

Not an independent validation or fit; HH effective area is an explicit assumption.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from .allen_protocol import audit, physical
from .official_b001 import run, rest_state

def density(pA, area_um2):
    if area_um2<=0:raise ValueError("Positive area required")
    return pA*100/area_um2

def observe(v,rate,start,end):
    dt=1000/rate
    l,r=round(start/dt),round(end/dt)
    base=float(np.median(v[l-round(20/dt):l]))
    steady=float(np.median(v[r-round(20/dt):r]))
    peaks,_=find_peaks(v[l:r],height=0,prominence=25,distance=max(1,round(1/dt)))
    return dict(baseline_mv=base,end_mv=steady,delta_mv=steady-base,
                detected_peaks=len(peaks),
                first_peak_ms=float(peaks[0]*dt) if len(peaks) else None)

def execute(path):
    import h5py
    protocol=audit(path) # frozen known pilot, checksum required
    chosen=[x for x in protocol["sweeps"] if x["classification"]=="recognized" and x["phases"]["main"]["duration_ms"]==1000]
    rows=[]
    with h5py.File(path) as f:
        acq={int(g.attrs["sweep_number"]):g for g in f["acquisition"].values()}
        for row in chosen:
            g=acq[row["sweep"]]
            v=physical(g["data"],"volts",1000)
            probe,m,r=(row["phases"][n] for n in ("prepulse","main","recovery"))
            onset=m["start_ms"]
            end=onset+m["duration_ms"]
            reference=observe(v,row["rate_hz"],onset,end)
            result=dict(sweep=row["sweep"],current_pA=m["current_pA"],human=reference,models=[])
            parts=[(0.,probe["start_ms"]), (probe["current_pA"],probe["duration_ms"]),
                   (0.,onset-probe["start_ms"]-probe["duration_ms"]),
                   (m["current_pA"],m["duration_ms"]),(0.,200.)]
            for kind,area,dt in (("lif",None,.05),("hh",2000.,.02),("hh",10000.,.02)):
                convert=lambda p: p if area is None else density(p,area)
                phases=[(duration,convert(amp)) for amp,duration in parts]
                # Endpoints are rounded by run; obtain the same actual phase boundaries.
                actual_onset=sum(round(duration/dt)*dt for _,duration in parts[:3])
                actual_end=actual_onset+round(m["duration_ms"]/dt)*dt
                try:
                    y,_,spikes=run(kind,dt,phases,rest_state(kind,dt))
                    o=observe(y[:,0],1000/dt,actual_onset,actual_end)
                    o.update(spikes=int(np.sum((spikes>=actual_onset)&(spikes<actual_end))))
                    result["models"].append(dict(model=kind,area_um2=area,dt_ms=dt,observations=o))
                except (ArithmeticError,ValueError,OverflowError) as e:
                    result["models"].append(dict(model=kind,area_um2=area,dt_ms=dt,error=str(e)))
            rows.append(result)
            print(row["sweep"],reference["detected_peaks"],
                  [(m["model"],m["area_um2"],m.get("observations",{}).get("spikes"),m.get("error")) for m in result["models"]],flush=True)
    return dict(scope="one known ingestion pilot; exploratory; no fits or validation",
                source_sha256=protocol["sha256"],area_assumptions_um2=[2000,10000],rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(execute(a.file),indent=2,allow_nan=False)+"\n",encoding="utf8")
