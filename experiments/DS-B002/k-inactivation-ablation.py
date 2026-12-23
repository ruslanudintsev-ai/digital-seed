"""Diagnostic ablation of K inactivation; not a proposed physiological model."""
import json,numpy as np
from pathlib import Path
path=Path(__file__).parent
exec(compile((path/"nav-slow-frequency-grid.py").read_text().split("\nparam=[None]",1)[0],"nav-slow-frequency-grid.py","exec"))
p=next(p for p in cal if p["split"]=="all" and p["condition"]=="control" and p["populations"]==2)
def trial(mode,variant,dt,amp):
    h.celsius=34;h.dt=dt
    fna,fk=(.25,np.pi*39.50*1.42/AREA) if mode=="Na25" else (.5,.5)
    s,a,b=make(mode,fna,fk)
    for sec in (s,a):enable(sec,p,"joint")
    # Preserve max conductance and activation kinetics. Remove inactivation only
    # in designated compartment(s); this also changes resting K availability.
    for name,sec in (("soma",s),("ais",a)):
        if variant in (name,"both"):sec(.5).k_human.prop_inact=0
    start=1000;stop=2000
    pulse=h.IClamp(s(.5));pulse.delay=start;pulse.dur=1000;pulse.amp=amp/1000
    vec={"t":h.Vector().record(h._ref_t)}
    for name,sec in (("soma",s),("ais",a)):
        z=sec(.5)
        for k in ("v","ina","ik","i_pas"):
            vec[name+"_"+k]=h.Vector().record(getattr(z,"_ref_"+k))
        vec[name+"_h"]=h.Vector().record(z.na_human_slow2._ref_h)
    h.finitialize(-70);h.continuerun(stop+100)
    q={k:np.asarray(v) for k,v in vec.items()};t=q["t"];v=q["soma_v"]
    assert all(np.isfinite(x).all() for x in q.values())
    ix=peak_indices(t,v,start,stop);late=(t>=stop-100)&(t<stop);base=(t>=start-20)&(t<start)
    result=dict(mode=mode,variant=variant,dt_ms=dt,current_pA=amp,peaks=len(ix),late_peaks=int(sum(t[i]>=stop-100 for i in ix)),last_peak_ms=float(t[ix[-1]]-start) if ix else None,late_range_mv=float(np.ptp(v[late])))
    for name,sec in (("soma",s),("ais",a)):
        area=float(h.area(.5,sec=sec))
        for label,mask in (("rest",base),("late",late)):
            for k in ("v","ina","ik","i_pas","h"):
                result[f"{name}_{label}_{k}"]=float(q[name+"_"+k][mask].mean()*(area*10 if k in ("ina","ik","i_pas") else 1))
    return result
rows=[trial(m,v,dt,i) for m in ("Na25","Na50K50") for v in ("baseline","soma","ais","both") for dt in (.0125,.00625) for i in (0,100,150,200,350,700)]
print(json.dumps(dict(protocol="Frozen joint two-component control Na, same geometry and total maximal K/Na conductance. Diagnostic limiting case prop_inact=0 for aggregate K in soma, AIS, or both; no gate reset, no new kinetics or fitted parameters. A change in excitability may also reflect altered resting K availability. Not a candidate human channel model. Model positive peak criterion, 1s pulses and two numerical timesteps. Currents in pA, inward negative.",rows=rows),indent=2,allow_nan=False))