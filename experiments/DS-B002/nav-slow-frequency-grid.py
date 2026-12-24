"""Map sustained response versus injected current; no new parameter fitting."""
import json,numpy as np
from pathlib import Path
path=Path(__file__).parent
exec(compile((path/"nav-slow-joint-cell.py").read_text().split("rows=[trial_joint",1)[0],"nav-slow-joint-cell.py","exec"))
def peak_indices(t,v,lo,hi):
    out=[]
    for i in np.flatnonzero((v[1:-1]>0)&(v[1:-1]>=v[:-2])&(v[1:-1]>v[2:])&(t[1:-1]>=lo)&(t[1:-1]<hi))+1:
        if not out or np.min(v[out[-1]:i])<-20:out.append(i)
    return out
def run(mode,p,dt,amp):
    h.celsius=34;h.dt=dt
    fna,fk=(.25,np.pi*39.50*1.42/AREA) if mode=="Na25" else (.5,.5)
    soma,ais,b=make(mode,fna,fk)
    if p:
        for sec in (soma,ais):enable(sec,p,"joint")
    start=1000;stop=start+1000
    pulse=h.IClamp(soma(.5));pulse.delay=start;pulse.dur=1000;pulse.amp=amp/1000
    tv=h.Vector().record(h._ref_t);sv=h.Vector().record(soma(.5)._ref_v);av=h.Vector().record(ais(.5)._ref_v)
    h.finitialize(-70);h.continuerun(stop+100)
    t=np.asarray(tv);s=np.asarray(sv);a=np.asarray(av)
    assert np.isfinite(s).all() and np.isfinite(a).all()
    ix=peak_indices(t,s,start,stop);sp=t[ix]-start
    late=(t>=stop-100)&(t<stop)
    isi=np.diff(sp)
    return dict(mode=mode,populations=p["populations"] if p else 0,dt_ms=dt,current_pA=amp,spikes=len(ix),last_500ms=int(np.sum(sp>=500)),last_100ms=int(np.sum(sp>=900)),times_ms=sp.tolist(),last_isi_ms=float(isi[-1]) if len(isi) else None,late_soma_mean_mv=float(s[late].mean()),late_ais_mean_mv=float(a[late].mean()),late_soma_range_mv=float(np.ptp(s[late])),late_ais_range_mv=float(np.ptp(a[late])))
param=[None]+[p for p in cal if p["split"]=="all" and p["condition"]=="control"]
rows=[run(m,p,dt,i) for m in ("Na25","Na50K50") for p in param for dt in (.025,.0125) for i in (0,40,60,70,80,90,100,120,150,200,350,500,700)]
print(json.dumps(dict(protocol="Fixed prior two-compartment configurations, original or one/two population joint control slow Na. 1s pre-equilibration at -70mV, 1s constant injection, 100ms after. Positive peak detection separated by repolarization below -20mV. Counts by late windows; not fitted against biological neuron responses. Same conductance budgets, 34C slow rates unscaled. No production changes.",rows=rows),indent=2,allow_nan=False))