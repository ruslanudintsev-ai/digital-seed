"""Recovery latency and post-recovery spike convergence without new fitting."""
import json,numpy as np
from pathlib import Path
path=Path(__file__).parent
exec(compile((path/"nav-slow-joint-cell.py").read_text().split("rows=[trial_joint",1)[0],"nav-slow-joint-cell.py","exec"))
def run(mode,p,dt,gap):
    h.celsius=34;h.dt=dt
    fna,fk=(.25,np.pi*39.50*1.42/AREA) if mode=="Na25" else (.5,.5)
    soma,ais,b=make(mode,fna,fk)
    for sec in (soma,ais):enable(sec,p,"joint")
    start=2000;stop=start+500;end=stop+gap
    pulse=h.IClamp(soma(.5));pulse.delay=start;pulse.dur=500;pulse.amp=.7
    probe=h.IClamp(soma(.5));probe.delay=end;probe.dur=5;probe.amp=.7
    tv=h.Vector().record(h._ref_t);sv=h.Vector().record(soma(.5)._ref_v);av=h.Vector().record(ais(.5)._ref_v)
    h.finitialize(-70);h.continuerun(end+500)
    t=np.asarray(tv);s=np.asarray(sv);a=np.asarray(av)
    assert np.isfinite(s).all() and np.isfinite(a).all()
    at=lambda x,v:float(x[np.argmin(abs(t-v))])
    r=at(s,start-1);ra=at(a,start-1)
    within=(abs(s-r)<2)&(abs(a-ra)<2)
    ids=np.flatnonzero((t>=stop)&(t<end))
    hits=ids[within[ids]]
    pre=at(s,end-dt);pa=at(a,end-dt)
    return dict(mode=mode,populations=p["populations"],dt_ms=dt,gap_ms=gap,first_return_ms=float(t[hits[0]]-stop) if len(hits) else None,rest_mv=r,pre_probe_mv=pre,ais_pre_probe_mv=pa,recovered_2mv=bool(abs(pre-r)<2 and abs(pa-ra)<2),probe_peaks=count(s,t,end,end+100),probe_max_mv=float(np.max(s[(t>=end)&(t<end+100)])),final_mv=float(s[-1]))
params=[p for p in cal if p["split"]=="all" and p["condition"]=="control"]
rows=[run(m,p,dt,g) for p in params for m in ("Na25","Na50K50") for dt in (.0125,.00625) for g in (10,50,100,200,500,1000,2000,5000)]
print(json.dumps(dict(protocol="Control human expressed NaV1.2 joint fits only, unchanged conductance budgets and two geometries. 700pA 500ms stimulation, independent run per gap, 700pA/5ms probe. First return within 2mV in both sections is not permanent recovery; probe count includes 100ms window. Two step sizes, no fitting to cell outputs; 34C unadjusted slow parameters.",rows=rows),indent=2,allow_nan=False))