"""Test unchanged cell configurations with jointly calibrated slow currents."""
import json,numpy as np
from pathlib import Path
path=Path(__file__).parent
exec(compile((path/"nav-slow-joint-replay.py").read_text().split("rows=[]\nfor p in cal:",1)[0],"nav-slow-joint-replay.py","exec"))
def trial_joint(mode,p,dt,amp,duration):
    h.celsius=34;h.dt=dt
    fna,fk=(.25,np.pi*39.50*1.42/AREA) if mode=="Na25" else (.5,.5)
    soma,ais,b=make(mode,fna,fk)
    for sec in (soma,ais):enable(sec,p,"joint")
    start=2000;stop=start+duration;end=stop+5000
    pulse=h.IClamp(soma(.5));pulse.delay=start;pulse.dur=duration;pulse.amp=amp/1000
    probe=h.IClamp(soma(.5));probe.delay=end;probe.dur=5;probe.amp=.7
    tv=h.Vector().record(h._ref_t);sv=h.Vector().record(soma(.5)._ref_v);av=h.Vector().record(ais(.5)._ref_v)
    gs=[h.Vector().record(soma(.5).na_human_slow2._ref_s),h.Vector().record(soma(.5).na_human_slow2._ref_s2)]
    h.finitialize(-70);h.continuerun(end+500)
    t=np.asarray(tv);s=np.asarray(sv);a=np.asarray(av)
    assert np.isfinite(s).all() and np.isfinite(a).all()
    for g in gs:
        g=np.asarray(g);assert np.isfinite(g).all() and g.min()>=-1e-8 and g.max()<=1+1e-8
    at=lambda x,v:float(x[np.argmin(abs(t-v))])
    rest=at(s,start-1);ra=at(a,start-1);pre=at(s,end-1);pa=at(a,end-1)
    return dict(mode=mode,condition=p["condition"],populations=p["populations"],split=p["split"],dt_ms=dt,current_pA=amp,duration_ms=duration,rest_mv=rest,ais_rest_mv=ra,soma_peaks=count(s,t,start,stop+100),ais_peaks=count(a,t,start,stop+100),late_stim_mv=at(s,stop-dt),pre_probe_mv=pre,ais_pre_probe_mv=pa,recovered_2mv=abs(pre-rest)<2 and abs(pa-ra)<2,probe_peaks=count(s,t,end,end+100),final_mv=float(s[-1]))
rows=[trial_joint(mode,p,dt,amp,dur) for p in cal if p["split"]=="all" for mode in ("Na25","Na50K50") for dt in (.025,.0125) for amp,dur in ((700,5),(100,500),(350,500),(700,500))]
print(json.dumps(dict(protocol="Joint all-point calibration frozen from isolated expression cells, single human neuron hypothesis with soma and AIS. Same previous current clamp protocols, conductance budgets and geometry. Slow gate unadjusted between 23.5 and 34C. No cell outcome fitting.",rows=rows),indent=2,allow_nan=False))