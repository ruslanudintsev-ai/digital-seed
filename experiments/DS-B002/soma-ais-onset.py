"""Short pulse onset and axial coupling probe; same cell/budget as pilot."""
import json, numpy as np
from pathlib import Path
# Reuse model definitions but do not run the pilot grid.
source=Path(__file__).with_name("soma-ais-pilot.py").read_text(encoding="utf-8")
exec(compile(source.split("configs=[",1)[0], "soma-ais-pilot.py", "exec"))
def event(v,t,dt):
    cand=np.flatnonzero((v[1:-1]>0)&(v[1:-1]>=v[:-2])&(v[1:-1]>v[2:])&(t[1:-1]>=150))+1
    if not len(cand):return None
    i=int(cand[0]); dv=np.diff(v)/dt
    out={"peak_ms":float(t[i]-150),"peak_mv":float(v[i])}
    for threshold in (10,20,40):
        hits=np.flatnonzero((dv[:i]>=threshold)&(t[:i]>=150))
        out[f"rise{threshold}_ms"]=float(t[hits[0]]-150) if len(hits) else None
    return out
def trial(mode,fna,fk,dt,amp):
    soma,ais,budget=make(mode,fna,fk);p=h.IClamp(soma(.5));p.delay=150;p.dur=5;p.amp=amp/1000
    t=h.Vector().record(h._ref_t);v=h.Vector().record(soma(.5)._ref_v)
    va=h.Vector().record(ais(.5)._ref_v)
    h.dt=dt;h.finitialize(-70);h.continuerun(250)
    t=np.asarray(t);v=np.asarray(v);a=np.asarray(va)
    # Two half-cylinder resistances between centers; no voltage drop across zero-area junction.
    r1=4*soma.Ra*(soma.L/2)/(np.pi*soma.diam**2)*.01
    r2=4*ais.Ra*(ais.L/2)/(np.pi*ais.diam**2)*.01
    r=r1+r2
    current=(v-a)/r*1000 # mV/MOhm -> nA -> pA; positive soma to AIS
    es,ea=event(v,t,dt),event(a,t,dt)
    o={"mode":mode,"dt_ms":dt,"current_pA":amp,"soma":es,"ais":ea,"soma_final_mv":float(v[-1]),"ais_final_mv":float(a[-1]),"axial_r_Mohm":float(r),"ais_center_ri_Mohm":float(ais(.5).ri()),"soma_end_ri_Mohm":float(soma(1).ri()),"max_soma_to_ais_pA":float(max(current)),"max_ais_to_soma_pA":float(-min(current))}
    if es and ea:
        o["soma_minus_ais_ms"]={k:es[k]-ea[k] for k in ("peak_ms","rise10_ms","rise20_ms","rise40_ms") if es[k] is not None and ea[k] is not None}
        k=int(np.argmin(abs(t-(ea["peak_ms"]+150))))
        o["axial_soma_to_ais_at_ais_peak_pA"]=float(current[k])
    assert np.isfinite(v).all() and np.isfinite(a).all()
    return o
f=np.pi*39.50*1.42/AREA
configs=[("uniform",0,0),("Na25",.25,f),("Na50",.5,f),("Na75",.75,f),("Na50K50",.5,.5),("Na75K75",.75,.75)]
rows=[trial(m,n,k,dt,amp) for m,n,k in configs for dt in (.025,.0125,.00625,.003125) for amp in (100,350,700)]
print(json.dumps({"protocol":"Same total channel budgets; 5ms somatic current, 95ms after pulse. Onset proxy: first upward finite-difference crossing of specified slope before first positive local peak; not a direct initiation-site measurement. Positive axial current soma to AIS via geometric center-to-center resistance.","rows":rows},indent=2,allow_nan=False))