"""Compare existing cell response to subthreshold prehistory. No new kinetics."""
import json,numpy as np
from pathlib import Path
source=Path(__file__).with_name("soma-ais-pilot.py").read_text(encoding="utf-8")
exec(compile(source.split("configs=[",1)[0],"soma-ais-pilot.py","exec"))
f=np.pi*39.5*1.42/AREA
def run(mode,dt,pre,regime):
    fn,fk=(.25,f) if mode=="Na25" else (.5,.5)
    s,a,_=make(mode,fn,fk)
    p=h.IClamp(s(.5)); p.delay=150; p.dur=1000 if regime=="depol" else 800; p.amp=pre/1000 if regime!="control" else 0
    # 200ms at zero injected current (not voltage-clamp hyperpolarization).
    probe=h.IClamp(s(.5));probe.delay=1150;probe.dur=5;probe.amp=.7
    tv=h.Vector().record(h._ref_t);sv=h.Vector().record(s(.5)._ref_v);av=h.Vector().record(a(.5)._ref_v)
    h.dt=dt;h.finitialize(-70);h.continuerun(1250)
    t=np.asarray(tv);vs=np.asarray(sv);va=np.asarray(av)
    mask=(t>=150)&(t<1150);rest=float(va[np.argmin(abs(t-149))])
    # Exclude spikes during conditioning from valid subthreshold comparisons.
    prior=bool(np.max(vs[mask])>0 or np.max(va[mask])>0)
    preV=float(va[np.argmin(abs(t-(1149 if regime=="depol" else 949)))])
    idx=np.flatnonzero((va[1:-1]>0)&(va[1:-1]>=va[:-2])&(va[1:-1]>va[2:])&(t[1:-1]>=1150))+1
    accepted=[]
    for i in idx:
        if not accepted or np.min(va[accepted[-1]:i])<-20:accepted.append(i)
    idx=accepted
    out=dict(mode=mode,dt_ms=dt,pre_current_pA=pre,regime=regime,prior_spike=prior,rest_mv=rest,conditioning_delta_mv=preV-rest,probe_baseline_mv=float(va[np.argmin(abs(t-1149.9))]),final_mv=float(vs[-1]),peak_count=len(idx))
    if len(idx):
        i=idx[0];half=(rest+va[i])/2
        l=np.flatnonzero((t[:i]>=1140)&(va[:i]<half));r=np.flatnonzero(va[i:]<half)
        out["overshoot_mv"]=float(va[i]);out["halfwidth_ms"]=float((i+r[0]-l[-1])*dt) if len(l) and len(r) else None
    assert np.isfinite(vs).all() and np.isfinite(va).all()
    return out
rows=[run(m,dt,p,r) for m in ("Na25","Na50K50") for dt in (.0125,.00625) for p,r in [(0,"control")]+[(p,r) for p in (10,20,30,40,50,60,70,80,90,100) for r in ("depol","rest200")]]
for x in rows:
    c=next(y for y in rows if y["mode"]==x["mode"] and y["dt_ms"]==x["dt_ms"] and y["regime"]=="control")
    if not x["prior_spike"] and x.get("halfwidth_ms") and c.get("halfwidth_ms"):
        x["width_ratio"]=x["halfwidth_ms"]/c["halfwidth_ms"]
        x["overshoot_ratio"]=x["overshoot_mv"]/c["overshoot_mv"]
print(json.dumps(dict(protocol="Existing two-compartment cells. 10–100 pA conditioning for 1000ms or 800ms followed by 200ms zero current, then 700pA 5ms probe. Relative width uses fixed resting axonal baseline; source measured bleb >50um with distinct depol/hyperpol current, not AIS, so qualitative comparison only; subthreshold failures excluded explicitly. Not fitted.",rows=rows),indent=2,allow_nan=False))