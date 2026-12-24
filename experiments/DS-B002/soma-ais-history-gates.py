"""Counterfactual channel-state test of subthreshold history; no biological intervention claim."""
import json,numpy as np
from pathlib import Path
source=Path(__file__).with_name("soma-ais-pilot.py").read_text(encoding="utf-8")
exec(compile(source.split("configs=[",1)[0],"soma-ais-pilot.py","exec"))
f=np.pi*39.5*1.42/AREA
gates=("h_na_human","h1_k_human","h2_k_human")
def run(mode,dt,pre,intervention):
    fn,fk=(.25,f) if mode=="Na25" else (.5,.5)
    s,a,_=make(mode,fn,fk)
    p=h.IClamp(s(.5));p.delay=150;p.dur=1000;p.amp=pre/1000
    probe=h.IClamp(s(.5));probe.delay=1150;probe.dur=5;probe.amp=.7
    tv=h.Vector().record(h._ref_t);sv=h.Vector().record(s(.5)._ref_v);av=h.Vector().record(a(.5)._ref_v)
    h.dt=dt;h.finitialize(-70)
    def snapshot():return {name:{g:float(getattr(sec(.5),g)) for g in gates} for name,sec in (("soma",s),("ais",a))}
    h.continuerun(149);ref=snapshot()
    h.continuerun(1150);before=snapshot()
    names=("soma","ais") if intervention.startswith("both") else ("ais",)
    selection=gates if intervention.endswith("all") or intervention=="sham" else gates[:1] if intervention.endswith("na") else gates[1:] if intervention.endswith("k") else ()
    for name,sec in (("soma",s),("ais",a)):
        if name in names:
            for g in selection:setattr(sec(.5),g,before[name][g] if intervention=="sham" else ref[name][g])
    after=snapshot();h.continuerun(1250)
    t=np.asarray(tv);vs=np.asarray(sv);va=np.asarray(av)
    assert np.isfinite(vs).all() and np.isfinite(va).all()
    rest=float(va[np.argmin(abs(t-149))])
    idx=np.flatnonzero((va[1:-1]>0)&(va[1:-1]>=va[:-2])&(va[1:-1]>va[2:])&(t[1:-1]>=1150))+1
    prior=bool(np.max(va[(t>=150)&(t<1150)])>0)
    out=dict(mode=mode,dt_ms=dt,pre_current_pA=pre,intervention=intervention,rest=ref,before=before,after=after,prior_spike=prior,final_mv=float(vs[-1]))
    if len(idx):
        i=idx[0];half=(rest+va[i])/2
        l=np.flatnonzero((t[:i]>=1140)&(va[:i]<half));r=np.flatnonzero(va[i:]<half)
        out.update(overshoot_mv=float(va[i]),halfwidth_ms=float((i+r[0]-l[-1])*dt) if len(l) and len(r) else None)
    return out
rows=[]
for mode in ("Na25","Na50K50"):
    for dt in (.0125,.00625):
        rows.append(run(mode,dt,0,"none"))
        for intervention in ("none","sham","ais_na","ais_k","ais_all","both_na","both_k","both_all"):
            rows.append(run(mode,dt,70,intervention))
for x in rows:
    c=next(y for y in rows if y["mode"]==x["mode"] and y["dt_ms"]==x["dt_ms"] and y["pre_current_pA"]==0)
    if x.get("halfwidth_ms") and c.get("halfwidth_ms"):
        x["width_ratio"]=x["halfwidth_ms"]/c["halfwidth_ms"]
        x["overshoot_ratio"]=x["overshoot_mv"]/c["overshoot_mv"]
print(json.dumps(dict(protocol="Model-only instantaneous restoration of selected local inactivation gates at 1150ms to pre-history resting values; sham writes same values. 70pA subthreshold conditioning 1000ms; 700pA 5ms probe. All other states untouched. No intervention used to claim real biological treatment or as a model fix.",rows=rows),indent=2,allow_nan=False))