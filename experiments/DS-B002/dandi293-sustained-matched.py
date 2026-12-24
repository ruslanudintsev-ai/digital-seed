"""Matched sustained-firing superficial records and model channel-state diagnostics."""
import json,numpy as np,sys
from pathlib import Path
path=Path(__file__).parent
exec(compile((path/"nav-slow-frequency-grid.py").read_text().split("\nparam=[None]",1)[0],"nav-slow-frequency-grid.py","exec"))
source=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))["protocols"]
def trial(m,p,dt,r):
    h.celsius=34;h.dt=dt
    fn,fk=(.25,np.pi*39.50*1.42/AREA) if m=="Na25" else (.5,.5)
    s,a,_=make(m,fn,fk)
    if p:
        for sec in (s,a):enable(sec,p,"joint")
    start=1000;stop=start+r["duration"]*1000
    pulse=h.IClamp(s(.5));pulse.delay=start;pulse.dur=stop-start;pulse.amp=r["amp"]/1000
    vec={"t":h.Vector().record(h._ref_t)}
    for name,sec in (("soma",s),("ais",a)):
        z=sec(.5)
        for k in ("v","ina","ik","i_pas","h1_k_human","h2_k_human"):
            vec[name+"_"+k]=h.Vector().record(getattr(z,"_ref_"+k))
        if p:
            for k in ("h","s","s2"):
                vec[name+"_"+k]=h.Vector().record(getattr(z.na_human_slow2,"_ref_"+k))
        else:vec[name+"_h"]=h.Vector().record(z._ref_h_na_human)
    h.finitialize(-70);h.continuerun(stop+50)
    q={k:np.asarray(v) for k,v in vec.items()};t=q["t"];v=q["soma_v"]
    assert all(np.isfinite(x).all() for x in q.values())
    ix=peak_indices(t,v,start,stop);late=(t>=stop-100)&(t<stop)
    early=(t>=start)&(t<min(start+100,stop));base=(t>=start-20)&(t<start)
    record=dict(model_peaks=len(ix),late_peaks=int(sum(t[i]>=stop-100 for i in ix)),late_mv=float(v[late].mean()),last_peak_ms=float(t[ix[-1]]-start) if ix else 0,human_peaks=r["peaks"],human_late_peaks=r["late_n"],human_late_mv=r["late_mv"])
    # Ionic currents in mA/cm2 converted to pA by area * 10; outward positive.
    for name,sec in (("soma",s),("ais",a)):
        area=float(h.area(.5,sec=sec))
        for label,mask in (("baseline",base),("early",early),("late",late)):
            for k in ("v","ina","ik","i_pas","h","h1_k_human","h2_k_human")+(("s","s2") if p else ()):
                x=q[name+"_"+k][mask]
                record[f"{name}_{label}_{k}"]=float(x.mean()*(area*10 if k in ("ina","ik","i_pas") else 1))
        # Local state at deepest trough after first peak, if it exists.
        if len(ix):
            j=ix[0]+int(np.argmin(v[ix[0]:min(len(v),ix[0]+round(30/dt))]))
            for k in ("v","h","h1_k_human","h2_k_human")+(("s","s2") if p else ()):
                record[f"{name}_post_first_{k}"]=float(q[name+"_"+k][j])
    return record
params=[None]+[p for p in cal if p["split"]=="all" and p["condition"]=="control"]
summary=[]
for m in ("Na25","Na50K50"):
    for p in params:
        coarse=[trial(m,p,.0125,r) for r in source]
        fine=[trial(m,p,.00625,r) for r in source]
        avg=lambda a:float(np.mean(a))
        med=lambda a:float(np.median(a))
        result=dict(mode=m,populations=p["populations"] if p else 0,n=len(fine),
                    human_peaks_median=med([r["human_peaks"] for r in fine]),model_peaks_median=med([r["model_peaks"] for r in fine]),
                    count_mae=avg([abs(r["human_peaks"]-r["model_peaks"]) for r in fine]),late_mv_mae=avg([abs(r["human_late_mv"]-r["late_mv"]) for r in fine]),
                    model_late_spiking=sum(r["late_peaks"]>0 for r in fine),
                    count_pair_agreement=sum(x["model_peaks"]==y["model_peaks"] for x,y in zip(coarse,fine)),
                    late_pair_agreement=sum((x["late_peaks"]>0)==(y["late_peaks"]>0) for x,y in zip(coarse,fine)))
        result["state_medians"]={k:med([r[k] for r in fine if k in r]) for k in fine[0] if k.startswith(("soma_","ais_"))}
        summary.append(result)
print(json.dumps(dict(protocol="DANDI 000293 superficial layer text, one maximum-current accepted square step with positive peak in last 100ms per record. No individual source identifiers in results. Same frozen models, current increment/duration only; current density mA/cm2 converted to pA by 10*area(um2); inward negative. State summaries are model-only and cannot uniquely identify missing biological current. No fit. Two timesteps.",summary=summary),indent=2,allow_nan=False))