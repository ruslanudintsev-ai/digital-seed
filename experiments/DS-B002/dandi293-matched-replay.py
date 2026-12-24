"""Replay representative *previously measured* superficial-layer protocols.
No cell parameters changed; match current/duration and 100ms return metric, not individual morphology."""
import json,numpy as np
from pathlib import Path
path=Path(__file__).parent
exec(compile((path/"nav-slow-frequency-grid.py").read_text().split("param=[None]",1)[0],"nav-slow-frequency-grid.py","exec"))
ref=json.loads((path/"dandi293-pilot.json").read_text(encoding="utf-8-sig"))["records"]
# Three superficial records, choose largest accepted positive pulse per record.
# Pre-specified strongest pulse only, not chosen by result.
tests=[(x["sample"],max(x["rows"],key=lambda r:r["amp_pA"])) for x in ref if x["layer"]=="L2/3" and x["rows"]]
def run_compare(mode,p,dt,case):
    sample,r=case;h.celsius=34;h.dt=dt
    fna,fk=(.25,np.pi*39.50*1.42/AREA) if mode=="Na25" else (.5,.5)
    soma,ais,b=make(mode,fna,fk)
    if p:
        for sec in (soma,ais):enable(sec,p,"joint")
    start=1000;dur=r["duration_ms"];stop=start+dur;post=r["post_ms"]
    pulse=h.IClamp(soma(.5));pulse.delay=start;pulse.dur=dur;pulse.amp=r["amp_pA"]/1000
    tv=h.Vector().record(h._ref_t);sv=h.Vector().record(soma(.5)._ref_v);av=h.Vector().record(ais(.5)._ref_v)
    h.finitialize(-70);h.continuerun(stop+post)
    t=np.asarray(tv);s=np.asarray(sv);a=np.asarray(av)
    assert np.isfinite(s).all() and np.isfinite(a).all()
    base=float(np.median(s[(t>=start-30)&(t<start)]));ix=peak_indices(t,s,start,stop);late=(t>=stop-100)&(t<stop)
    tt=t[t>=stop];vv=s[t>=stop];good=abs(vv-base)<2;w=round(100/dt)
    cs=np.r_[0,np.cumsum(good,dtype=np.int64)];hit=np.flatnonzero(cs[w:]-cs[:-w]==w) if len(vv)>=w else []
    return dict(sample=sample,mode=mode,populations=p["populations"] if p else 0,dt_ms=dt,current_pA=r["amp_pA"],duration_ms=dur,post_ms=post,human_peaks=r["peaks"],human_late_peaks=r["last_100ms"],human_late_mv=r["late_mv"],human_return_ms=r["first_100ms_within_2mv_after_ms"],model_peaks=len(ix),model_late_peaks=int(sum(t[i]>=stop-100 for i in ix)),model_late_mv=float(s[late].mean()),model_return_ms=float(tt[hit[0]]-stop) if len(hit) else None,model_rest_mv=base,model_final_mv=float(s[-1]))
param=[None]+[p for p in cal if p["split"]=="all" and p["condition"]=="control"]
rows=[run_compare(m,p,dt,c) for m in ("Na25","Na50K50") for p in param for dt in (.0125,.00625) for c in tests]
print(json.dumps(dict(protocol="Three superficial human pilot records, strongest qualifying pulse per record by current only; replay duration, current increment and post-step observation duration. Model fixed at native simulated rest, not trace-matched baseline or holding current; different detector sampling, cell morphology and recording conditions. Return = first continuous 100ms within 2mV of pre-stimulus median, somatic only. None is censored by observed trace length. No fitting to human response.",rows=rows),indent=2,allow_nan=False))