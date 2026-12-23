"""Replay actual normalized peak-current protocols from eLife 109327 v1.
No parameter fitting to cell behavior. Compare archived and candidate gates."""
import json,numpy as np
from pathlib import Path
from neuron import h
path=Path(__file__).parent
exec(compile((path/"nav-slow-cell.py").read_text().split("checks=[",1)[0],"nav-slow-cell.py","exec"))
ref=json.loads((path/"nav-slow-reference.json").read_text(encoding="utf-8-sig"))["results"]
def assay(p,floor,dt,kind,points,shift):
    h.celsius=23.5;h.dt=dt
    c=h.Section(name="patch");c.L=c.diam=10;c.insert("na_human");c.vshift_na_human=shift
    if p:enable(c,p,floor)
    c.ena=8.314462618*(h.celsius+273.15)/96485.33212*1000*np.log(5)
    z=c(.5)
    vc=h.VClamp(z);vc.dur[0]=1000000;vc.amp[0]=-120
    tv=h.Vector().record(h._ref_t);iv=h.Vector().record(z._ref_ina)
    ans=[]
    for x in points:
        vc.amp[0]=-120;h.finitialize(-120);h.continuerun(200)
        d=x if kind=="entry" else 5000 if kind=="recovery" else 10000
        vv=x if kind=="voltage" else 0
        gap=x if kind=="recovery" else 10
        test=5 if kind=="voltage" else 10
        vc.amp[0]=vv;h.continuerun(200+d)
        vc.amp[0]=-120;h.continuerun(200+d+gap)
        vc.amp[0]=0;h.continuerun(200+d+gap+test)
        t=np.asarray(tv);i=np.asarray(iv)
        peak=lambda lo,hi:float(-np.min(i[(t>lo+dt/2)&(t<=hi+dt/2)]))
        a=peak(200,200+d);b=peak(200+d+gap,200+d+gap+test)
        assert np.isfinite(i).all() and b>0
        ans.append(dict(x=x,conditioning_peak=a,test_peak=b))
    if kind=="voltage":
        denom=max(x["test_peak"] for x in ans)
        for x in ans:x["ratio"]=x["test_peak"]/denom
    else:
        for x in ans:
            assert x["conditioning_peak"]>0
            x["ratio"]=x["test_peak"]/x["conditioning_peak"]
    return ans
rows=[]
for condition in ("control","mouse_PRRT2"):
    p=next(x for x in params if x["condition"]==condition)
    for label in ("baseline","entry_fit","voltage_fit"):
        for kind in ("entry","recovery","voltage"):
            data=ref["nav12_"+kind][condition]
            for dt in (.1,.05):
                result=assay(None if label=="baseline" else p,label,dt,kind,[x["x"] for x in data],0)
                for r,m in zip(result,data):r.update(measured=m["mean"],n=m["n"],sem=m["sem"])
                rows.append(dict(condition=condition,label=label,kind=kind,dt_ms=dt,rmse=float(np.sqrt(np.mean([(r["ratio"]-r["measured"])**2 for r in result]))),points=result))
print(json.dumps(dict(protocol="Human expressed Nav1.2 source methods: 0mV conditioning, -120mV 10ms recovery for entry, 10ms test; 5000ms conditioning and variable recovery for recovery; test-to-conditioning peak normalization. Voltage protocol 10000ms at -110..-10, 10ms recovery, 5ms test, max normalized. Independent initialized sweeps approximate published 15s inter-sweep interval, because all tested slow recovery constants are <=1.1s at -120mV. Nominal ENa 50/10, unshifted aggregate sodium; 23.5C. No new fit or use of soma results.",rows=rows),indent=2,allow_nan=False))