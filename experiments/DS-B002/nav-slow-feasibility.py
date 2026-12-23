"""Static slow-gate sensitivity; no fitted spiking or claim of molecular equivalence."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import root
base=Path(__file__).with_name("soma-ais-equilibria.py").read_text(encoding="utf-8")
exec(compile(base.split("out=[]",1)[0],"soma-ais-equilibria.py","exec"))
params=json.loads(Path(__file__).with_name("nav-slow-fit.json").read_text(encoding="utf-8-sig"))["rows"]
def parts(v,na,k):
    w=v-10
    m=sig((-42.29145668954657-w)/10.231152896063074);nh=sig((w+64.48)/11.02)
    km=sig((-18.406163539758502-w)/19.199550273441083);kh=sig((w+52.61)/13.09)
    return 1e-4*2.3**.9*na*m**3*nh*(v-68),1e-4*k*km**2*(.85*kh+.15)*(v+86)+.0001*(v+70)
out=[]
for parameter in (p for p in params if p["isoform"]=="nav12"):
    for floor_kind in ("voltage_fit","entry_fit"):
        vp=parameter["voltage_fit"];floor=vp["floor"] if floor_kind=="voltage_fit" else parameter["s_inf_0"]
        def slow(v):return floor+(1-floor)*sig((v-vp["half_mv"])/vp["slope_mv"])
        for loc in ("ais","both"):
            for mode,fna,fk in configs:
                ns=NA*AREA*(1-fna)/sa;ks=K*AREA*(1-fk)/sa;na=NA*AREA*fna/aa;ka=K*AREA*fk/aa
                def bal(x):
                    s,a=x;ax=(s-a)/r
                    sn,sk=parts(s,ns,ks);an,ak=parts(a,na,ka)
                    return [(sn*(slow(s) if loc=="both" else 1)+sk)*sa*.01+ax,(an*slow(a)+ak)*aa*.01-ax]
                roots=[]
                for s in np.linspace(-100,60,13):
                    for a in np.linspace(-100,60,13):
                        rr=root(bal,[s,a])
                        if np.max(np.abs(bal(rr.x)))<1e-7 and np.all(abs(rr.x)<150) and not any(np.linalg.norm(rr.x-p)<.001 for p in roots):roots.append(rr.x)
                out.append(dict(condition=parameter["condition"],floor_kind=floor_kind,loc=loc,mode=mode,roots=[dict(s=float(x[0]),a=float(x[1])) for x in sorted(roots,key=lambda x:x[0])],gate_at_minus70=float(slow(-70)),gate_at_0=float(slow(0))))
print(json.dumps(dict(protocol="Static counterfactual conductance factor based on measured human NaV1.2 expression-cell voltage dependence, two alternative floors from voltage vs entry fits; apply to AIS or both as sensitivity only. Native region-specific kinetics and thermal corrections unmeasured; root search not proof of absence or stability. No parameters selected against spike outcomes.",rows=out),indent=2))