"""Native finite-time test of analytically identified equilibrium states."""
import json,numpy as np
from pathlib import Path
root=Path(__file__).parent
source=(root/"soma-ais-pilot.py").read_text(encoding="utf-8")
exec(compile(source.split("configs=[",1)[0],"soma-ais-pilot.py","exec"))
ref=json.loads((root/"soma-ais-equilibria.json").read_text(encoding="utf-8-sig"))
f=np.pi*39.50*1.42/AREA
configs={"uniform":(0,0),"Na25":(.25,f),"Na50":(.5,f),"Na75":(.75,f),"Na50K50":(.5,.5),"Na75K75":(.75,.75)}
rows=[]
for g in ref["rows"]:
    mode=g["mode"];s,a,_=make(mode,*configs[mode])
    for idx,x in enumerate(g["roots"]):
        for dt in (.025,.0125):
            for perturb in (-.5,0,.5):
                h.dt=dt
                h.finitialize(x["soma_mv"])
                # Initialize distinct local gates from separate uniform voltage evaluations.
                ga={k:float(getattr(a(.5),k)) for k in ("m_na_human","h_na_human","m_k_human","h1_k_human","h2_k_human")}
                h.finitialize(x["ais_mv"])
                ga={k:float(getattr(a(.5),k)) for k in ga}
                h.finitialize(x["soma_mv"])
                a(.5).v=x["ais_mv"];s(.5).v=x["soma_mv"]+perturb
                for k,v in ga.items():setattr(a(.5),k,v)
                h.fcurrent();h.continuerun(2000)
                assert np.isfinite([s(.5).v,a(.5).v]).all()
                rows.append(dict(mode=mode,root_index=idx,dt_ms=dt,perturb_soma_mv=perturb,final_soma_mv=float(s(.5).v),final_ais_mv=float(a(.5).v)))
print(json.dumps(dict(protocol="Start analytic roots with local equilibrium gate initialization, perturb only soma +/-0.5mV, integrate 2s without input. Finite-time local test, not proof global stability; native and analytic rates differ slightly.",rows=rows),indent=2,allow_nan=False))