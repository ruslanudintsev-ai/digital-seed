"""Decompose native equilibria into compartment-specific membrane and axial currents."""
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
    m=g["mode"];s,a,b=make(m,*configs[m])
    r=float(a(.5).ri()+s(1).ri())
    for idx in (0,2):
        v=g["roots"][idx]
        h.dt=.025
        h.finitialize(v["ais_mv"])
        gs={k:float(getattr(a(.5),k)) for k in ("m_na_human","h_na_human","m_k_human","h1_k_human","h2_k_human")}
        h.finitialize(v["soma_mv"]);a(.5).v=v["ais_mv"]
        for k,val in gs.items():setattr(a(.5),k,val)
        h.fcurrent();h.continuerun(2000);h.fcurrent()
        row=dict(mode=m,root_kind="rest" if idx==0 else "depolarized",compartments={})
        axial=(float(s(.5).v)-float(a(.5).v))/r
        for name,sec,ar,ax in (("soma",s,b["soma_area_um2"],axial),("ais",a,b["ais_area_um2"],-axial)):
            z=sec(.5);na=float(z.ina)*ar*.01;k=float(z.ik)*ar*.01;leak=float(z.i_pas)*ar*.01
            row["compartments"][name]=dict(voltage_mv=float(z.v),na_nA=na,k_nA=k,leak_nA=leak,axial_out_nA=ax,residual_nA=na+k+leak+ax,na_h=float(z.h_na_human),k_h1=float(z.h1_k_human),k_h2=float(z.h2_k_human))
        rows.append(row)
print(json.dumps(dict(protocol="Native currents after 2s zero input from analytically derived equilibria, area scaling mA/cm2 * um2 * .01 = nA; outward positive, intracellular axial equal/opposite. No parameter changes.",rows=rows),indent=2,allow_nan=False))