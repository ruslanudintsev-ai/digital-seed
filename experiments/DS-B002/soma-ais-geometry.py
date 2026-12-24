"""Geometry and axial-resistivity sensitivity, no fitting to human response."""
import json,numpy as np
from pathlib import Path
source=Path(__file__).with_name("soma-ais-pilot.py").read_text(encoding="utf-8")
exec(compile(source.split("configs=[",1)[0],"soma-ais-pilot.py","exec"))
def make_geometry(length,diam,ra,fn,fk):
    soma=h.Section(name="soma");ais=h.Section(name="ais")
    ais.L=length;ais.diam=diam;aa=float(h.area(.5,sec=ais));sa=AREA-aa
    soma.L=soma.diam=(sa/np.pi)**.5
    if fk is None:fk=aa/AREA
    configure(soma,NA*AREA*(1-fn)/sa,K*AREA*(1-fk)/sa)
    configure(ais,NA*AREA*fn/aa,K*AREA*fk/aa)
    soma.Ra=ais.Ra=ra;ais.connect(soma(1),0)
    assert abs(h.area(.5,sec=soma)+h.area(.5,sec=ais)-AREA)<1e-6
    assert abs(sa*soma.gbar_na_human+aa*ais.gbar_na_human-NA*AREA)<1e-5
    assert abs(sa*soma.gbar_k_human+aa*ais.gbar_k_human-K*AREA)<1e-5
    return soma,ais
def trial(length,diam,ra,mode,dt,duration):
    fn,fk=(.25,None) if mode=="Na25" else (.5,.5)
    soma,ais=make_geometry(length,diam,ra,fn,fk)
    p=h.IClamp(soma(.5));p.delay=150;p.dur=duration;p.amp=.7
    tv=h.Vector().record(h._ref_t);sv=h.Vector().record(soma(.5)._ref_v);av=h.Vector().record(ais(.5)._ref_v)
    h.dt=dt;h.finitialize(-70);h.continuerun(150+duration+500)
    t=np.asarray(tv);s=np.asarray(sv);a=np.asarray(av)
    def indices(x):
        ix=np.flatnonzero((x[1:-1]>0)&(x[1:-1]>=x[:-2])&(x[1:-1]>x[2:])&(t[1:-1]>=150))+1
        out=[]
        for i in ix:
            if not out or np.min(x[out[-1]:i])<-20:out.append(i)
        return out
    def onset(x,ix):
        if not ix:return None
        ids=np.flatnonzero((np.diff(x)[:ix[0]]/dt>=20)&(t[:ix[0]]>=150))
        return float(t[ids[0]]-150) if len(ids) else None
    si,ai=indices(s),indices(a);os,oa=onset(s,si),onset(a,ai)
    r=float(ais(.5).ri()+soma(1).ri())
    pre=float(s[np.argmin(abs(t-149))]);rec=abs(float(s[-1])-pre)<2 and abs(float(a[-1])-float(a[np.argmin(abs(t-149))]))<2
    assert np.isfinite(s).all() and np.isfinite(a).all()
    return dict(length_um=length,diameter_um=diam,ra_ohm_cm=ra,mode=mode,dt_ms=dt,duration_ms=duration,axial_r_Mohm=r,soma_peaks=len(si),ais_peaks=len(ai),soma_minus_ais_onset_ms=os-oa if os is not None and oa is not None else None,soma_final_mv=float(s[-1]),ais_final_mv=float(a[-1]),rest_mv=pre,recovered_2mv=bool(rec))
# Factorial +/- one reported SD independently, not a sampled biological distribution.
geometry=[(l,d,200) for l in (33.4,39.5,45.6) for d in (1.22,1.42,1.62)]+[(39.5,1.42,r) for r in (100,300)]
rows=[trial(l,d,r,m,dt,dur) for l,d,r in geometry for m in ("Na25","Na50K50") for dur in (5,500) for dt in (.0125,.00625)]
print(json.dumps(dict(protocol="Ostos LIII mean +/- one SD lengths/diameters independently (not covariance or population sampling); Ra 100/200/300 ohm cm sensitivity only. Fixed total membrane area, channel budgets, same kinetics. 700 pA at soma for 5/500ms, 500ms recovery. Recovery requires both compartments within 2mV of own baseline. No human equivalence.",rows=rows),indent=2,allow_nan=False))