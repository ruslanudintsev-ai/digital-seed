"""Absolute apparent conductance from author activation-clamp protocol, not gbar.
Frozen gate kinetics, physical patch geometry independent of conductance density.
"""
import json,sys
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'cavbk-whole-cell.py').read_text().split("if __name__=='__main__'",1)[0],'cavbk-whole-cell.py','exec'))
def run(ion,gb,shift,slow,dt,area,temp):
    sec=h.Section();sec.L=sec.diam=(area/np.pi)**.5
    configure(sec,gb if ion=='Na' else 0,gb if ion=='K' else 0)
    sec.vshift_na_human=shift;sec.vshift_k_human=shift
    if ion=='Na':
        sec.uninsert('k_human');sec.ena=141
        if slow:enable(sec,p,'joint')
        hold,dur,pre,volts,mask0=-120,10,2,range(-80,15,5),2.02
    else:
        sec.uninsert('na_human');sec.ek=-101
        hold,dur,pre,volts,mask0=-140,500,20,range(-110,60,5),20.4
    sec.uninsert('pas');h.dt=dt;h.celsius=temp
    clamp=h.SEClamp(sec(.5));clamp.rs=1e-7;clamp.dur1=pre;clamp.amp1=hold;clamp.dur2=dur
    refs=[h._ref_t,sec(.5)._ref_v,sec(.5)._ref_ina if ion=='Na' else sec(.5)._ref_ik]
    vec=[h.Vector().record(x) for x in refs]
    rows=[]
    for v in volts:
        rev=sec.ena if ion=='Na' else sec.ek
        if abs(v-rev)<1e-8:continue
        clamp.amp2=v
        h.finitialize(hold);h.continuerun(pre+dur)
        t,vm,i=map(np.asarray,vec);mask=(t>mask0)&(t<pre+dur)
        g=i[mask]/(v-rev)*1e4
        assert np.isfinite(g).all()
        rows.append(dict(v=v,peak_g_pS_um2=float(g.max()),peak_current_pA=float((i[mask].min() if ion=='Na' else i[mask].max())*10*area)))
    best=max(rows,key=lambda x:x['peak_g_pS_um2'])
    return dict(ion=ion,gbar=gb,vshift=shift,slow=slow,dt=dt,area_um2=area,temp=temp,max_apparent_g=best['peak_g_pS_um2'],max_voltage=best['v'],ratio=best['peak_g_pS_um2']/gb,rows=rows)
rows=[]
for ion,coeff,dt,temp in [('Na',NA,.01,25),('K',K,.1,34)]:
    for shift in (0,-10):
        for slow in (False,True) if ion=='Na' else (False,):
            for d in (dt,dt/2):
                rows.append(run(ion,coeff,shift,slow,d,300,temp))
# Linear scaling/area invariance test for unchanged native gates; patch conductance anchors are observed, not gbar.
for ion,gb,dt,temp in [('Na',5.9,.005,25),('K',31.2,.05,34)]:
    for area in (300,950.36):
        rows.append(run(ion,gb,0,False,dt,area,temp))
print(json.dumps(dict(scope='Author activation clamp replay from 326242-channel_tools.py, Na 25C -120/2ms then 10ms, K 34C -140/20ms then 500ms, source reversal potentials +141/-101. Ideal voltage clamp and fixed initial gates, no filter or patch access fit. Compare apparent peak chord conductance, not fitted coefficient. Exact Fig5H density protocol not established.',rows=rows),indent=2,allow_nan=False))
