"""Counterfactual removal of membrane-current contributions only after stimulus offset."""
import json,sys
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'cavbk-whole-cell.py').read_text().split("if __name__=='__main__'",1)[0],'cavbk-whole-cell.py','exec'))

def run(mode,amp,dt,scales):
    h.celsius=34;h.dt=dt
    fn,fk=(.25,np.pi*39.50*1.42/AREA) if mode=='Na25' else (.5,.5)
    s,a,_=make(mode,fn,fk)
    for sec in (s,a):enable(sec,p,'joint')
    s.insert('cavbk_diag');z=s(.5).cavbk_diag;z.density=.312
    pulse=h.IClamp(s(.5));pulse.delay=1000;pulse.dur=1000;pulse.amp=amp/1000
    vec=[h.Vector().record(r) for r in (h._ref_t,s(.5)._ref_v,z._ref_ica_diag,z._ref_ik)]
    h.finitialize(-70);h.continuerun(2000)
    z.ca_scale,z.bk_scale=scales
    h.continuerun(4000)
    t,v,ca,bk=map(np.asarray,vec)
    assert np.isfinite(v).all()
    avg=lambda x,l,r:float(np.mean(x[(t>=l)&(t<r)]))
    rest=avg(v,970,1000);post=avg(v,3500,4000)-rest
    return dict(mode=mode,amp=amp,dt=dt,ca_scale=scales[0],bk_scale=scales[1],rest=rest,prestim_spikes=len(peak_indices(t,v,1000,2000)),preoffset_mv=avg(v,1990,2000),post100_200_delta_mv=avg(v,2100,2200)-rest,post1500_2000_delta_mv=post,recovered=abs(post)<2,post_ca_pA=avg(ca,3500,4000)*10*h.area(.5,sec=s),post_bk_pA=avg(bk,3500,4000)*10*h.area(.5,sec=s))

rows=[]
for mode,amp in [('Na25',150),('Na25',200),('Na25',700),('Na50K50',700)]:
    for dt in (.0125,.00625):
        for scales in ((1,1),(0,1),(1,0),(0,0)):
            r=run(mode,amp,dt,scales)
            rows.append(r)
            print(mode,amp,dt,scales,r['prestim_spikes'],r['post1500_2000_delta_mv'],file=sys.stderr,flush=True)
        group=rows[-4:]
        assert len({r['prestim_spikes'] for r in group})==1
        assert np.ptp([r['preoffset_mv'] for r in group])<1e-8
print(json.dumps(dict(scope='Frozen cell, paired density .312, intervention only after 1s stimulus. Current contributions switched without changing local gating; diagnostic counterfactual, not physical channel blockade.',rows=rows),indent=2,allow_nan=False))
