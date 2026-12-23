"""Separate local CaV-BK somatic membrane area from electrical load, without changing Na/K.
Two reference reconstructed volumes; no physical dendrite model or native density claim.
"""
import json,sys
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'cavbk-calcium-budget.py').read_text().split('def trial_balance',1)[0],'cavbk-calcium-budget.py','exec'))
geom=json.loads((path/'human-soma-volume.json').read_text())['morph']
def run(mode,amp,dt,g):
    h.celsius=34;h.dt=dt
    fn,fk=(.25,np.pi*39.50*1.42/AREA) if mode=='Na25' else (.5,.5)
    s,a,_=make(mode,fn,fk)
    for sec in (s,a):enable(sec,p,'joint')
    area=h.area(.5,sec=s)
    s.insert('cavbk_diag')
    z=s(.5).cavbk_diag
    # Same .312 density assumption but smaller physical area; preserve total charge.
    z.density=.312*g['surface_um2']/area
    pulse=h.IClamp(s(.5));pulse.delay=1000;pulse.dur=1000;pulse.amp=amp/1000
    refs=[h._ref_t,s(.5)._ref_v,z._ref_pca,z._ref_pbk,z._ref_ica_diag,z._ref_ik]
    vec=[h.Vector().record(r) for r in refs]
    h.finitialize(-70);h.continuerun(3000)
    t,v,pc,pb,ca,k=map(np.asarray,vec)
    ca=ca*10*area;k=k*10*area
    assert np.max(abs(ca-.312*g['surface_um2']*2.8*.001*pc*(v-60)))<1.0 # current evaluation can lag a step
    avg=lambda x,l,r:float(np.mean(x[(t>=l)&(t<r)]))
    def charge(l,r):
        mask=(t>=l)&(t<=r)
        return float(-np.trapz(ca[mask],t[mask]))
    rest=avg(v,970,1000)
    ix=peak_indices(t,v,1000,2000)
    q=dict(mode=mode,amp=amp,dt=dt,physical_soma_area_um2=g['surface_um2'],whole_soma_volume_um3=g['volume_um3'],effective_area_um2=area,effective_density=z.density,spikes=len(ix),late_spikes=int(sum(t[i]>=1900 for i in ix)),post500_1000_delta_mv=avg(v,2500,3000)-rest,ca_charge_fC=charge(1000,2000),ca_post_charge_fC=charge(2000,3000),cases=[])
    # Whole soma volume is an upper volume bound, not measured available cytosol.
    for fraction in (.5,1.):
        for kap in (100,200):
            for tau in (100,450):
                x,src=budget(t,ca,g['volume_um3']*fraction,kap,tau)
                base=avg(x,970,1000)
                total=np.trapz(src,t)
                balance=total-np.trapz(x,t)*(1+kap)/tau-(1+kap)*x[-1]
                assert abs(balance)<max(1e-5,abs(total)*1e-5)
                q['cases'].append(dict(cytosol_fraction=fraction,kappa=kap,tau_ms=tau,peak_excess_uM=float(x[(t>=1000)&(t<2000)].max()-base),post500_1000_excess_uM=avg(x,2500,3000)-base,relative_residual=float(balance/max(abs(total),1e-12))))
    return q
rows=[]
for mode in ('Na25','Na50K50'):
    for amp in (150,200,700):
        for g in geom:
            for dt in (.0125,.00625):
                r=run(mode,amp,dt,g);rows.append(r)
                print(mode,amp,g['surface_um2'],dt,r['spikes'],r['post500_1000_delta_mv'],file=sys.stderr,flush=True)
print(json.dumps(dict(scope='Electrical geometry unchanged. Scale CaV-BK current to measured somatic area from two archived exemplars; density .312 rodent assumption. Passive calcium volume sensitivity, no feedback, no fit or native human validation.',rows=rows),indent=2,allow_nan=False))
