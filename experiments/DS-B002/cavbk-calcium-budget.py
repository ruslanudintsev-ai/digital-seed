"""Passive accounting of calcium entry in frozen CaV-BK trials; no membrane feedback.
Effective electrical geometry is not a measured cytosolic volume.
"""
import json,sys
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'cavbk-whole-cell.py').read_text().split("if __name__=='__main__'",1)[0],'cavbk-whole-cell.py','exec'))
F=96485.33212

def budget(t,current_pA,volume_um3,kappa,tau_ms):
    # 1 pA*ms=1e-15 C; 1 um3=1e-15 L; mol/L->uM =1e6.
    source=-current_pA*1e6/(2*F*volume_um3)
    # buffered excess free cytosolic calcium, first-order removal; baseline is separate.
    dt=np.diff(t)
    excess=np.zeros(len(t))
    # Exact interval update for midpoint current. Track removal separately.
    factors=np.exp(-dt/tau_ms)
    inp=(source[1:]+source[:-1])*0.5
    for i,(a,j) in enumerate(zip(factors,inp)):
        excess[i+1]=a*excess[i]+j*tau_ms*(-np.expm1(-dt[i]/tau_ms))/(1+kappa)
    assert np.min(excess)>-1e-6
    return excess,source

def trial_balance(mode,dt,amp,density):
    h.celsius=34;h.dt=dt
    fn,fk=(.25,np.pi*39.50*1.42/AREA) if mode=='Na25' else (.5,.5)
    s,a,_=make(mode,fn,fk)
    for sec in (s,a):enable(sec,p,'joint')
    s.insert('cavbk_diag');z=s(.5).cavbk_diag;z.density=density
    pulse=h.IClamp(s(.5));pulse.delay=1000;pulse.dur=1000;pulse.amp=amp/1000
    refs=[h._ref_t,s(.5)._ref_v,z._ref_pca,z._ref_pbk,z._ref_ica_diag,z._ref_ik]
    vec=[h.Vector().record(r) for r in refs]
    h.finitialize(-70);h.continuerun(3000)
    t,v,pc,pb,ca,k=map(np.asarray,vec)
    area=h.area(.5,sec=s)
    # 1 mA/cm2 = 10 pA/um2.
    ca=ca*10*area;k=k*10*area
    assert all(np.isfinite(x).all() for x in (v,pc,pb,ca,k))
    # Source is signed. This diagnostic has ECa fixed at 60mV; ensure no outward Ca.
    assert ca.max()<1e-6
    idx=peak_indices(t,v,1000,2000)
    def window(x,l,r):
        mask=(t>=l)&(t<r)
        return float(np.mean(x[mask]))
    def charge(l,r):
        mask=(t>=l)&(t<=r)
        return float(-np.trapz(ca[mask],t[mask])) # pA ms == fC
    q=dict(mode=mode,amp=amp,density=density,dt=dt,spikes=len(idx),effective_area_um2=area,ca_charge_fC=charge(1000,2000),ca_post_charge_fC=charge(2000,3000),first100_ca_pA=window(ca,1000,1100),last100_ca_pA=window(ca,1900,2000),first100_bk_pA=window(k,1000,1100),last100_bk_pA=window(k,1900,2000),first100_pca=window(pc,1000,1100),last100_pca=window(pc,1900,2000),late_v=window(v,1900,2000),post_v=window(v,2500,3000),cases=[])
    # Assumed volumes are sensitivity brackets, not anatomical estimates.
    # kappa from rat proximal dendrite Helmchen 1996; tau 100/450 ms span
    # different rodent protocols, not a native human soma fit.
    for vol in (2000,10000,100000):
        for kap in (100,200):
            for tau in (100,450):
                x,src=budget(t,ca,vol,kap,tau)
                base=window(x,970,1000)
                # accounting residual: input = stored total + removed (trapezoid integration)
                total=np.trapz(src,t)
                removed=np.trapz(x,t)*(1+kap)/tau
                balance=total-removed-(1+kap)*x[-1]
                assert abs(balance) < max(1e-5,abs(total)*1e-5)
                q['cases'].append(dict(volume_um3=vol,kappa=kap,tau_ms=tau,peak_excess_uM=float(x[(t>=1000)&(t<2000)].max()-base),late_excess_uM=window(x,1900,2000)-base,post500_1000_excess_uM=window(x,2500,3000)-base,last_excess_uM=float(x[-1]-base),balance_relative=float(balance/max(abs(total),1e-12))))
    return q

def main():
    rows=[]
    for mode,amp,density in [('Na25',150,.312),('Na25',200,.312),('Na25',700,.312),('Na25',200,1.),('Na50K50',150,.312),('Na50K50',700,.312)]:
        for dt in (.0125,.00625):
            q=trial_balance(mode,dt,amp,density)
            rows.append(q)
            print(mode,amp,density,dt,q['spikes'],q['ca_charge_fC'],q['ca_post_charge_fC'],file=sys.stderr,flush=True)
    print(json.dumps(dict(scope='Passive calcium charge accounting; no calcium or SK feedback into cell. Effective electrical area is not physical volume. Rat buffering/decay sensitivity only; no native human fit.',rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
