"""Whole-cell diagnostic; unchanged Na/K. No native human density inference."""
import json,sys
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'nav-slow-frequency-grid.py').read_text().split('\nparam=[None]',1)[0],'nav-slow-frequency-grid.py','exec'))
p=[x for x in cal if x['split']=='all' and x['condition']=='control' and x['populations']==2][0]
def trial(mode,dt,amp,dur,density,location,ca_scale,bk_scale,distance=.013):
    h.celsius=34;h.dt=dt
    fn,fk=(.25,np.pi*39.50*1.42/AREA) if mode=='Na25' else (.5,.5)
    s,a,_=make(mode,fn,fk)
    for sec in (s,a):enable(sec,p,'joint')
    if density:
        sec=s if location=='soma' else a
        sec.insert('cavbk_diag')
        z=sec(.5).cavbk_diag
        z.density=density
        z.distance=distance
        z.ca_scale=ca_scale;z.bk_scale=bk_scale
    start=1000;stop=start+dur
    pulse=h.IClamp(s(.5));pulse.delay=start;pulse.dur=dur;pulse.amp=amp/1000
    tv=h.Vector().record(h._ref_t);vv=h.Vector().record(s(.5)._ref_v)
    cv=bv=None
    if density:
        cv=h.Vector().record(z._ref_pca);bv=h.Vector().record(z._ref_pbk)
    h.finitialize(-70);h.continuerun(stop+1000)
    t,v=np.asarray(tv),np.asarray(vv)
    assert np.isfinite(v).all()
    base=np.median(v[(t>=start-30)&(t<start)])
    ix=peak_indices(t,v,start,stop)
    out=dict(mode=mode,dt=dt,amp=amp,duration_ms=dur,density_per_um2=density,location=location,ca_scale=ca_scale,bk_scale=bk_scale,distance_um=distance,rest_mv=float(base),spikes=len(ix),late_spikes=int(sum(t[i]>=stop-100 for i in ix)),late_mv=float(np.mean(v[(t>=stop-100)&(t<stop)])),post_100_200_mv=float(np.mean(v[(t>=stop+100)&(t<stop+200)])-base),post_500_1000_mv=float(np.mean(v[(t>=stop+500)&(t<stop+1000)])-base))
    if density:
        for label,x in [('ca',cv),('bk',bv)]:
            y=np.asarray(x)
            assert y.min()>-1e-7 and y.max()<1+1e-7 and np.isfinite(y).all()
            out[label+'_peak_open']=float(y[(t>=start)&(t<stop)].max())
    return out
def main():
    # Rodent P1/P28 somatic densities 0.056/0.312 per um2; 1/um2 exploratory upper.
    # 1:1 stoichiometry not measured in human L2/3; soma-only first; effective soma includes dendritic load.
    variants=[(0,'soma',0,0),(.056,'soma',1,1),(.312,'soma',1,1),(1.,'soma',1,1),(.312,'soma',1,0),(.312,'soma',0,1)]
    rows=[]
    for mode in ('Na25','Na50K50'):
        for dt in (.025,.0125):
            for amp in (150,200,700):
                for var in variants:
                    r=trial(mode,dt,amp,1000,*var)
                    rows.append(r)
                    print(mode,dt,amp,var,r['spikes'],round(r['post_100_200_mv'],2),file=sys.stderr,flush=True)
    print(json.dumps({'protocol':'Fixed prior soma/AIS Na/K and joint slow Na, 1s step/1s post. Rodent density anchors plus exploratory upper, 37C channel kinetics unchanged at 34C, 13nm modeled local coupling, 1:1 stoichiometry, no native human density or temperature fit. Ca/BK scales current ablations only, not physical channel block; BK-only condition retains local Ca gating as diagnostic, not biological.','rows':rows},indent=2,allow_nan=False))
if __name__=='__main__':main()