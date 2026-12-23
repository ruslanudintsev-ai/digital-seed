"""Dendritic current injection pilot, paired local Na current-off control; no density fit."""
import json,sys,math
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'active-full-morphology.py').read_text().split('def run(',1)[0],'active-full-morphology.py','exec'))
out=Path(sys.argv[2]);rows=[]
density=json.loads((path/f'active-full-morphology-{file.stem}.json').read_text())['rows'][0]
# Uniform non-AIS distribution as already screened, no new channels.
for sec in secs:
    sec.insert('pas');sec.g_pas=.0001;sec.e_pas=-70
    sec.insert('na_human');sec.insert('k_human');sec.ena=68;sec.ek=-86
    sec.vshift_na_human=-10;sec.vshift_k_human=-10
    sec.gbar_na_human=NA*AREA*.25/areas[a] if sec==a else density['soma_na_density']
    sec.gbar_k_human=K if sec==a else density['soma_k_density']
    enable(sec,p,'joint')
    z=sec(.5).na_human_slow2
    names=('slow_floor','slow_half','slow_k','tau0','tau120','floor2','half2','k2','tau02','tau1202','weight','slow_enabled')
    vals=[getattr(z,n) for n in names]
    for seg in sec:
        for n,v in zip(names,vals):setattr(seg.na_human_slow2,n,v)
h.distance(0,.5,sec=s)
# Select apical segment nearest 200um path length, largest diameter breaks ties.
site=min([x for sec in api for x in sec],key=lambda x:(abs(h.distance(x.x,sec=x.sec)-200),-x.diam))
distance=h.distance(site.x,sec=site.sec)
# Local patch in path distance along same section only; relevant biological blocker is local, not global.
local=[x for x in site.sec if abs(x.x-site.x)*site.sec.L<=20]
def run(amp,blocked,dt):
    h.dt=dt;h.celsius=34
    for x in local:x.na_human_slow2.gbar=0 if blocked else density['soma_na_density']
    pulse=h.IClamp(site);pulse.delay=500;pulse.dur=3;pulse.amp=amp
    vec=[h.Vector().record(r) for r in (h._ref_t,s(.5)._ref_v,site._ref_v,a(.5)._ref_v,site._ref_ina)]
    h.finitialize(-70);h.continuerun(550)
    t,vs,vd,va,ina=map(np.asarray,vec);assert all(np.isfinite(x).all() for x in (vs,vd,va,ina))
    mask=(t>=500)&(t<520);base=float(np.mean(vd[(t>=490)&(t<500)]))
    peaks=[len(peak_indices(t,x,500,520)) for x in (vs,vd,va)]
    def onset(x):
        ii=np.flatnonzero((t[:-1]>=500)&(t[:-1]<520)&(np.diff(x)/dt>=20))
        return float(t[ii[0]]-500) if len(ii) else None
    return dict(amp_nA=amp,local_na_off=blocked,dt=dt,rest_mv=base,dend_peak_mv=float(vd[mask].max()),soma_peak_mv=float(vs[mask].max()),ais_peak_mv=float(va[mask].max()),positive_peaks_soma_dend_ais=peaks,dend_onset_ms=onset(vd),soma_onset_ms=onset(vs),peak_inward_na_mA_cm2=float(ina[mask].min()),trace={'t':t[mask][::max(1,round(.05/dt))].tolist(),'dend':vd[mask][::max(1,round(.05/dt))].tolist()})
for amp in (.25,.5,1.,2.):
    for blocked in (False,True):
        for dt in (.025,.0125):
            r=run(amp,blocked,dt);rows.append(r)
            print(file.name,amp,blocked,dt,r['dend_peak_mv'],r['positive_peaks_soma_dend_ais'],file=sys.stderr,flush=True)
# TTX-sensitive difference analog: subtract same-input traces, not raw peak above baseline.
for r in rows:
    if r['local_na_off']:continue
    q=next(x for x in rows if x['local_na_off'] and x['amp_nA']==r['amp_nA'] and x['dt']==r['dt'])
    x=np.array(r['trace']['dend'])-np.array(q['trace']['dend']);t=np.array(r['trace']['t'])
    i=int(np.argmax(x));peak=float(x[i]);inds=np.flatnonzero(x>=peak/2)
    low=np.flatnonzero(x[:i+1]>=.1*peak);high=np.flatnonzero(x[:i+1]>=.9*peak)
    r['subtracted_peak_mv']=peak
    r['subtracted_halfwidth_ms']=float(t[inds[-1]]-t[inds[0]]) if len(inds)>1 and peak>0 else None
    r['subtracted_rise_ms']=float(t[high[0]]-t[low[0]]) if len(low) and len(high) and peak>0 else None
for r in rows:r.pop('trace')
out.write_text(json.dumps(dict(scope='Diagnostic 3ms local current pulse, not matched to individual human recording. Tested .25/0.5/1/2nA, apical site closest to 200um, same frozen distributed Na/K, local Na current disabled on selected section segments within 20um; no CaV-BK. TTX-like manipulation not physiological drug simulation. Difference waveform sampled 0.05ms.',file=file.name,distance_um=distance,site_diameter_um=site.diam,blocked_segments=len(local),rows=rows),indent=2,allow_nan=False))
