"""Same frozen model and sustained human stimulus durations; AHP comparison.
No new channel parameters. Aggregated voltage metrics only.
"""
import json,sys
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'nav-slow-frequency-grid.py').read_text().split('\nparam=[None]',1)[0],'nav-slow-frequency-grid.py','exec'))
source=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8-sig'))['protocols']
wins=[(5,20),(20,50),(50,100),(100,200),(200,500),(500,1000)]
def trial(m,p,dt,r):
    h.celsius=34;h.dt=dt
    fn,fk=(.25,np.pi*39.50*1.42/AREA) if m=='Na25' else (.5,.5)
    s,a,_=make(m,fn,fk)
    if p:
        for sec in (s,a):enable(sec,p,'joint')
    start=1000;stop=start+r['duration']*1000
    pulse=h.IClamp(s(.5));pulse.delay=start;pulse.dur=stop-start;pulse.amp=r['amp']/1000
    tv=h.Vector().record(h._ref_t);vv=h.Vector().record(s(.5)._ref_v)
    h.finitialize(-70);h.continuerun(stop+1000)
    t,v=np.asarray(tv),np.asarray(vv)
    assert np.isfinite(v).all()
    base=np.median(v[(t>=start-30)&(t<start)])
    out={f'post_{l}_{r}_mv':float(np.mean(v[(t>=stop+l)&(t<stop+r)])-base) for l,r in wins}
    ix=peak_indices(t,v,start,stop)
    out.update(spikes=len(ix),early_hz=float(sum(t[i]<start+100 for i in ix)*10),late_hz=float(sum(t[i]>=stop-100 for i in ix)*10))
    return out
def summary(a):
    return {'n':len(a),'median':float(np.median(a)), 'q05':float(np.quantile(a,.05)), 'q95':float(np.quantile(a,.95)), 'fraction_below_zero':float(np.mean(np.asarray(a)<0))}
p=[x for x in cal if x['split']=='all' and x['condition']=='control' and x['populations']==2][0]
out=[]
for m in ('Na25','Na50K50'):
    for dt in (.025,.0125):
        rows=[trial(m,p,dt,r) for r in source]
        entry={'mode':m,'dt_ms':dt,'summary':{k:summary([x[k] for x in rows]) for k in rows[0]}}
        out.append(entry)
        print(m,dt,{k:round(v['median'],3) for k,v in entry['summary'].items()},file=sys.stderr,flush=True)
print(json.dumps({'source':'same 30 human superficial sustained protocols used in dandi293-sustained-matched','method':'two fixed soma/AIS geometries with joint two-population Na slow inactivation; compare fixed post-offset windows to 30ms prestep median; no fit or added calcium','rows':out},indent=2,allow_nan=False))
