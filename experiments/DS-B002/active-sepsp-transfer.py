"""Active single sEPSP transfer, independent human Fig.2 protocol, no parameter fitting."""
import json,sys,math,hashlib
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'active-full-morphology.py').read_text().split('def run(',1)[0],'active-full-morphology.py','exec'))
source=(path/'dendrite-local-spike.py').read_text()
density=json.loads((path/f'active-full-morphology-{file.stem}.json').read_text())['rows'][0]
exec(compile(source.split('# Uniform non-AIS distribution',1)[1].split('h.distance(0,.5,sec=s)',1)[0].split(chr(10),1)[1],'frozen-channels','exec'))
h.distance(0,.5,sec=s)
# Recording-site policy is frozen from passive control, not selected for fit.
sites=[]
for target in (120,160):
    cand=[x for sec in api for x in sec if abs(h.distance(x.x,sec=x.sec)-target)<=10]
    q=max(cand,key=lambda x:x.diam)
    sites.append((q,float(h.distance(q.x,sec=q.sec))))
out=Path(sys.argv[2]); rows=[]
scope=dict(file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),protocol='Gooch Fig2, 200pA peak normalized .5/5ms sEPSP current; 50pA subthreshold control; frozen Na/K distribution, Cm .5/1, thickest apical within 10um of 120/160um; paired somatic and dendritic injections, no fit; dt .025/.0125ms',sites=[dict(section=q.sec.name(),x=q.x,distance_um=d,diameter_um=q.diam)for q,d in sites])
if out.exists():
    old=json.loads(out.read_text());assert old['scope']==scope;rows=old['rows']
def record_metrics(t,v,baseline):
    x=v-baseline;i=int(np.argmax(x));pk=float(x[i])
    def crossing(y,level):
        z=np.flatnonzero(y>=level)
        return float(t[z[0]]) if len(z) else None
    i10=np.flatnonzero(x[:i+1]>=.1*pk);i90=np.flatnonzero(x[:i+1]>=.9*pk)
    ih=np.flatnonzero(x>=.5*pk)
    return dict(rest_mv=float(baseline),peak_mv=pk,absolute_peak_mv=float(v.max()),rise_ms=float(t[i90[0]]-t[i10[0]]) if pk>0 and len(i10) and len(i90) else None,width_ms=float(t[ih[-1]]-t[ih[0]]) if pk>0 and len(ih) else None,positive_peaks=len(peak_indices(t,v,500,600)),baseline_drift_mv=float(x[-1]))
def trial(inj,site,amp,dt):
    h.dt=dt;h.celsius=34
    times=np.arange(0,600+dt/2,dt);u=np.maximum(times-500,0)
    tp=.5*5/(5-.5)*math.log(5/.5)
    current=amp*(np.exp(-u/5)-np.exp(-u/.5))/(math.exp(-tp/5)-math.exp(-tp/.5))
    stim=h.IClamp(inj);stim.delay=0;stim.dur=1e9
    tv=h.Vector(times);iv=h.Vector(current);iv.play(stim._ref_amp,tv,1)
    vec=[h.Vector().record(ref) for ref in (h._ref_t,s(.5)._ref_v,site._ref_v,a(.5)._ref_v)]
    h.finitialize(-70);h.continuerun(600);iv.play_remove()
    t,vs,vd,va=map(np.asarray,vec);assert all(np.isfinite(x).all() for x in (vs,vd,va))
    base=(t>=490)&(t<500);mask=(t>=500)
    metrics=[record_metrics(t[mask],v[mask],np.mean(v[base])) for v in (vs,vd,va)]
    for m,v in zip(metrics,(vs,vd,va)):m['rest_drift_mv']=float(v[base][-1]-v[base][0])
    return metrics
for cm in (.5,1.):
    for sec in secs:sec.cm=cm
    for i,(site,d) in enumerate(sites):
        for amp,dt in ((.05,.025),(.2,.025),(.2,.0125)):
            if any((r['cm'],r['site'],r['amp_nA'],r['dt'])==(cm,i,amp,dt) for r in rows):continue
            soma,sd,ais1=trial(s(.5),site,amp,dt);ds,den,ais2=trial(site,site,amp,dt)
            r=dict(cm=cm,site=i,amp_nA=amp,dt=dt,soma=soma,at_dendrite_from_soma=sd,at_soma_from_dendrite=ds,dendrite=den,ais_soma_inj=ais1,ais_dend_inj=ais2,DS=ds['peak_mv']/den['peak_mv'],SD=sd['peak_mv']/soma['peak_mv'],impact=ds['peak_mv']/soma['peak_mv'])
            rows.append(r)
            tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(scope=scope,rows=rows),indent=2,allow_nan=False));tmp.replace(out)
            print(file.name,cm,i,amp,dt,'DS',r['DS'],'SD',r['SD'],'soma',soma['peak_mv'],soma['width_ms'],'dend',den['peak_mv'],den['positive_peaks'],file=sys.stderr,flush=True)
