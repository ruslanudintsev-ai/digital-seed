"""Membrane timecourse sensitivity under independently published passive parameters."""
import sys,json,math,hashlib
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'active-full-morphology.py').read_text().split('def run(',1)[0],'active-full-morphology.py','exec'))
source=(path/'dendrite-local-spike.py').read_text()
density=json.loads((path/f'active-full-morphology-{file.stem}.json').read_text())['rows'][0]
h.distance(0,.5,sec=s)
site=max([x for sec in api for x in sec if abs(h.distance(x.x,sec=x.sec)-120)<=10],key=lambda x:x.diam)
# Use existing frozen channel insertion block, and independent passive conditions; no optimization.
configs=[('baseline',10000,1.,200),('Rm_only',32000,1.,200),('Hunt_joint',32000,.79,250),('Hunt_low',27000,.73,250),('Hunt_high',37000,.85,250)]
out=Path(sys.argv[2]);rows=[]
scope=dict(file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),distance_um=h.distance(site.x,sec=site.sec),diameter_um=site.diam,protocol='Hunt doi:10.1093/cercor/bhac246 (Rm32+/-5 kOhm cm2, Cm .73-.85, assumed Ra250). Sensitivity combinations not actual donor parameter tuples; compare passive and frozen Na/K with no HCN, no fitting. -20pA 1s for input resistance/tau; .2nA peak EPSP, .5/5ms time constants, dt .025. No biological adoption.')
if out.exists():
    old=json.loads(out.read_text());assert old['scope']==scope;rows=old['rows']
def init(active,rm,cm,ra):
    if active:
        exec(compile(source.split('# Uniform non-AIS distribution',1)[1].split('h.distance(0,.5,sec=s)',1)[0].split(chr(10),1)[1],'frozen-channels','exec'),globals())
    for sec in secs:
        sec.insert('pas');sec.g_pas=1/rm;sec.e_pas=-70;sec.cm=cm;sec.Ra=ra
def run(inj,kind):
    dt=.025;h.dt=dt;h.celsius=34
    stim=h.IClamp(inj)
    end=1600 if kind=='step' else 650
    if kind=='step':stim.delay=500;stim.dur=1000;stim.amp=-.02
    else:
        stim.delay=0;stim.dur=1e9
        times=np.arange(0,end+dt/2,dt);u=np.maximum(times-500,0)
        tp=.5*5/(5-.5)*math.log(10)
        current=.2*(np.exp(-u/5)-np.exp(-u/.5))/(math.exp(-tp/5)-math.exp(-tp/.5))
        tv=h.Vector(times);iv=h.Vector(current);iv.play(stim._ref_amp,tv,1)
    vec=[h.Vector().record(ref) for ref in (h._ref_t,s(.5)._ref_v,site._ref_v)]
    h.finitialize(-70);h.continuerun(end)
    if kind!='step':iv.play_remove()
    t,vs,vd=map(np.asarray,vec);assert all(np.isfinite(x).all() for x in (vs,vd))
    base=(t>=490)&(t<500)
    def stats(v):
        rest=float(np.mean(v[base]));drift=float(v[base][-1]-v[base][0])
        if kind=='step':
            mask=(t>=500)&(t<1500);tt=t[mask]-500;dv=rest-v[mask];ss=float(np.mean(dv[tt>950]));peak=float(dv.max())
            # Effective 63.2% crossing, not exact fitted Rall tau0.
            idx=np.flatnonzero(dv>=ss*(1-math.exp(-1)))
            return dict(rest_mv=rest,rest_drift_mv=drift,Rin_Mohm=ss/.02,tau63_ms=float(tt[idx[0]]) if len(idx) and ss>0 else None,sag_fraction=(peak-ss)/peak if peak>0 else None)
        mask=t>=500;tt=t[mask];dv=v[mask]-rest;i=int(np.argmax(dv));pk=float(dv[i]);idx=np.flatnonzero(dv>=pk/2)
        i10=np.flatnonzero(dv[:i+1]>=.1*pk);i90=np.flatnonzero(dv[:i+1]>=.9*pk)
        return dict(rest_mv=rest,rest_drift_mv=drift,peak_mv=pk,width_ms=float(tt[idx[-1]]-tt[idx[0]]) if len(idx) and pk>0 else None,rise_ms=float(tt[i90[0]]-tt[i10[0]]) if len(i10) and len(i90) and pk>0 else None,positive_peaks=len(peak_indices(tt,v[mask],500,end)),residual_mv=float(dv[-1]))
    return [stats(v) for v in (vs,vd)]
for active in (False,True):
    for label,rm,cm,ra in configs:
        if any(r['active']==active and r['label']==label for r in rows):continue
        init(active,rm,cm,ra)
        step,_=run(s(.5),'step')
        soma,sd=run(s(.5),'epsp');ds,den=run(site,'epsp')
        r=dict(label=label,active=active,rm=rm,cm=cm,ra=ra,tau_nominal_ms=rm*cm/1000,step=step,soma=soma,at_dendrite_from_soma=sd,at_soma_from_dendrite=ds,dendrite=den,DS=ds['peak_mv']/den['peak_mv'] if den['peak_mv']>0 else None,SD=sd['peak_mv']/soma['peak_mv'] if soma['peak_mv']>0 else None)
        rows.append(r);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(scope=scope,rows=rows),indent=2,allow_nan=False));tmp.replace(out)
        print(file.name,active,label,step['Rin_Mohm'],step['tau63_ms'],soma['width_ms'],r['DS'],r['SD'],file=sys.stderr,flush=True)
