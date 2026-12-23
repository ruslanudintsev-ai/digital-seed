"""Cross-over of two frozen non-AIS densities, fixed AIS density, morphology and mesh refinement."""
import json,sys
from pathlib import Path
import numpy as np,math
path=Path(__file__).parent
exec(compile((path/'active-full-morphology.py').read_text().split('def run(',1)[0],'active-full-morphology.py','exec'))
out=Path(sys.argv[2]);rows=[]
ref=[json.loads((path/f'active-full-morphology-{n}.json').read_text()) for n in ('0471','1148')]
dens=[next(r for r in q['rows'] if r['mode']=='distributed') for q in ref]
def run(den,seglen,dt):
    h.dt=dt
    for sec in secs:
        sec.nseg=1 if sec in (s,a) else max(1,int(math.ceil(sec.L/seglen))//2*2+1)
        sec.insert('pas');sec.g_pas=.0001;sec.e_pas=-70
        for mech in ('na_human_slow2','na_human','k_human','cavbk_diag'):
            if h.ismembrane(mech,sec=sec):sec.uninsert(mech)
        sec.insert('na_human');sec.insert('k_human');sec.ena=68;sec.ek=-86
        sec.vshift_na_human=-10;sec.vshift_k_human=-10
        sec.gbar_na_human=NA*AREA*.25/areas[a] if sec==a else den['soma_na_density']
        sec.gbar_k_human=K if sec==a else den['soma_k_density']
        enable(sec,p,'joint')
        z=sec(.5).na_human_slow2
        names=('slow_floor','slow_half','slow_k','tau0','tau120','floor2','half2','k2','tau02','tau1202','weight','slow_enabled')
        vals=[getattr(z,n) for n in names]
        for seg in sec:
            for n,v in zip(names,vals):setattr(seg.na_human_slow2,n,v)
    p0=h.IClamp(s(.5));p0.delay=500;p0.dur=1000;p0.amp=.7
    vec=[h.Vector().record(r) for r in (h._ref_t,s(.5)._ref_v,a(.5)._ref_v)]
    h.finitialize(-70);h.continuerun(2000)
    t,v,va=map(np.asarray,vec);assert np.isfinite(v).all() and np.isfinite(va).all()
    avg=lambda x,l,r:float(np.mean(x[(t>=l)&(t<r)]))
    rest=avg(v,470,500);ix=peak_indices(t,v,500,1500)
    return dict(seglen_um=seglen,dt=dt,na_density=den['soma_na_density'],k_density=den['soma_k_density'],nseg=sum(sec.nseg for sec in secs),spikes=len(ix),ais_spikes=len(peak_indices(t,va,500,1500)),late_spikes=int(sum(t[i]>=1400 for i in ix)),post400_500_delta_mv=avg(v,1900,2000)-rest,late_mv=avg(v,1400,1500))
scope=dict(file=file.name,protocol='700pA, same AIS density and two crossed non-AIS Na/K densities from existing distributed cases. Total budget deliberately varies with area; diagnostic only. No CaV-BK or new rates, fixed passive properties. Mesh 20/10um, dt .0125.')
if out.exists() and out.stat().st_size:
    old=json.loads(out.read_text());assert old['scope']==scope;rows=old['rows']
for den in dens:
    for seglen in (20,10):
        if any(r['seglen_um']==seglen and r['na_density']==den['soma_na_density'] for r in rows):continue
        r=run(den,seglen,.0125);rows.append(r)
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(scope=scope,rows=rows),indent=2,allow_nan=False));tmp.replace(out)
        print(file.name,den['soma_na_density'],seglen,r['spikes'],r['post400_500_delta_mv'],file=sys.stderr,flush=True)
