"""Full human morphology active pilot with frozen Na/K budget and explicit distribution hypotheses."""
import json,sys,math,hashlib,time
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'cavbk-whole-cell.py').read_text().split("if __name__=='__main__'",1)[0],'cavbk-whole-cell.py','exec'))
file=Path(sys.argv[1]);h.load_file(str(file));s=h.soma
bas=list(h.basal);api=list(h.apical);dend=bas+api
a=h.Section(name='ais_full');a.L=39.5;a.diam=1.42;a.connect(s(.5));secs=[s,a]+dend
h.celsius=34
for sec in secs:
    sec.Ra=200;sec.cm=.5;sec.nseg=1 if sec in (s,a) else max(1,int(math.ceil(sec.L/20))//2*2+1)
areas={sec:sum(seg.area() for seg in sec) for sec in secs}
def run(mode,amp,dt,ca):
    # frozen total max channel budgets, not measured subtype-specific density.
    # sparse distribution assigns non-AIS residual proportional to soma/dend areas.
    # concentrated distribution leaves dendrites passive and puts residual in soma.
    h.dt=dt
    fn=.25;fk=areas[a]/AREA
    nons=[s]+dend if mode=='distributed' else [s]
    total=sum(areas[sec] for sec in nons)
    for sec in secs:
        sec.insert('pas');sec.g_pas=.0001;sec.e_pas=-70
        for mech in ('na_human_slow2','na_human','k_human','cavbk_diag'):
            if h.ismembrane(mech,sec=sec):sec.uninsert(mech)
        if sec==a or sec in nons:
            gn=NA*AREA*(fn/areas[a] if sec==a else (1-fn)/total)
            gk=K*AREA*(fk/areas[a] if sec==a else (1-fk)/total)
            sec.insert('na_human');sec.insert('k_human');sec.ena=68;sec.ek=-86
            sec.vshift_na_human=-10;sec.vshift_k_human=-10;sec.gbar_na_human=gn;sec.gbar_k_human=gk
            enable(sec,p,'joint')
            # enable() sets slow kinetics on midpoint only; propagate all RANGE fields.
            z=sec(.5).na_human_slow2
            names=('slow_floor','slow_half','slow_k','tau0','tau120','floor2','half2','k2','tau02','tau1202','weight','slow_enabled')
            vals=[getattr(z,n) for n in names]
            for seg in sec:
                for n,v in zip(names,vals):setattr(seg.na_human_slow2,n,v)
    bna=sum(areas[x]*x.gbar_na_human_slow2 for x in [a]+nons)
    bk=sum(areas[x]*x.gbar_k_human for x in [a]+nons)
    assert abs(bna-NA*AREA)<1e-5 and abs(bk-K*AREA)<1e-5
    if ca:s.insert('cavbk_diag');s(.5).cavbk_diag.density=.312
    # Shorter pre-equilibration and recovery for screening; identical compared variants.
    pulse=h.IClamp(s(.5));pulse.delay=500;pulse.dur=1000;pulse.amp=amp/1000
    vec=[h.Vector().record(r) for r in (h._ref_t,s(.5)._ref_v,a(.5)._ref_v)]
    h.finitialize(-70);h.continuerun(2000)
    t,v,va=map(np.asarray,vec);assert np.isfinite(v).all() and np.isfinite(va).all()
    avg=lambda x,l,r:float(np.mean(x[(t>=l)&(t<r)]))
    rest=avg(v,470,500)
    ix=peak_indices(t,v,500,1500)
    return dict(mode=mode,amp=amp,dt=dt,ca=ca,rest_mv=rest,spikes=len(ix),ais_spikes=len(peak_indices(t,va,500,1500)),late_spikes=int(sum(t[i]>=1400 for i in ix)),post400_500_delta_mv=avg(v,1900,2000)-rest,late_mv=avg(v,1400,1500),na_budget=bna,k_budget=bk,soma_na_density=s.gbar_na_human_slow2,soma_k_density=s.gbar_k_human)
rows=[]
out=Path(sys.argv[2])
# Save partial rows atomically; resume if input file matches.
scope=dict(file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),area_um2={k:sum(areas[x] for x in g) for k,g in [('soma',[s]),('ais',[a]),('basal',bas),('apical',api)]},nseg=sum(sec.nseg for sec in secs),protocol='Fixed total Na/K budgets, Na25 AIS allocation; non-AIS residual distributed by area or concentrated in soma. No native density claim. Cm .5, Rm 10000, Ra 200, passive dendrites in concentrated control, somatic CaV-BK optional .312 rodent density. 500ms pre/1000ms stimulation/500ms post.')
if out.exists() and out.stat().st_size:
    old=json.loads(out.read_text())
    assert old['scope']==scope
    rows=old['rows']
for mode in ('distributed','concentrated'):
    for amp in (150,700):
        for ca in (False,True):
            for dt in (.025,.0125):
                if any((r['mode'],r['amp'],r['ca'],r['dt'])==(mode,amp,ca,dt) for r in rows):continue
                q=run(mode,amp,dt,ca);rows.append(q)
                tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(scope=scope,rows=rows),indent=2,allow_nan=False));tmp.replace(out)
                print(file.name,mode,amp,ca,dt,q['spikes'],q['post400_500_delta_mv'],file=sys.stderr,flush=True)
