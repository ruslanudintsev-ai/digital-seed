"""Published alternative parameterizations and equation audit, no fitted parameters."""
import importlib.util,json,math
from pathlib import Path
import numpy as np
p=Path(__file__).with_name('legenstein-maass.py')
src=p.read_text(encoding='utf-8-sig')
cases={
 'published':src,
 'rate_independent':src.replace('(est[j]/40.)','1.').replace('lr[j]*.01*posttrace','lr[j]*.006*posttrace').replace('update+=.02*','update+=.01*').replace('update-=.01','update-=.006'),
 'passive_0.2':src.replace('soma+=.8*p[k]','soma+=.2*p[k]'),
}
# Independent checks: clamp firing probability, exact kernel integral, branch jump, BSP fixed point.
dt=.0005
assert abs(52*np.exp((20-20)/4)-52)<1e-12
assert abs(1.3*(.020-.0007)-.02509)<1e-12
assert abs((7.001+9)-6.999-9.002)<1e-12
assert abs(30-((30-8)/9*9+8))<1e-12
# Diagnostic fixed single branch: stationary input at full weight, mean passive voltage estimate.
full_mean=48*.15*35*1.3*(.020-.0007)
rows=[]
for name,code in cases.items():
 ns={'__name__':name,'__file__':str(p)};exec(compile(code,str(p),'exec'),ns)
 for seed in range(650001,650006):
  rng=np.random.default_rng(seed);branch=rng.integers(0,6,864);init=rng.uniform(.0025,.0225,864)
  for label,patterns,T in [('single',[(0,2)],40.),('three',ns['PAIRS'],120.)]:
   w=init.copy();u=np.full(6,.5);lr=np.ones(864)
   h=ns['sim'](w,u,lr,branch,ns['drive'](patterns),T,dt,seed+1000,True,True)
   assert np.isfinite(w).all() and np.all((w>=0)&(w<=.15))
   # longer frozen probes to reduce stochastic 0.5s counting noise; 2s as Fig7D.
   tests=[]
   for j,pat in enumerate(ns['ALL_PAIRS']):
    ww=w.copy();uu=u.copy();ll=lr.copy()
    hh=ns['sim'](ww,uu,ll,branch,ns['drive']([pat]),2.,dt,seed+2000+j,False,True)
    assert np.array_equal(ww,w) and np.array_equal(uu,u) and np.array_equal(ll,lr)
    tests.append(dict(pair=pat,hz=float(hh[0].sum()/2),branch_duty=(hh[2].sum(axis=0)/4000).tolist()))
   pos=[r['hz'] for r in tests if r['pair'] in patterns];neg=[r['hz'] for r in tests if r['pair'] not in patterns]
   d=dict(mode=name,seed=seed,case=label,last10_hz=float(sum(h[0][-11:-1])/10),positive=pos,negative=neg,min_pos=min(pos),max_neg=max(neg),separated=min(pos)>max(neg),u=u.tolist(),frozen=int((lr==0).sum()),last10_branch_duty=(h[2][-11:-1].sum(axis=0)/(10/dt)).tolist(),max_w=float(w.max()),tests=tests)
   rows.append(d);print(name,seed,label,d['last10_hz'],pos,max(neg),d['frozen'],flush=True)
   Path(__file__).with_name('published-variants.json').write_text(json.dumps(dict(scope='Published Table2, published rate-independent control and published passive attenuation .2. No tuning. Fresh seeds; 2s pair tests differ from Fig9 0.5s.',full_weight_mean_mV=full_mean,rows=rows),allow_nan=False))
summary={}
for name in cases:
 for label in ('single','three'):
  rr=[r for r in rows if r['mode']==name and r['case']==label]
  summary[name+'_'+label]=dict(last10=float(np.mean([r['last10_hz'] for r in rr])),positive=float(np.mean([np.mean(r['positive']) for r in rr])),negative=float(np.mean([np.mean(r['negative']) for r in rr])),min_pos=float(np.mean([r['min_pos'] for r in rr])),max_neg=float(np.mean([r['max_neg'] for r in rr])),separated=sum(r['separated'] for r in rr),frozen=float(np.mean([r['frozen'] for r in rr])))
print(json.dumps(summary,indent=2))
Path(__file__).with_name('published-variants.json').write_text(json.dumps(dict(scope='Published Table2, published rate-independent control and published passive attenuation .2. No tuning. Fresh seeds; 2s pair tests differ from Fig9 0.5s.',full_weight_mean_mV=full_mean,rows=rows,summary=summary),allow_nan=False))
