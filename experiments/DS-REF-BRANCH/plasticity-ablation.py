import json,numpy as np
from pathlib import Path
p=Path(__file__).with_name('legenstein-maass.py');src=p.read_text(encoding='utf-8-sig')
cases={'full':src,'without_LTD':src.replace('lr[j]*.01*posttrace','0.').replace('update-=.01','update-=0.'),'without_LTP_post':src.replace('update+=.02*(est[j]/40.)*pp','update+=0.'),'without_LTP_continuous':src.replace('update=.004*dt*(est[j]/40.)*(b[k]+1.)*1.3*(slow[j]-fast[j])','update=0.')}
rows=[]
for name,code in cases.items():
 ns={'__name__':name,'__file__':str(p)};exec(compile(code,str(p),'exec'),ns)
 for seed in range(650001,650006):
  rng=np.random.default_rng(seed);branch=rng.integers(0,6,864);w=rng.uniform(.0025,.0225,864);u=np.full(6,.5);lr=np.ones(864)
  h=ns['sim'](w,u,lr,branch,ns['drive']([(0,2)]),40.,.0005,seed+1000,True,True)
  row=dict(mode=name,seed=seed,last10_hz=float(sum(h[0][-11:-1])/10),last10_duty=(h[2][-11:-1].sum(axis=0)/20000).tolist(),frozen=int((lr==0).sum()),u=u.tolist(),peak=int(h[0].max()),weights=w.tolist())
  rows.append(row);print(name,seed,row['last10_hz'],row['frozen'],flush=True)
summary={}
for name in cases:
 rr=[r for r in rows if r['mode']==name];summary[name]=dict(rate=float(np.mean([r['last10_hz'] for r in rr])),duty=float(np.mean([max(r['last10_duty']) for r in rr])),frozen=float(np.mean([r['frozen'] for r in rr])))
print(summary)
p.with_name('plasticity-ablation.json').write_text(json.dumps(dict(scope='Mechanistic diagnostic on current reconstruction; disable a rule individually, not alternative published fit. No adoption.',rows=rows,summary=summary),allow_nan=False))
