import importlib.util,json,numpy as np
from pathlib import Path
p=Path('experiments/DS-REF-BRANCH/legenstein-maass.py')
src=p.read_text(encoding='utf-8-sig')
# Vary underspecified pairing convention without adjusting model constants.
# nearest prior spike: trace replaces instead of accumulating, independently for pre/post.
s=src.replace('pretrace[j]+=1.','pretrace[j]=1.').replace('posttrace+=1.','posttrace=1.')
# Preserve original path so import and script work.
ns={'__name__':'nearest','__file__':str(p.resolve())};exec(compile(s,str(p),'exec'),ns)
sim=ns['sim']; drive=ns['drive'];N=ns['N']
rows=[]
for seed in range(640001,640006):
 rng=np.random.default_rng(seed);branch=rng.integers(0,6,N);initial=rng.uniform(.0025,.0225,N)
 for label,patterns,seconds,bsp in [('fig5',[(0,2)],10.,True),('fig9',ns['PAIRS'],120.,True),('no_bsp',ns['PAIRS'],120.,False)]:
  w=initial.copy();u=np.full(6,.5);lr=np.ones(N)
  h=sim(w,u,lr,branch,drive(patterns),seconds,.0005,seed+1000,True,bsp)
  tests=[]
  for j,pat in enumerate(ns['ALL_PAIRS']):
   hh=sim(w.copy(),u.copy(),lr.copy(),branch,drive([pat]),.5,.0005,seed+2000+j,False,bsp)
   tests.append((pat,int(hh[0].sum())*2))
  pos=[v for pat,v in tests if pat in patterns];neg=[v for pat,v in tests if pat not in patterns]
  rows.append(dict(seed=seed,case=label,peak=int(max(h[0])),last10=float(sum(h[0][-11:-1])/10),positive=pos,negative=neg,tests=tests,strength=u.tolist(),frozen=int((lr==0).sum()),train_spikes=h[0].tolist()))
  print(seed,label,rows[-1]['peak'],pos,max(neg),u,flush=True)
Path('experiments/DS-REF-BRANCH/nearest.json').write_text(json.dumps(dict(scope='Nearest prior spike trace sensitivity; no parameter change; not confirmed original convention.',rows=rows),indent=2,allow_nan=False))
