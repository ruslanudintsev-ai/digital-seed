import importlib.util,json,numpy as np
from pathlib import Path
p=Path(__file__).with_name('legenstein-maass.py')
s=importlib.util.spec_from_file_location('m',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
rows=[]
for seed in range(650001,650011):
 rng=np.random.default_rng(seed);branch=rng.integers(0,6,864);initial=rng.uniform(.0025,.0225,864)
 active=np.isin(np.arange(864)//144,[0,2]);n=np.bincount(branch[active],minlength=6);k=int(np.argmax(n))
 for name in ('initial','oracle_max','oracle_all_contacts'):
  w=initial.copy() if name=='initial' else np.zeros(864)
  u=np.full(6,.5);lr=np.ones(864)
  if name=='oracle_max':w[(branch==k)&active]=.15;u[k]=(30-7)/9
  if name=='oracle_all_contacts':w[branch==k]=.15;u[k]=(30-7)/9
  h=m.sim(w,u,lr,branch,m.drive([(0,2)]),10.,.0005,seed+10000,False,False)
  d=dict(seed=seed,mode=name,active_contacts=int(n[k]),mean_drive_mV=float(n[k]*.15*35*1.3*(.02-.0007)),rate=float(h[0].sum()/10),duty=float(h[2][:,k].sum()/20000),branch=k)
  rows.append(d);print(d,flush=True)
p.with_name('oracle-bound.json').write_text(json.dumps(dict(scope='Privileged fixed weights diagnostic, not learner and not mathematical upper bound on full cell. Max all active contacts on largest active branch; other weights zero. Second variant also max background contacts on same branch. Published branch saturation target at p=7.',rows=rows),indent=2))
