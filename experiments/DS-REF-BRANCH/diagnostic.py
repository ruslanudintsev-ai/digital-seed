import importlib.util,json,numpy as np
from pathlib import Path
p=Path('experiments/DS-REF-BRANCH/legenstein-maass.py')
spec=importlib.util.spec_from_file_location('lm',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
# Check published PSP and BSP formulas independently, reference discrete integration.
dt=.0005
t=np.arange(0,.1,dt);d20=np.exp(-dt/.02);d07=np.exp(-dt/.0007)
slow=fast=1.;v=[]
for i in range(len(t)):
 v.append(1.3*(slow-fast));slow*=d20;fast*=d07
assert np.max(np.abs(np.array(v)-1.3*(np.exp(-t/.02)-np.exp(-t/.0007))))<1e-13
u=.5;p=8.;a=9.;target=(30-p)/a;u0=u
for i in range(2000):u+=dt*.25*(30-(u*a+p))
analytic=target+(u0-target)*np.exp(-.25*a)
bsp_error=abs(u-analytic);assert bsp_error<.001
# Isolated additional experiment: one pair 40s, 0.5/0.25 ms, same parameter values.
rows=[]
for seed in range(640001,640006):
 rng=np.random.default_rng(seed);branch=rng.integers(0,6,m.N);initial=rng.uniform(.0025,.0225,m.N)
 for dt in (.0005,.00025):
  w=initial.copy();u=np.full(6,.5);lr=np.ones(m.N)
  h=m.sim(w,u,lr,branch,m.drive([(0,2)]),40.,dt,seed+1000,True,True)
  assert np.isfinite(w).all() and np.all(w>=0) and np.all(w<=.15)
  rows.append(dict(seed=seed,dt=dt,peak_Hz=int(max(h[0])),last_10s_Hz=float(np.sum(h[0][30:40])/10),max_u=float(u.max()),num_frozen=int((lr==0).sum()),branch_spike_steps=h[2].sum(axis=0).tolist(),train_spikes=h[0].tolist(),strength=u.tolist()))
  print(rows[-1],flush=True)
Path('experiments/DS-REF-BRANCH/diagnostic.json').write_text(json.dumps(dict(psp_max_error=float(np.max(np.abs(np.array(v)-1.3*(np.exp(-t/.02)-np.exp(-t/.0007))))),bsp_euler_error=bsp_error,rows=rows),indent=2))

