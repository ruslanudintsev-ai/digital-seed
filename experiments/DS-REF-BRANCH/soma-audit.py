import importlib.util, json, numpy as np
from pathlib import Path
from numba import njit
p=Path(__file__).with_name('legenstein-maass.py')
s=importlib.util.spec_from_file_location('m',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
@njit
def clamped(nu,reset_on,seed):
 np.random.seed(seed);dt=.0005;r=0.;cnt=0;refr=0
 for i in range(200000):
  r*=np.exp(-dt/.02)
  if refr>0:refr-=1;continue
  if np.random.random()<min(1.,52*np.exp((nu+r-20)/4)*dt):
   cnt+=1;refr=3
   if reset_on:r-=10.
 return cnt/100
rows=[]
for v in (0,10,20,25,28.4,30,35,40):
 for reset in (False,True):
  res=[clamped(v,reset,i) for i in range(5)]
  rows.append(dict(nu=v,reset=reset,mean_hz=float(np.mean(res)),runs=res))
print(rows)
# Replay frozen trained state while recording actual drive, reset and duty. Instrument without changes.
src=p.read_text(encoding='utf-8-sig').replace('bins=steps//persec+1','bins=steps//persec+1; trace=np.zeros((steps,4))').replace('spike=False','trace[i,0]=soma-reset;trace[i,1]=reset;trace[i,2]=soma;trace[i,3]=np.sum(a>0);spike=False').replace('return counts,history*dt,dcounts,weight_history,strength_history,frozen','return counts,history*dt,dcounts,weight_history,strength_history,frozen,trace')
ns={'__name__':'trace','__file__':str(p)};exec(compile(src,str(p),'exec'),ns)
d=json.loads(p.with_name('results.json').read_text());replays=[]
for row in d['rows']:
 if row['case']!='fig9_bsp':continue
 for pair in m.PAIRS:
  h=ns['sim'](np.array(row['weights']),np.array(row['strength'][-2]),np.array(row['final_lr']),np.array(row['branch_mapping']),m.drive([pair]),5.,.0005,row['seed']+5000,False,True)
  v=h[-1];f=v[:,3]>0
  hz=h[0].sum()/5
  vals=dict(seed=row['seed'],pair=pair,hz=hz,branch_active_fraction=float(f.mean()),mean_drive=float(v[:,0].mean()),mean_reset=float(v[:,1].mean()),p95_drive=float(np.quantile(v[:,0],.95)),mean_drive_active=float(v[f,0].mean()) if np.any(f) else None)
  replays.append(vals);print(vals,flush=True)
p.with_name('soma-audit.json').write_text(json.dumps(dict(clamp=rows,replays=replays),indent=2,allow_nan=False))
