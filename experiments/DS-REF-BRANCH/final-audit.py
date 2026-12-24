"""Final bounded check: published Eq 1 / 9 timing interpretations; simplified Eq 17 separately."""
import json,numpy as np
from pathlib import Path
from scipy.integrate import solve_ivp
p=Path(__file__).with_name('legenstein-maass.py');src=p.read_text(encoding='utf-8-sig')
# Equation 1 places w(t) outside convolution; physical event-weight convention is alternative.
event_weight=src.replace('last=np.full(n,-1.)','ws=np.zeros(n);wf=np.zeros(n);last=np.full(n,-1.)').replace('slow[j]*=decay20;fast[j]*=decay07;','slow[j]*=decay20;fast[j]*=decay07;ws[j]*=decay20;wf[j]*=decay07;').replace('slow[j]+=1.;fast[j]+=1.','slow[j]+=1.;fast[j]+=1.;ws[j]+=w[j];wf[j]+=w[j]').replace('p[branch[j]]+=w[j]*1.3*(slow[j]-fast[j])','p[branch[j]]+=1.3*(ws[j]-wf[j])')
hazard=src.replace('min(1.,52.*np.exp((soma-20.)/4.)*dt)','-np.expm1(-52.*np.exp((soma-20.)/4.)*dt)')
cases={'baseline':src,'event_weight':event_weight,'exact_hazard':hazard}
rows=[]
for name,code in cases.items():
 ns={'__name__':name,'__file__':str(p)};exec(compile(code,str(p),'exec'),ns)
 for seed in range(660001,660006):
  rng=np.random.default_rng(seed);branch=rng.integers(0,6,864);w=rng.uniform(.0025,.0225,864);u=np.full(6,.5);lr=np.ones(864)
  h=ns['sim'](w,u,lr,branch,ns['drive']([(0,2)]),40.,.0005,seed+1000,True,True)
  assert np.isfinite(w).all()
  row=dict(seed=seed,mode=name,rate=float(sum(h[0][-11:-1])/10),duty=float(np.max(h[2][-11:-1].sum(axis=0)/20000)),frozen=int((lr==0).sum()))
  rows.append(row);print(row,flush=True)
# Eq 17: dimensionless time, choose delta/lambda so sufficient condition kappa>=delta/lambda*rho0 holds.
# This is illustrative theorem-region test (not Table2 calibration).
rho0=52.;theta=20.;width=4.;kappa=1.;ratio=.5/rho0
def derivative(t,b):return b*(b+kappa-ratio*rho0*np.exp((b.sum()-theta)/width))
theory=[]
for seed in range(10):
 b0=np.random.default_rng(seed).uniform(.1,.4,6);winner=int(b0.argmax())
 sol=solve_ivp(derivative,(0,100),b0,rtol=1e-9,atol=1e-11,max_step=.1,method='Radau')
 assert sol.success
 end=sol.y[:,-1];assert end.argmax()==winner and end[winner]>0 and np.max(np.delete(end,winner))<1e-7
 theory.append(dict(seed=seed,b0=b0.tolist(),final=end.tolist(),winner=winner))
print('theory final',theory[0])
summary={name:{k:float(np.mean([r[k] for r in rows if r['mode']==name])) for k in ('rate','duty','frozen')} for name in cases}
p.with_name('final-audit.json').write_text(json.dumps(dict(scope='Independent Eq1/6 semantics sensitivity and separate normalized mean-field Eq17 illustrative theorem regime, no Table2 tuning.',rows=rows,summary=summary,theory=theory),indent=2,allow_nan=False))
print(summary)

