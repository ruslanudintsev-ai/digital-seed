"""Exploratory cross-protocol Kv4.2 replay on Wilbers human AP command.
No rate or conductance fitting; heterologous room-temperature parameters are
not adult cortical densities/kinetics. Thermal-only 34 C is sensitivity, not Q10.
"""
import csv,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm

def load(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
base=load('kv42-markov-replay')
aux=load('kv42-accessory-replay')
root=Path(sys.argv[1])
src=root/'H_wide.csv'; amp=root/'318543-amps_k.csv'
assert hashlib.sha1(src.read_bytes()).hexdigest()=='e209550ce746483de580459f7d8e40de91ec3667'
assert hashlib.sha1(amp.read_bytes()).hexdigest()=='7b7c6906d39fae9382f20deb310621fa48c07cf0'
raw=np.loadtxt(src,delimiter=',',skiprows=1)
obs=np.array([float(r['amp']) for r in csv.DictReader(amp.open()) if r['species']=='H'])
idx=np.flatnonzero((raw[1:-1]>0)&(raw[:-2]<raw[1:-1])&(raw[1:-1]>=raw[2:]))+1
groups=[]
for j in idx:
    if not groups or j-groups[-1][-1]>125:groups.append([])
    groups[-1].append(j)
peaks=[max(g,key=lambda j:raw[j]) for g in groups]
assert len(peaks)==240 and len(obs)==200
stop=peaks[199]+875
raw=raw[:stop+1]
rows=[]
def metric(y):
    return {'rmse_pp':float(np.sqrt(np.mean((y-obs)**2))*100),
            'late_rmse_pp':float(np.sqrt(np.mean((y[100:]-obs[100:])**2))*100),
            'fifth':float(y[4]),'last':float(y[-1])}
for temp,stride,dv in [(21,2,.25),(21,1,.125),(34,2,.25),(34,1,.125)]:
    v=raw[::stride];dt=.008*stride
    midpoint=(v[:-1]+v[1:])/2
    values,ind=np.unique(np.round(midpoint/dv)*dv,return_inverse=True)
    for name in ['original',*aux.P]:
        gen=(lambda z:base.generator(z,temp)) if name=='original' else (lambda z:aux.generator(z,temp,aux.P[name]))
        ms=np.array([expm(gen(z)*dt/1000) for z in values])
        assert np.max(abs(ms.sum(1)-1))<1e-9 and ms.min()>-1e-12
        p=base.equilibrium(gen(v[0]));opening=np.empty(len(v));opening[0]=p[base.O]
        mass=0.;min_p=1.
        for j,k in enumerate(ind,1):
            p=ms[k]@p;opening[j]=p[base.O]
            if j%1000==0:mass=max(mass,abs(p.sum()-1));min_p=min(min_p,p.min())
        assert mass<1e-7 and min_p>-1e-9
        current=opening*(v+101.)
        arr=[]
        for j in peaks[:200]:
            i=round(j/stride)
            sl=slice(max(0,i-round(1/dt)),min(len(v),i+round(2/dt)+1))
            arr.append(float(current[sl].max()))
        arr=np.array(arr);y=arr/arr[0]
        row={'variant':name,'temperature_c':temp,'dt_ms':dt,'voltage_rounding_mv':dv,'unit_conductance_peak_1_mv':float(arr[0]),'max_mass_error':float(mass),'minimum_sampled_probability':float(min_p),'curve':y.tolist(),**metric(y)}
        rows.append(row)
        print(name,temp,dt,row['rmse_pp'],row['fifth'],row['last'],flush=True)
checks=[]
for temp in (21,34):
    for name in ['original',*aux.P]:
        a,b=[r for r in rows if r['temperature_c']==temp and r['variant']==name]
        checks.append({'name':name,'temp_c':temp,'max_curve_difference_pp':float(100*np.max(abs(np.array(a['curve'])-b['curve'])))})
# Baseline of published aggregate K data from the previous matched command.
result={'status':'diagnostic cross-protocol only, not physiological validation or incorporation',
        'source':'Wilbers 2023 DOI 10.1126/sciadv.ade3300; Baehring 2001 and Barghaan 2008',
        'method':'200 human AP waveform peaks, full prehistory, EK -101 mV as in earlier aggregate replay, exact piecewise constant propagation with midpoint voltage rounding; compare two combined temporal/voltage resolutions; no shifts or rate fitting. Heterologous channel parameters 21 C, 34 C only RT/F adjustment without known kinetic Q10. Peak current for each candidate normalized to first; unknown native mixture and density.',
        'observed':obs.tolist(),'rows':rows,'numerical_checks':checks}
Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(checks)
