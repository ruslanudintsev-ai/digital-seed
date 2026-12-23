import json, csv, hashlib, sys
from pathlib import Path
import numpy as np
from neuron import h
h.celsius=34
s=h.Section();s.L=s.diam=10;s.Ra=200;s.cm=1
s.insert("pas");s.insert("na_human");s.insert("k_human");s.insert("na_mouse");s.insert("k_mouse")
s.g_pas=.0001;s.e_pas=-70;s.ena=68;s.ek=-86
s.vshift_na_human=-10;s.vshift_k_human=-10;s.vshift_na_mouse=-10;s.vshift_k_mouse=-10
h.gbar_na_human=114.47654963753565;h.gbar_k_human=29.045736151752504
h.na_human_ratio_na_human=1;h.k_human_ratio_k_human=1
pulse=h.IClamp(s(.5));pulse.delay=2;pulse.dur=3
def single(amp):
 h.dt=.1; pulse.delay=2; pulse.dur=3; pulse.amp=amp;h.finitialize(-70)
 mx=-70
 for _ in range(70):
  h.fadvance();mx=max(mx,float(s(.5).v))
 return mx
# Bounded threshold search on exact 1 pA grid, no fit to physiological target.
def threshold():
 lo,hi=0,1000
 assert single(hi/1000)>-20
 while hi-lo>1:
  mid=(lo+hi)//2
  if single(mid/1000)>-20:hi=mid
  else:lo=mid
 return hi
def train(dt,amp,freq,count):
 h.dt=dt;pulse.delay=0;pulse.dur=1e9;pulse.amp=0
 t=[0,2];a=[0,0]
 for i in range(count):
  start=2+1000/freq*i;t.extend([start,start+3,start+3,start+1000/freq]);a.extend([amp,amp,0,0])
 tv=h.Vector(t);av=h.Vector(a);av.play(pulse._ref_amp,tv,1)
 h.finitialize(-70)
 v=[float(s(.5).v)]
 for j in range(round((4+1000*count/freq)/dt)):
  h.fadvance();v.append(float(s(.5).v))
 av.play_remove()
 v=np.array(v)
 peaks=[i for i in range(1,len(v)-1) if v[i]>0 and v[i-1]<v[i]>=v[i+1]]
 rows=[]
 for i in peaks:
  x=v[max(0,i-round(1/dt)):min(len(v),i+round(3/dt)+1)]
  dv=np.diff(x)/dt
  rows.append({"time_ms":i*dt,"peak_mv":float(v[i]),"up_mv_ms":float(dv.max()),"down_mv_ms":float(dv.min())})
 return {"spikes":rows,"finite":bool(np.isfinite(v).all()),"baseline_mv":float(v[round(1/dt)])}
root=Path(sys.argv[1])
def grid(name):
 with (root/name).open() as f:
  a=list(csv.reader(f))
 return {(round(float(row[0]),8),round(float(col),8)):float(x)
         for row in a[1:] for col,x in zip(a[0][1:],row[1:])}
na=grid("318551-gbar_na.csv")
k=grid("318552-gbar_k.csv")
def setg(g):
 h.gbar_na_human,h.gbar_k_human=g
def ratios(a,b):
 h.na_human_ratio_na_human=a;h.k_human_ratio_k_human=b
# Traverse 20 published grid positions at each diagonal and off-diagonal
# selected endpoints, using exact archived node values. Compare orderings
# rather than refit. Deliberately reset starting density before each sequence.
points=sorted(na); assert len(points)==400 and set(na)==set(k)
def go(points):
 old=(96.01446023,48.84943554);setg(old)
 rows=[]
 for a,b in points:
  ratios(a,b); stale=threshold()
  current=na[a,b],k[a,b];setg(current);fresh=threshold()
  stale_response=train(.005,stale*1.5/1000,40,5)
  fresh_response=train(.005,fresh*1.5/1000,40,5)
  rows.append(dict(na_ratio=a,k_ratio=b,previous_density=old,new_density=current,
   stale_threshold_pA=stale,fresh_threshold_pA=fresh,stale=stale_response,fresh=fresh_response))
  old=current
  if len(rows)%40==0: print(f"completed {len(rows)} of {len(points)}",file=sys.stderr,flush=True)
 return rows
out={"scope":"Original four current-clamp MODs, exact published density-grid nodes, compare threshold before vs after density update. Bounded 1pA threshold search (not exact original procedure); no fitting. Full 20x20 grid forward and reverse; 1600 short trajectories.","forward":go(points),"reverse":go(points[::-1])}
print(json.dumps(out,indent=2,allow_nan=False))