import json
import numpy as np
from neuron import h
h.celsius=34
s=h.Section();s.L=s.diam=10;s.Ra=200;s.cm=1
s.insert("pas");s.insert("na_human");s.insert("k_human")
s.g_pas=.0001;s.e_pas=-70;s.ena=68;s.ek=-86
s.vshift_na_human=-10;s.vshift_k_human=-10
s.gbar_na_human=114.47654963753565;s.gbar_k_human=29.045736151752504
pulse=h.IClamp(s(.5));pulse.delay=2;pulse.dur=3
def single(amp):
 h.dt=.1; pulse.amp=amp;h.finitialize(-70)
 mx=-70
 for _ in range(70):
  h.fadvance();mx=max(mx,float(s(.5).v))
 return mx
# Bounded threshold search on exact 1 pA grid, no fit to physiological target.
lo,hi=0,1000
assert single(hi/1000)>-20
while hi-lo>1:
 mid=(lo+hi)//2
 if single(mid/1000)>-20:hi=mid
 else:lo=mid
rheo=hi
def train(dt,amp,freq,count,area):
 s.L=s.diam=(area/np.pi)**.5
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
areas=(100*np.pi,2000.,5000.,10000.)
out={"scope":"Unchanged densities, equivalent single compartment, 30 pA reference at 314.16 um2, scaled current by area vs fixed 30 pA; no fitted geometry or biological validation","rheobase_pA":rheo,"frequency_results":{str(freq):{str(area):{mode:train(.005,rheo*1.5/1000*(area/areas[0] if mode=="density" else 1),freq,20,area) for mode in ("density","fixed_current")} for area in areas} for freq in (40,70)}}
print(json.dumps(out,indent=2,allow_nan=False))