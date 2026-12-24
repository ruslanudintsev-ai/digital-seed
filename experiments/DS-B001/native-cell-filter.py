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
 # Match the 125 kHz acquisition grid. Sensitivity across filter orders,
 # no claim of exact MATLAB filter implementation. Bilinear digital
 # Butterworth magnitude squared, zero-phase, with reflected padding.
 def filt(x,order):
  pad=round(1/.008); y=np.pad(x,pad,mode="reflect")
  f=np.fft.rfftfreq(len(y),d=.008) # kHz
  gain=1/(1+(np.tan(np.pi*f*.008)/np.tan(np.pi*20*.008))**(2*order))
  return np.fft.irfft(np.fft.rfft(y)*gain,n=len(y))[pad:-pad]
 def metrics(trace,step):
  dv=np.diff(trace)/step
  peaks=[i for i in range(1,len(trace)-1) if trace[i]>0 and trace[i-1]<trace[i]>=trace[i+1]]
  rows=[]
  for i in peaks:
   d=dv[max(0,i-round(1/step)):min(len(dv),i+round(3/step))]
   rows.append({"time_ms":i*step,"peak_mv":float(trace[i]),"up_mv_ms":float(d.max()),"down_mv_ms":float(d.min())})
  return rows
 sample=np.interp(np.arange(0,(len(v)-1)*dt,.008),np.arange(len(v))*dt,v)
 modes={"raw":metrics(v,dt),"125k":metrics(sample,.008)}
 for n in (2,4,8):modes["butterworth_"+str(n)]=metrics(filt(sample,n),.008)
 return {"modes":modes,"finite":bool(np.isfinite(v).all())}
out={"scope":"Measurement sensitivity only: same unmodified model, 125kHz sampling and zero phase magnitude-squared 20kHz Butterworth response of orders 2,4,8; original MATLAB filter order/phase not known; no fitting","rheobase_pA":rheo,"stimulus_pA":rheo*1.5,"frequency_results":{str(freq):train(.0025,rheo*1.5/1000,freq,20) for freq in (10,25,40,55,70)}}
print(json.dumps(out,indent=2,allow_nan=False))