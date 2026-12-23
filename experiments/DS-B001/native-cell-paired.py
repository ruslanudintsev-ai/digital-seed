"""Operational paired-pulse excitability of the existing native cell, not a biological refractory measurement."""
import json, numpy as np
from neuron import h
h.load_file("stdrun.hoc"); h.celsius=34
s=h.Section(); s.L=s.diam=10; s.Ra=200;s.cm=1
s.insert("pas");s.insert("na_human");s.insert("k_human")
s.g_pas=.0001;s.e_pas=-70;s.ena=68;s.ek=-86
s.vshift_na_human=-10;s.vshift_k_human=-10
s.gbar_na_human=114.47654963753565;s.gbar_k_human=29.045736151752504
a=h.IClamp(s(.5)); b=h.IClamp(s(.5))
a.delay=100;a.dur=1;b.dur=1
t=h.Vector().record(h._ref_t); v=h.Vector().record(s(.5)._ref_v)
def trial(dt,first,second=0,interval=100):
    h.dt=dt; a.amp=first/1000; b.amp=second/1000; b.delay=a.delay+interval
    h.finitialize(-70);h.continuerun(b.delay+15 if second else a.delay+15)
    x=np.array(v); ts=np.array(t)
    assert np.isfinite(x).all()
    # One local maximum above 0 mV per event, requiring repolarization under -20 mV between events.
    peaks=[]
    for i in np.flatnonzero((x[1:-1]>0)&(x[1:-1]>=x[:-2])&(x[1:-1]>x[2:]))+1:
        if not peaks or np.min(x[peaks[-1]:i])<-20:
            peaks.append(int(i))
    return {"peaks_ms":[round(float(ts[i]-a.delay),6) for i in peaks],"peak_mv":[float(x[i]) for i in peaks],"rest_mv":float(x[np.searchsorted(ts,a.delay-.1)]),"max_mv":float(x.max())}
def threshold(dt):
    lo,hi=0,500
    assert len(trial(dt,hi)["peaks_ms"])>=1
    while hi-lo>1:
        m=(lo+hi)//2
        if trial(dt,m)["peaks_ms"]:hi=m
        else:lo=m
    return hi
rows=[];controls={}
for dt in (.01,.005):
    base=threshold(dt); first=round(1.5*base)
    c=trial(dt,first); assert len(c["peaks_ms"])==1
    controls[str(dt)]={"threshold_pA":base,"conditioning_pA":first,"single":c}
    for gap in (1,1.5,2,2.5,3,4,5,7,10,15,20,30,50,100):
        for ratio in (.5,.75,1,1.25,1.5,2,3,4,6,8):
            second=round(base*ratio)
            r=trial(dt,first,second,gap)
            rows.append(dict(dt_ms=dt,interval_onset_ms=gap,second_pA=second,ratio=ratio,**r))
print(json.dumps({"scope":"Existing source-inspired 34 C native Na/K single compartment; 100 ms pre-rest; 1 ms current pulses. Threshold is minimum 1 pA-grid current on rest control, not long-duration rheobase. Intervals measured onset-to-onset, and AP times relative to first onset. Second distinct peak >0 mV and trough <-20 mV. No test for true absolute refractoriness at unbounded currents. No calibration or claim of biological equivalence.","controls":controls,"rows":rows},indent=2,allow_nan=False))