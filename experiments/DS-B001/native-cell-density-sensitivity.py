"""Compare source fitted and somatic measured conductance scales (not equivalent).
All density substitutions are diagnostic sensitivity, not a calibrated cortical cell."""
import json, numpy as np
from neuron import h
h.load_file("stdrun.hoc");h.celsius=34
s=h.Section();s.L=s.diam=(10000/np.pi)**.5;s.Ra=200;s.cm=1
s.insert("pas");s.insert("na_human");s.insert("k_human")
s.g_pas=.0001;s.e_pas=-70;s.ena=68;s.ek=-86
s.vshift_na_human=-10;s.vshift_k_human=-10
seg=s(.5);p=h.IClamp(seg);p.delay=150;p.dur=500
def net(v):
    h.finitialize(v);h.fcurrent();return float(seg.ina+seg.ik+seg.i_pas)
def roots():
    grid=np.arange(-100,60.01,.1);vals=[net(float(v)) for v in grid];out=[]
    for a,b,fa,fb in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]):
        if fa*fb<0:
            for _ in range(40):
                m=(a+b)/2
                if net(a)*net(m)<=0:b=m
                else:a=m
            out.append(float((a+b)/2))
    return out
def trial(dt,amp):
    h.dt=dt;p.amp=amp/1000
    t=h.Vector().record(h._ref_t);v=h.Vector().record(seg._ref_v)
    h.finitialize(-70);h.continuerun(2650)
    x=np.array(v);ts=np.array(t);assert np.isfinite(x).all()
    cand=np.flatnonzero((x[1:-1]>0)&(x[1:-1]>=x[:-2])&(x[1:-1]>x[2:]))+1
    peaks=[]
    for i in cand:
        if not peaks or np.min(x[peaks[-1]:i])<-20:peaks.append(i)
    return {"dt_ms":dt,"current_pA":amp,"peaks_during_stimulus":int(sum(150<=ts[i]<650 for i in peaks)),"baseline_mv":float(x[np.argmin(abs(ts-149))]),"peak_mv":float(x.max()),"final_mv":float(x[-1]),"final_na_h":float(seg.h_na_human)}
fit_na,fit_k=114.47654963753565,29.045736151752504
tadj=2.3**.9
configs=[("fit",fit_na,fit_k),("measured_scale_raw",5.9,31.2),("measured_scale_na_temperature_adjusted",5.9/tadj,31.2),("Na_only_raw",5.9,fit_k),("K_only_measured_scale",fit_na,31.2)]
rows=[]
for mode,na,k in configs:
    s.gbar_na_human=na;s.gbar_k_human=k
    eq=roots()
    rows.append({"mode":mode,"na_parameter_pS_um2":na,"na_temperature_scaled_max_pS_um2":na*tadj,"k_parameter_pS_um2":k,"roots_mv":eq,"trials":[trial(dt,a) for dt in (.025,.0125) for a in (100,350,700)]})
print(json.dumps({"scope":"Source figure 5H measured human somatic nucleated-patch Na 5.9, K 31.2 pS/um2 versus fitted parameter values. Peak-derived experimental density is not necessarily maximal open conductance; two literal scale interpretations tested only as counterfactuals. No density calibration, no morphology. Cell area 10000um2, 34C, 500ms stimulus, 2s recovery.","rows":rows},indent=2,allow_nan=False))