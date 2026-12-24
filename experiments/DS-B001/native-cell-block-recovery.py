"""Test recovery from depolarized state after strong current input ends."""
import json,numpy as np
from neuron import h
h.load_file("stdrun.hoc");h.celsius=34
s=h.Section();s.L=s.diam=(10000/np.pi)**.5;s.Ra=200;s.cm=1
s.insert("pas");s.insert("na_human");s.insert("k_human")
s.g_pas=.0001;s.e_pas=-70;s.ena=68;s.ek=-86
s.vshift_na_human=-10;s.vshift_k_human=-10
s.gbar_na_human=114.47654963753565;s.gbar_k_human=29.045736151752504
seg=s(.5);p=h.IClamp(seg);p.delay=0;p.dur=1e9
t=h.Vector().record(h._ref_t);v=h.Vector().record(seg._ref_v);na=h.Vector().record(seg._ref_h_na_human)
def run(dt,stim,reset,gap):
    h.dt=dt; p.amp=0; h.finitialize(-70)
    h.continuerun(150);p.amp=stim/1000;h.continuerun(650)
    p.amp=reset/1000;h.continuerun(650+gap)
    p.amp=0;h.continuerun(2650)
    pre_probe=float(seg.v);pre_na=float(seg.h_na_human)
    p.amp=.1;h.continuerun(2750);p.amp=0;h.continuerun(2770)
    a=np.array(v);ts=np.array(t);n=np.array(na);assert np.isfinite(a).all()
    peaks=np.flatnonzero((a[1:-1]>0)&(a[1:-1]>=a[:-2])&(a[1:-1]>a[2:]))+1
    return {"dt_ms":dt,"stim_pA":stim,"reset_pA":reset,"reset_ms":gap,"pre_probe_v":pre_probe,"pre_probe_na_h":pre_na,"probe_peaks":int(np.sum((ts[peaks]>=2650)&(ts[peaks]<2750))),"samples":[{"t_ms":q,"v":float(a[np.argmin(abs(ts-q))]),"na_h":float(n[np.argmin(abs(ts-q))])} for q in (149,649,655,670,750,1150,2150,2649)]}
rows=[]
for dt in (.025,.0125):
    for stim in (0,100,700):
        rows.append(run(dt,stim,0,0))
    for reset in (-100,-300,-500,-1000):
        for gap in (20,100):
            rows.append(run(dt,700,reset,gap))
print(json.dumps({"scope":"500ms conditioning, 2s postconditioning interval including optional negative pulse, then 100pA 100ms probe; negative pulses are diagnostic, not biological validation. No fit.","rows":rows},indent=2,allow_nan=False))