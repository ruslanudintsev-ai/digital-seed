"""Sensitivity to published passive membrane parameter estimates without tuning."""
import json, math,numpy as np
from neuron import h
h.load_file("stdrun.hoc");h.celsius=34
s=h.Section();s.L=s.diam=(10000/np.pi)**.5;s.Ra=200
s.insert("pas");s.insert("na_human");s.insert("k_human")
s.e_pas=-70;s.ena=68;s.ek=-86
s.vshift_na_human=-10;s.vshift_k_human=-10
s.gbar_na_human=114.47654963753565;s.gbar_k_human=29.045736151752504
seg=s(.5);p=h.IClamp(seg);p.delay=150;p.dur=500
# Rm estimates from Hunt 2023, plus Eyal 2016 capacitance estimate (not jointly measured with Hunt Rm).
configs=[(10000,1.0,"baseline"),(27000,.73,"Hunt bounds"),(27000,.85,"Hunt bounds"),(32000,.79,"Hunt central"),(37000,.73,"Hunt bounds"),(37000,.85,"Hunt bounds"),(32000,.5,"cross-source sensitivity only")]
def roots():
    def f(v):
        h.finitialize(v);h.fcurrent();return float(seg.ina+seg.ik+seg.i_pas)
    grid=np.linspace(-100,60,801);vals=[f(float(v)) for v in grid]
    out=[]
    for a,b,fa,fb in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]):
        if fa*fb<0:
            lo,hi=float(a),float(b)
            for _ in range(40):
                mid=(lo+hi)/2
                if f(lo)*f(mid)<=0:hi=mid
                else:lo=mid
            out.append((lo+hi)/2)
    return out
def run(dt,amp,initial=-70):
    h.dt=dt;p.amp=amp/1000;h.finitialize(initial)
    t=h.Vector().record(h._ref_t);v=h.Vector().record(seg._ref_v)
    # explicit re-init records after binding
    h.finitialize(initial);h.continuerun(2650)
    a=np.array(v);ts=np.array(t);assert np.isfinite(a).all()
    cand=np.flatnonzero((a[1:-1]>0)&(a[1:-1]>=a[:-2])&(a[1:-1]>a[2:]))+1
    peaks=[]
    for i in cand:
        if not peaks or np.min(a[peaks[-1]:i])<-20:peaks.append(i)
    return {"dt_ms":dt,"stimulus_pA":amp,"initial_mv":initial,"stimulus_peaks":int(sum(150<=ts[i]<650 for i in peaks)),"final_mv":float(a[-1]),"final_na_h":float(seg.h_na_human),"v_at_149ms":float(a[np.argmin(abs(ts-149))]),"finite":True}
rows=[]
for rm,cm,label in configs:
    s.g_pas=1/rm;s.cm=cm;p.amp=0
    eq=roots()
    rows.append({"Rm_ohm_cm2":rm,"Cm_uF_cm2":cm,"provenance":label,"roots_mv":eq,"trials":[run(dt,i) for dt in (.025,.0125) for i in (100,700)]})
print(json.dumps({"scope":"Fixed cell geometry, active channel density and reversal potentials. Literature passive estimates derived for morphologically detailed cells, applied here only for sensitivity; Rm ± SD not biological limits, bounds combinations not actual individual cells. Eyal 2016 Cm=0.5 independent source, combined with Hunt central Rm only as cross-source sensitivity. No optimization or parameter selection.","rows":rows},indent=2,allow_nan=False))