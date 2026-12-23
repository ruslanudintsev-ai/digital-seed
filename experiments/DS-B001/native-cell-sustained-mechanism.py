"""Mechanistic analysis of sustained-current loss of firing in the original Na/K cell."""
import json,numpy as np
from neuron import h
h.load_file("stdrun.hoc"); h.celsius=34
s=h.Section();s.L=s.diam=(10000/np.pi)**.5;s.Ra=200;s.cm=1
s.insert("pas");s.insert("na_human");s.insert("k_human")
s.g_pas=.0001;s.e_pas=-70;s.ena=68;s.ek=-86
s.vshift_na_human=-10;s.vshift_k_human=-10
s.gbar_na_human=114.47654963753565;s.gbar_k_human=29.045736151752504
seg=s(.5);p=h.IClamp(seg);p.delay=0;p.dur=1e9
gates=("m_na_human","h_na_human","m_k_human","h1_k_human","h2_k_human")
names=("v",*gates,"ina","ik","i_pas")
def state():
    return {k:float(getattr(seg,k)) for k in names}
def run(dt,current,mode,gap=0,gap_current=0):
    h.dt=dt;p.amp=0;h.finitialize(-70)
    n=round(1200/dt); onset=round(150/dt); intervention=round(650/dt); end=round((650+gap)/dt); stop=round(1150/dt)
    record=[];v=np.empty(n+1);v[0]=seg.v;ref=None
    samples={round(t/dt):t for t in (149,150,155,160,170,200,300,649,650,651,655,660,670,700,750,800,900,1149,1199)}
    for j in range(n):
        if j==onset:ref=state()
        if j==intervention:
            before=state()
            selected={"sham":gates,"na":("h_na_human",),"k_fast":("h1_k_human",),"k_slow":("h2_k_human",),"k_all":gates[3:],"all_inactivation":(gates[1],*gates[3:])}.get(mode,())
            for k in selected: setattr(seg,k,before[k] if mode=="sham" else ref[k])
            event={"before":before,"after":state()}
        p.amp=(0 if j<onset or j>=stop else gap_current if mode=="gap" and intervention<=j<end else current)/1000
        if j in samples:record.append({"time_ms":samples[j]-150,"current_pA":p.amp*1000,**state()})
        h.fadvance();v[j+1]=seg.v
    assert np.isfinite(v).all()
    idx=np.flatnonzero((v[1:-1]>0)&(v[1:-1]>=v[:-2])&(v[1:-1]>v[2:]))+1
    peaks=[]
    for i in idx:
        if not peaks or np.min(v[peaks[-1]:i])<-20:peaks.append(int(i))
    times=[float(i*dt-150) for i in peaks if onset<=i<stop]
    return {"dt_ms":dt,"current_pA":current,"mode":mode,"gap_ms":gap,"gap_current_pA":gap_current,
            "peaks_ms":times,"after_resume_peaks_ms":[t for t in times if t>=500+gap],"states":record,"intervention":event}
rows=[]
for dt in (.025,.0125):
    for current in (100,200,350,700):
        rows.append(run(dt,current,"control"))
    for mode in ("sham","na","k_fast","k_slow","k_all","all_inactivation"):
        rows.append(run(dt,700,mode))
    for gap in (5,10,20,50,100):
        for gi in (0,-100):
            rows.append(run(dt,700,"gap",gap,gi))
print(json.dumps({"scope":"Unchanged 10000um2 single compartment; 1s sustained input; one-time diagnostic intervention at 500ms or genuine current interruption. Artificial state restoration is a counterfactual, not a physiological mechanism. No fitting. Peak criterion >0mV, intervening trough <-20mV; not proof of regenerative AP under all current levels.","rows":rows},indent=2,allow_nan=False))