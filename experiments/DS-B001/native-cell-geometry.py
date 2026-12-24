"""Fixed-density cell geometry and passive input sensitivity.
No fitted geometry, no use of ambiguous DANDI data.
"""
import json, numpy as np
from neuron import h
h.celsius=34
def simulate(area, mode, current):
    cell=h.Section();cell.L=cell.diam=(area/np.pi)**.5
    cell.Ra=200;cell.cm=1;cell.insert("pas")
    cell.g_pas=.0001;cell.e_pas=-70
    if mode=="active":
        cell.insert("na_human");cell.insert("k_human")
        cell.ena=68;cell.ek=-86
        cell.vshift_na_human=-10;cell.vshift_k_human=-10
        cell.gbar_na_human=114.47654963753565;cell.gbar_k_human=29.045736151752504
    pulse=h.IClamp(cell(.5));pulse.delay=500;pulse.dur=300;pulse.amp=current/1000
    h.dt=.025;h.finitialize(-70)
    v=[]
    for _ in range(round(850/h.dt)):
        h.fadvance();v.append(float(cell(.5).v))
    a=np.array(v); start=round(500/h.dt); stop=round(800/h.dt)
    baseline=float(a[start-1]);steady=float(a[stop-1]);delta=steady-baseline
    target=baseline+.6321205588*delta
    candidates=np.where(a[start:stop]<=target)[0] if delta<0 else np.where(a[start:stop]>=target)[0]
    return dict(area_um2=area,actual_area_um2=float(h.area(.5,sec=cell)),mode=mode,current_pA=current,baseline_mv=baseline,steady_mv=steady,delta_mv=delta,R_mohm=1000*delta/current,tau_63_ms=float((candidates[0]+1)*h.dt) if len(candidates) else None,finite=bool(np.isfinite(a).all()))
rows=[]
for area in (100*np.pi,2000,5000,10000):
    for mode in ("passive","active"):
        for current in (-10*area/(100*np.pi),-20,-70):
            rows.append(simulate(area,mode,current))
print(json.dumps({"scope":"Fixed-density equivalent single compartment area sensitivity; 500ms rest, 300ms negative current; no morphologic claim/fitting. 63% response time is descriptive, not exponential fit. Native original MODs.", "rows":rows},indent=2,allow_nan=False))