"""Native Na recovery assay, Fig. 3F-inspired; not exact unpublished pulse widths."""
import json
import numpy as np
from neuron import h

def assay(temp, dt, voltage, delay):
    h.celsius=temp
    h.dt=dt
    cell=h.Section(name="patch")
    cell.L=cell.diam=10
    cell.Ra=200
    cell.cm=1
    cell.insert("na_human")
    cell.ena=141
    cell.vshift_na_human=0
    seg=cell(.5)
    clamp=h.SEClamp(seg)
    clamp.rs=.0001
    clamp.dur1=50
    clamp.amp1=0
    clamp.dur2=delay
    clamp.amp2=voltage
    clamp.dur3=5
    clamp.amp3=0
    h.finitialize(0)
    for _ in range(round(50/dt)): h.fadvance()
    h0=float(seg.h_na_human)
    for _ in range(round(delay/dt)): h.fadvance()
    recovered=float(seg.h_na_human)
    vm=float(seg.v)
    hinf=float(seg.hinf_na_human)
    tau=float(seg.htau_na_human)
    currents=[]
    for _ in range(round(5/dt)):
        h.fadvance()
        currents.append(-float(seg.ina))
    return dict(delay_ms=delay,h0=h0,h_before_test=recovered,voltage_mv=vm,
                h_inf=hinf,tau_ms=tau,peak_current_mA_cm2=max(currents),
                finite=bool(np.isfinite(currents).all()))

out={}
for temp in (25,34):
    out[str(temp)]={}
    for dt in (.01,.005):
        out[str(temp)][str(dt)]={}
        for v in (-90,-85,-80,-75):
            rows=[assay(temp,dt,v,t) for t in (1,2,5,10,20,40,80,168)]
            for row in rows:
                row["peak_relative_168ms"]=row["peak_current_mA_cm2"]/rows[-1]["peak_current_mA_cm2"]
                row["fraction_to_equilibrium"]=(row["h_before_test"]-row["h0"])/(row["h_inf"]-row["h0"])
            out[str(temp)][str(dt)][str(v)]=rows
print(json.dumps({"scope":"Native NEURON Fig.3F-inspired recovery assay, 0 mV conditioning (50ms chosen), recovery 1–168ms at -90 to -75 mV, 0 mV 5ms test (chosen), no LJP correction, 25C measured reference and 34C model extrapolation; original MOD, no fitting", "results":out},indent=2,allow_nan=False))