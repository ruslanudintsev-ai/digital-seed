"""Replay archived Na IV simulation protocol; longer steps are sensitivity only."""
import json,numpy as np
from neuron import h
h.celsius=25
s=h.Section();s.diam=10;s.Ra=200;s.cm=1;s.insert("na_human");s.ena=141
seg=s(.5)
def trial(dt,v,duration):
    h.dt=dt
    command=np.r_[np.full(round(2/dt),-120.),np.full(round(duration/dt),float(v))]
    clamp=h.VClamp(seg);clamp.dur[0]=2+duration
    cv=h.Vector(command);cv.play(clamp._ref_amp[0],dt)
    h.finitialize(-120)
    current=[float(seg.ina)];voltage=[float(seg.v)]
    for _ in command:
        h.fadvance();current.append(float(seg.ina));voltage.append(float(seg.v))
    cv.play_remove()
    i=np.array(current);t=np.arange(len(i))*dt;vv=np.array(voltage)
    mask=(t>2.02)&(t<2+duration);x=i[mask]
    peak=float(x.min());end=float(x[-1])
    tail=float(np.mean(x[t[mask]>2+duration-1]))
    return {"dt_ms":dt,"command_mv":v,"duration_ms":duration,"peak_mA_cm2":peak,"end_over_peak_pct":100*end/peak if peak<0 else None,"last1ms_over_peak_pct":100*tail/peak if peak<0 else None,"actual_end_mv":float(vv[mask][-1]),"h_end":float(seg.h_na_human),"finite":bool(np.isfinite(i).all())}
rows=[trial(dt,v,d) for dt in (.01,.005) for v in range(-65,11,5) for d in (10,50,200)]
print(json.dumps({"scope":"Archive 326242-channel_tools.py Na_IV: diam10, Ra200, cm1, ENa141, default L as in archive, no vshift, 25C, initialize -120, 2ms prepulse, 10ms command. End residual and mean last1ms computed independently (archive uses peaks and exponential fits). 50/200ms sensitivity only, exact measured iv_ss extraction unknown. No fit.","rows":rows},indent=2,allow_nan=False))