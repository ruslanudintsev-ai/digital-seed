"""Independent Planert-like current steps in the unchanged human Na/K compartment.
Areas are previous sensitivity points, not selected or fit to these reference data."""
import json,numpy as np
from neuron import h
h.load_file("stdrun.hoc");h.celsius=34
def run(area,dt,current):
    s=h.Section();s.L=s.diam=(area/np.pi)**.5;s.Ra=200;s.cm=1
    s.insert("pas");s.insert("na_human");s.insert("k_human")
    s.g_pas=.0001;s.e_pas=-70;s.ena=68;s.ek=-86
    s.vshift_na_human=-10;s.vshift_k_human=-10
    s.gbar_na_human=114.47654963753565;s.gbar_k_human=29.045736151752504
    p=h.IClamp(s(.5));p.delay=150;p.dur=1000;p.amp=current/1000
    t=h.Vector().record(h._ref_t);v=h.Vector().record(s(.5)._ref_v)
    h.dt=dt;h.finitialize(-70);h.continuerun(1170)
    x=np.array(v);ts=np.array(t);assert np.isfinite(x).all()
    dv=np.diff(x)/dt
    idx=np.flatnonzero((x[1:-1]>0)&(x[1:-1]>=x[:-2])&(x[1:-1]>x[2:])&(ts[1:-1]>=150)&(ts[1:-1]<1150))+1
    peaks=[]
    for i in idx:
        if not peaks or np.min(x[peaks[-1]:i])<-20:peaks.append(int(i))
    baseline=float(np.mean(x[(ts>=100)&(ts<150)]));steady=float(np.mean(x[(ts>=1050)&(ts<1150)]))
    out={"current_pA":current,"rest_mv":baseline,"steady_mv":steady,"spikes":len(peaks),"peak_times_ms":[float(ts[i]-150) for i in peaks]}
    if current<0:
        win=x[(ts>=150)&(ts<1150)];d=steady-baseline
        hit=np.flatnonzero(win<=baseline+.6321205588*d)
        out.update(R_mohm=1000*d/current,t63_ms=float(hit[0]*dt) if len(hit) else None,sag_ratio=float((win.min()-baseline)/d))
    if len(peaks)>=3:
        z=np.diff(ts[peaks]);out["ISI_adaptation_peak_ratio"]=float(z[1]/z[0])
    if peaks:
        i=peaks[0];start=max(int(150/dt),i-round(20/dt))
        cross=np.flatnonzero((dv[start:i]>20))
        if len(cross):
            k=start+cross[0];thr=float(x[k]);pk=float(x[i]);mid=(thr+pk)/2
            left=np.flatnonzero(x[k:i+1]>=mid);right=np.flatnonzero(x[i:min(i+round(10/dt),len(x))]<=mid)
            out["first_AP"]={"threshold_mv":thr,"amplitude_mv":pk-thr,"up_mv_ms":float(dv[k:i].max()),"down_abs_mv_ms":float(-dv[i:min(i+round(5/dt),len(dv))].min()),"halfwidth_ms":float((i+right[0]-k-left[0])*dt) if len(left) and len(right) else None}
    return out
results=[]
for area in (2000,5000,10000):
    for dt in (.025,.0125):
        rows=[run(area,dt,i) for i in (-100,-50,0,*range(50,1001,50))]
        active=[r for r in rows if r["current_pA"]>0 and r["spikes"]]
        adapt=[r["ISI_adaptation_peak_ratio"] for r in active if "ISI_adaptation_peak_ratio" in r][:5]
        results.append({"area_um2":area,"dt_ms":dt,"rows":rows,"first_active":active[0] if active else None,"ISI_adaptation_mean":float(np.mean(adapt)) if adapt else None})
print(json.dumps({"scope":"Planert-like physiological current steps 1 s, same 34 C, areas already explored; no fitting, no defiltering of model, 20 mV/ms slope proxy, peak-time ISI rather than exact source slope-time, t63 not exponential fit; no biological validation.","results":results},indent=2,allow_nan=False))