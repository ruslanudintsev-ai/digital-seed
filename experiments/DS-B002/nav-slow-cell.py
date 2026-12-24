"""Independent clamp check and current-clamp sensitivity of the slow gate.
No parameter selection using cell outcomes; no claim of native AIS validation."""
import json,numpy as np
from pathlib import Path
from neuron import h
path=Path(__file__).parent
exec(compile((path/"soma-ais-pilot.py").read_text().split("configs=[",1)[0],"soma-ais-pilot.py","exec"))
params=[p for p in json.loads((path/"nav-slow-fit.json").read_text(encoding="utf-8-sig"))["rows"] if p["isoform"]=="nav12"]
def enable(sec,p,floor_kind,enabled=True):
    gb=sec.gbar_na_human;shift=sec.vshift_na_human
    sec.uninsert("na_human");sec.insert("na_human_slow")
    sec.gbar_na_human_slow=gb;sec.vshift_na_human_slow=shift
    z=sec(.5).na_human_slow;q=p["voltage_fit"]
    z.slow_half=q["half_mv"];z.slow_k=q["slope_mv"]
    z.slow_floor=q["floor"] if floor_kind=="voltage_fit" else p["s_inf_0"]
    z.tau0=p["tau_entry_0_ms"];z.tau120=p["tau_recovery_minus120_ms"]
    z.slow_enabled=int(enabled)
def clamp(p,floor,dt,kind):
    h.celsius=23.5;h.dt=dt
    c=h.Section(name="patch");c.L=c.diam=10;c.insert("na_human")
    enable(c,p,floor);c.ena=8.314462618*(23.5+273.15)/96485.33212*1000*np.log(5)
    z=c(.5);m=z.na_human_slow
    vc=h.VClamp(z);vc.dur[0]=20000;vc.amp[0]=-120
    h.finitialize(-120);h.continuerun(200)
    if kind=="entry":
        vc.amp[0]=0;h.continuerun(5200);end=float(m.s)
        vc.amp[0]=-120;h.continuerun(5210);return dict(end=end,after_10ms=float(m.s))
    vc.amp[0]=0;h.continuerun(5200);start=float(m.s)
    vc.amp[0]=-120;h.continuerun(6200);return dict(start=start,after_1000ms=float(m.s))
def count(x,t,lo,hi):
    cand=np.flatnonzero((x[1:-1]>0)&(x[1:-1]>=x[:-2])&(x[1:-1]>x[2:])&(t[1:-1]>=lo)&(t[1:-1]<hi))+1
    out=[]
    for i in cand:
        if not out or np.min(x[out[-1]:i])<-20:out.append(i)
    return len(out)
def trial(mode,p,floor,loc,dt,amp,duration):
    h.celsius=34;h.dt=dt
    fna,fk=(.25,np.pi*39.50*1.42/AREA) if mode=="Na25" else (.5,.5)
    soma,ais,b=make(mode,fna,fk)
    if p:
        enable(soma,p,floor,loc=="both");enable(ais,p,floor,True)
    start=2000;stop=start+duration;end=stop+5000
    pulse=h.IClamp(soma(.5));pulse.delay=start;pulse.dur=duration;pulse.amp=amp/1000
    probe=h.IClamp(soma(.5));probe.delay=end;probe.dur=5;probe.amp=.7
    tv=h.Vector().record(h._ref_t);sv=h.Vector().record(soma(.5)._ref_v);av=h.Vector().record(ais(.5)._ref_v)
    sg=h.Vector().record(soma(.5).na_human_slow._ref_s) if p else None
    ag=h.Vector().record(ais(.5).na_human_slow._ref_s) if p else None
    h.finitialize(-70);h.continuerun(end+500)
    t=np.asarray(tv);s=np.asarray(sv);a=np.asarray(av)
    assert np.isfinite(s).all() and np.isfinite(a).all()
    at=lambda x,v:float(x[np.argmin(abs(t-v))])
    rest=at(s,start-1);ra=at(a,start-1);pre=at(s,end-1);pa=at(a,end-1)
    res=dict(mode=mode,condition=p["condition"] if p else "baseline",floor=floor,location=loc,dt_ms=dt,current_pA=amp,duration_ms=duration,rest_mv=rest,ais_rest_mv=ra,soma_peaks=count(s,t,start,stop+100),ais_peaks=count(a,t,start,stop+100),late_stim_mv=at(s,stop-dt),pre_probe_mv=pre,ais_pre_probe_mv=pa,recovered_2mv=abs(pre-rest)<2 and abs(pa-ra)<2,probe_peaks=count(s,t,end,end+100),final_mv=float(s[-1]))
    if p:
        for name,g in (("soma",np.asarray(sg)),("ais",np.asarray(ag))):
            assert np.isfinite(g).all() and g.min()>=-1e-8 and g.max()<=1+1e-8
            res[name+"_slow"]={k:at(g,v) for k,v in (("rest",start-1),("end_stim",stop-dt),("pre_probe",end-1))}
    return res
checks=[dict(condition=p["condition"],floor=floor,dt_ms=dt,kind=kind,**clamp(p,floor,dt,kind)) for p in params for floor in ("entry_fit","voltage_fit") for dt in (.1,.05) for kind in ("entry","recovery")]
rows=[]
for mode in ("Na25","Na50K50"):
    for p,floor,loc in [(None,"none","none")]+[(p,f,l) for p in params for f in ("entry_fit","voltage_fit") for l in ("ais","both")]:
        for dt in (.025,.0125):
            for amp,dur in ((700,5),(100,500),(350,500),(700,500)):
                rows.append(trial(mode,p,floor,loc,dt,amp,dur))
print(json.dumps(dict(protocol="Isolated original fast sodium mechanism plus bounded slow gate. Separate calibration conditions for expressed human NaV1.2 control and mouse PRRT2. Voltage floor/entry floor sensitivity; tau(V) log-linear interpolation between -120 and 0 mV, clipped outside; unmeasured. Same slow rates at 23.5 C clamp and 34 C cell (no measured Q10). Same maximum conductance budgets as baseline. Equilibrate 2 s, stimulus, 5 s recovery, probe. Recovery within 2 mV in both compartments before probe. No tuning on spiking. Clamp reports gate state, not measured peak current; no native subtype claim.",clamp_checks=checks,rows=rows),indent=2,allow_nan=False))