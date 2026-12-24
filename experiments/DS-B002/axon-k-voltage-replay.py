"""No-fit comparison of somatic aggregate K and axonal activation/inactivation."""
import json,numpy as np
from neuron import h
def assay(dt,kind,v,shift,offset):
    h.celsius=35;h.dt=dt
    s=h.Section(name="patch");s.L=s.diam=10;s.insert("k_human")
    s.ek=-105+offset;s.vshift_k_human=shift
    seg=s(.5);clamp=h.VClamp(seg)
    durs=[200,200 if kind=="activation" else 5000,10]
    amps=[-80+offset,(-110 if kind=="activation" else v)+offset,(v if kind=="activation" else 40)+offset]
    command=np.concatenate([np.full(round(d/dt),a) for d,a in zip(durs,amps)])
    clamp.dur[0]=sum(durs);vec=h.Vector(command);vec.play(clamp._ref_amp[0],dt)
    h.finitialize(amps[0]);curr=[float(seg.ik)]
    for _ in command:
        h.fadvance();curr.append(float(seg.ik))
    vec.play_remove()
    t=np.arange(len(curr))*dt
    a=np.array(curr);peak=a[(t>sum(durs[:2]))&(t<=sum(durs))].max()
    return dict(voltage_source_mv=v,chord=float(peak/(amps[-1]-s.ek)))
groups=[]
for dt in (.1,.05):
    for shift in (0,-10):
        for offset in (0,-15.2):
            for kind,voltages in (("activation",range(-90,71,20)),("inactivation",range(-110,1,10))):
                rows=[assay(dt,kind,v,shift,offset) for v in voltages]
                mx=max(r["chord"] for r in rows)
                for row in rows:row["normalized"]=row["chord"]/mx
                groups.append(dict(kind=kind,dt_ms=dt,shift_mv=shift,offset_mv=offset,rows=rows))
print(json.dumps(dict(protocol="Human whole-bleb Fig2b protocol with assumed 10-ms test window. Existing somatic K kinetics at 35 C; uncorrected and LJP-offset voltage coordinates, shifts 0/-10, no fit. Peak chord normalized to maximum in same simulated set.",groups=groups),indent=2,allow_nan=False))