"""No-fit comparison of existing aggregate somatic K model to human axonal data.
The original paper's voltages are not junction-potential corrected. Both
raw and +(-15.2 mV) corrected coordinates are tested explicitly.
"""
import json,numpy as np
from neuron import h
def assay(dt,delay,shift,offset):
    h.celsius=35; h.dt=dt
    cell=h.Section(name="patch");cell.L=cell.diam=10
    cell.insert("k_human");cell.ek=-105+offset;cell.vshift_k_human=shift
    seg=cell(.5)
    clamp=h.VClamp(seg)
    durs=[200,3000,delay,10];amps=[-80+offset,20+offset,-80+offset,20+offset]
    command=np.concatenate([np.full(round(d/dt),v) for d,v in zip(durs,amps)])
    clamp.dur[0]=sum(durs);vec=h.Vector(command);vec.play(clamp._ref_amp[0],dt)
    h.finitialize(amps[0]);cur=[float(seg.ik)]
    for _ in command:
        h.fadvance();cur.append(float(seg.ik))
    vec.play_remove()
    t=np.arange(len(cur))*dt;a=np.asarray(cur)
    # Initial peak over the first 10 ms, equal window for the separate test.
    first=a[(t>200)&(t<=210)].max();second=a[(t>3200+delay)&(t<=3210+delay)].max()
    return dict(dt_ms=dt,delay_ms=delay,model_shift_mv=shift,coordinate_offset_mv=offset,ratio=float(second/first),end_conditioning_ratio=float(a[np.argmin(abs(t-3200))]/first))
rows=[assay(dt,d,s,o) for dt in (.1,.05) for d in (100,300,1000,3000) for s in (0,-10) for o in (0,-15.2)]
print(json.dumps(dict(protocol="35C; existing aggregate somatic K model only, no fit. Mittermaier Fig2d holding -80, 3s +20, recovery delays 100/300/1000/3000 ms and 10-ms assumed test at +20 (not specified in paper). Raw and LJP corrected coordinates with consistent EK shift; original vshift=0 and cell-model -10. Normalized peak equals initial 10ms peak; axon whole-bleb vs somatic patch not direct interchangeability.",rows=rows),indent=2,allow_nan=False))