"""Native K recovery replay of verified archive K_recovery_ss and measured delays."""
import json, sys
from pathlib import Path
import numpy as np
from neuron import h

source=json.loads(Path(sys.argv[1]).read_text())
measured=source["recovery"][0]["observed_recovery"]
assert source["recovery"][0]["species"]=="Human"

def assay(dt,delay):
    h.celsius=34
    h.dt=dt
    cell=h.Section(name="patch")
    cell.diam=10
    cell.Ra=200
    cell.cm=1
    cell.insert("k_human")
    cell.ek=-101
    seg=cell(.5)
    durs=[2,5000,delay,5]
    amps=[-120,40,-80,40]
    command=np.concatenate([np.full(round(t/dt),v) for t,v in zip(durs,amps)])
    # Explicit integer grid; archive time mask used for original-protocol test.
    vec=h.Vector(command)
    clamp=h.VClamp(seg)
    clamp.dur[0]=sum(durs)
    vec.play(clamp._ref_amp[0],dt)
    h.finitialize(amps[0])
    currents=[float(seg.ik)]
    for _ in command:
        h.fadvance()
        currents.append(float(seg.ik))
    vec.play_remove()
    t=np.arange(len(currents))*dt
    a=np.array(currents)
    first=a[(t>2)&(t<12)].max()
    # Match the archive's strict mask rather than rounding duration.
    second=a[(t>5002+delay)&(t<5002+delay+5)].max()
    return {"delay_ms":delay,"first_peak_mA_cm2":float(first),"test_peak_mA_cm2":float(second),
            "ratio_to_first":float(second/first),"finite":bool(np.isfinite(a).all())}

result={}
for name,ds in (("archive",[(2+10*i)**2 for i in range(10)]),("measured",[r["delay_ms"] for r in measured])):
    result[name]={}
    for dt in (.5,.25,.125):
        rows=[assay(dt,t) for t in ds]
        for r in rows:
            r["ratio_to_last"]=r["test_peak_mA_cm2"]/rows[-1]["test_peak_mA_cm2"]
        result[name][str(dt)]=rows
print(json.dumps({"scope":"Original native MOD and archived voltage sequence, NEURON8.2.7, not paper7.8. Conditioning pulse differs from biological 200-AP protocol; direct ratios exploratory only. No fit.", "results":result},indent=2,allow_nan=False))