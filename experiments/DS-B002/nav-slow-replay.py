"""Replay slow-inactivation paired pulses on unchanged aggregate sodium current."""
import json,numpy as np
from pathlib import Path
from neuron import h
ref=json.loads(Path(__file__).with_name("nav-slow-reference.json").read_text(encoding="utf-8-sig"))["results"]
entry=sorted(set(r["x"] for k in ("nav12_entry","nav16_entry") for r in ref[k]["control"]))
recovery=sorted(set(r["x"] for k in ("nav12_recovery","nav16_recovery") for r in ref[k]["control"]))
def assay(dt,kind,x,shift):
    h.celsius=23.5;h.dt=dt
    c=h.Section(name="patch");c.L=c.diam=10;c.insert("na_human")
    c.ena=8.314462618*(23.5+273.15)/96485.33212*1000*np.log(5)
    c.vshift_na_human=shift;z=c(.5)
    if kind=="entry":d=[200,x,10,5];v=[-120,0,-120,0]
    elif kind=="recovery":d=[200,5000,x,5];v=[-120,0,-120,0]
    else:d=[200,10000,10,5];v=[-120,x,-120,0]
    cmd=np.concatenate([np.full(round(t/dt),y) for t,y in zip(d,v)])
    clamp=h.VClamp(z);clamp.dur[0]=sum(d);vec=h.Vector(cmd);vec.play(clamp._ref_amp[0],dt)
    h.finitialize(v[0])
    cur=[float(z.ina)]
    for _ in cmd:h.fadvance();cur.append(float(z.ina))
    vec.play_remove()
    t=np.arange(len(cur))*dt;a=np.asarray(cur)
    peak=float(-a[(t>sum(d[:3]))&(t<=sum(d))].min())
    assert np.isfinite(a).all()
    return peak
out=[]
for dt in (.1,.05):
    for shift in (0,-10):
        baseline=assay(dt,"entry",2,shift)
        for kind,vals in (("entry",entry),("recovery",recovery),("voltage",list(range(-110,-9,10)))):
            raw=[(x,assay(dt,kind,x,shift)) for x in vals]
            denom=max(v for _,v in raw) if kind=="voltage" else baseline
            out.extend(dict(kind=kind,x=x,dt_ms=dt,shift_mv=shift,ratio=v/denom) for x,v in raw)
print(json.dumps(dict(protocol="Independent sweep per point, 23.5C, nominal ENa based on 50/10mM Na; actual solution includes pH titration. 0mV conditioning, -120mV recovery, 5ms test; entry baseline 2ms conditioning; recovery normalized to same 2ms baseline. Voltage 10s conditioning -110..-10mV, max-normalized. No parameter fitting; source of some time points differs by isoform, and exact sweep history may differ. Existing aggregate channel not isoform-specific.",rows=out),indent=2,allow_nan=False))