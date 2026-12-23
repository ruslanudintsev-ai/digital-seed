"""Native Na current over first 200 APs in archived H_wide command."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from neuron import h

path=Path(sys.argv[1])/"H_wide.csv"
assert hashlib.sha1(path.read_bytes()).hexdigest()=="e209550ce746483de580459f7d8e40de91ec3667"
raw=np.loadtxt(path,delimiter=",",skiprows=1)
idx=np.flatnonzero((raw[1:-1]>0)&(raw[:-2]<raw[1:-1])&(raw[1:-1]>=raw[2:]))+1
groups=[]
for j in idx:
    if not groups or j-groups[-1][-1]>125: groups.append([])
    groups[-1].append(j)
peaks=[max(g,key=lambda j:raw[j]) for g in groups]
assert len(peaks)==240
assert 201<peaks[0]/125<203
stop=peaks[199]+round(7*125)
out={}
for start in (0,round(199*125)):
    for dt in (.008,.004):
        h.celsius=34
        h.dt=dt
        v=raw[start:stop+1]
        command=np.interp(np.arange(round((len(v)-1)*.008/dt)+1)*dt,np.arange(len(v))*.008,v)-10
        cell=h.Section(name="patch")
        cell.diam=10
        cell.Ra=200
        cell.cm=1
        cell.insert("na_human")
        cell.ena=141
        clamp=h.VClamp(cell(.5))
        clamp.dur[0]=len(command)*dt
        vec=h.Vector(command)
        vec.play(clamp._ref_amp[0],dt)
        h.finitialize(float(command[0]))
        seg=cell(.5); cur=[-float(seg.ina)]
        for _ in command:
            h.fadvance(); cur.append(-float(seg.ina))
        vec.play_remove()
        a=np.array(cur,dtype=float)
        rows=[]
        for n,p in enumerate(peaks[:200],1):
            k=round((p-start)*.008/dt)
            # Same peak-centered window as first-five assay; index uses initial sample.
            z=a[max(0,k-round(1/dt)):min(len(a),k+round(2/dt)+1)]
            rows.append({"ap":n,"time_ms":p/125,"peak_current_mA_cm2":float(z.max())})
        for r in rows: r["ratio_to_first"]=r["peak_current_mA_cm2"]/rows[0]["peak_current_mA_cm2"]
        out[f"{start/125:g}ms-{dt}"]={"finite":bool(np.isfinite(a).all()),"spikes":rows}
        del cur,vec,clamp,cell
print(json.dumps({"scope":"first 200 of 240 identifiable AP peaks in SHA-verified archived human H_wide voltage command; Na command -10mV shift, original MOD, 34C, ENa=141mV; full preceding history vs 199ms crop, no parameter fitting", "results":out},indent=2,allow_nan=False))