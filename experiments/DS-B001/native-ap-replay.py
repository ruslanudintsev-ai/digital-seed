import json
import sys
import hashlib
from pathlib import Path
import numpy as np
from neuron import h
root=Path(sys.argv[1])
p=root/"H_wide.csv"
assert hashlib.sha1(p.read_bytes()).hexdigest()=="e209550ce746483de580459f7d8e40de91ec3667"
raw=np.loadtxt(p,delimiter=",",skiprows=1)[round(199*125):round(307*125)+1]
peaks=np.array([i for i in range(1,len(raw)-1) if raw[i]>0 and raw[i-1]<raw[i]>=raw[i+1]])
# Voltage APs separated by ~25 ms; find the highest sample in each cluster.
groups=[]
for i in peaks:
 if not groups or i-groups[-1][-1]>125:groups.append([])
 groups[-1].append(i)
pks=[max(g,key=lambda j:raw[j]) for g in groups]
assert len(pks)==5,pks
out={}
for kind,offset in (("k",0),("na",-10)):
 for dt in (.008,.004):
  h.celsius=34; h.dt=dt
  v=np.interp(np.arange(round((len(raw)-1)*.008/dt)+1)*dt,np.arange(len(raw))*.008,raw)+offset
  cell=h.Section(name="cell")
  cell.diam=10; cell.Ra=200; cell.cm=1
  cell.insert(kind+"_human")
  if kind=="k":cell.ek=-101
  else:cell.ena=141
  vcvec=h.Vector(v)
  vc=h.VClamp(cell(.5)); vc.dur[0]=len(v)*dt
  vcvec.play(vc._ref_amp[0],dt)
  h.finitialize(float(v[0]))
  currents=[]; voltages=[]
  for j in range(len(v)):
   h.fadvance()
   seg=cell(.5); currents.append(float(seg.ik if kind=="k" else -seg.ina));voltages.append(float(seg.v))
  a=np.array(currents)
  amps=[]
  for k in pks:
   i=round(k*.008/dt)
   amps.append(float(a[max(0,i-round(1/dt)):min(len(a),i+round(2/dt)+1)].max()))
  out[f"{kind}-{dt}"]={"peak_ratios":[x/amps[0] for x in amps],"current_density_peaks":amps,"finite":bool(np.isfinite(a).all()),"max_voltage_difference_mv":float(np.max(np.abs(np.array(voltages)-v)))}
  vcvec.play_remove()
  del vc,cell
print(json.dumps({"neuron_version":h.nrnversion(),"scope":"native NEURON 8.2.7 compiled from verified original MOD source; not original 7.8 runtime; raw command crop", "results":out},indent=2,allow_nan=False))