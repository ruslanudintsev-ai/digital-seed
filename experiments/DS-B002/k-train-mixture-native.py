"""Native voltage clamp: separate each existing K population, no changed kinetics."""
import hashlib,json,sys,csv
from pathlib import Path
import numpy as np
from neuron import h
h.load_file("stdrun.hoc")
root=Path(sys.argv[1])
path=root/"H_wide.csv"
assert hashlib.sha1(path.read_bytes()).hexdigest()=="e209550ce746483de580459f7d8e40de91ec3667"
ampfile=root/"318543-amps_k.csv"
assert hashlib.sha1(ampfile.read_bytes()).hexdigest()=="7b7c6906d39fae9382f20deB310621fa48c07cf0".lower()
raw=np.loadtxt(path,delimiter=",",skiprows=1)
idx=np.flatnonzero((raw[1:-1]>0)&(raw[:-2]<raw[1:-1])&(raw[1:-1]>=raw[2:]))+1
groups=[]
for j in idx:
    if not groups or j-groups[-1][-1]>125:groups.append([])
    groups[-1].append(j)
peaks=[max(g,key=lambda j:raw[j]) for g in groups]
assert len(peaks)==240
stop=peaks[199]+round(7*125)
obs=[float(r["amp"]) for r in csv.DictReader(ampfile.open()) if r["species"]=="H"]
assert len(obs)==200
# Same windows and raw/crop protocol as existing native-k-train.py; dt .008,.004
rows=[]
for start in (0,round(199*125)):
    for dt in (.008,.004):
        v=raw[start:stop+1]
        command=np.interp(np.arange(round((len(v)-1)*.008/dt)+1)*dt,np.arange(len(v))*.008,v)
        cell=h.Section(name="patch");cell.diam=10;cell.Ra=200;cell.cm=1
        cell.insert("k_human");cell.ek=-101
        z=cell(.5);k=z.k_human
        h.celsius=34;h.dt=dt
        clamp=h.VClamp(z);clamp.dur[0]=len(command)*dt
        vec=h.Vector(command);vec.play(clamp._ref_amp[0],dt)
        tv=h.Vector().record(h._ref_t);vv=h.Vector().record(z._ref_v)
        mv=h.Vector().record(k._ref_m);h1v=h.Vector().record(k._ref_h1);h2v=h.Vector().record(k._ref_h2);iv=h.Vector().record(z._ref_ik)
        h.finitialize(float(command[0]));h.continuerun((len(command)-1)*dt)
        vv,m,h1,h2,actual=map(np.asarray,(vv,mv,h1v,h2v,iv))
        g=float(k.gbar)*1e-4*m*m*(vv-cell.ek)
        # Recorded STATE and current may be one step apart; validate peak error.
        base=np.asarray([g*h1,g*h2,g]);w=np.array([.85*.6,.85*.4,.15])
        entries=[]
        for j in peaks[:200]:
            ix=round((j-start)*.008/dt)
            window=slice(max(0,ix-round(1/dt)),min(len(vv),ix+round(2/dt)+1))
            b=base[:,window]
            entries.append(dict(basis=b.tolist(),native_peak=float(actual[window].max()),reconstructed_peak=float((w@b).max())))
        rows.append(dict(start_ms=start/125,dt_ms=dt,entries=entries))
        vec.play_remove()
print(json.dumps(dict(protocol="Human Wilbers 2023 processed 200-AP K peak train, same archived H_wide command; existing original K model at 34C, EK -101, unshifted. Reconstruct component current basis using recorded activation and inactivation states, preserve total conductance. Verify reconstructed vs recorded native current before fraction fit. Source H_wide and amps_k SHA1 checked; population mean, no per-cell identification.",observed=obs,rows=rows),indent=None,allow_nan=False))