"""Exploratory extraction of public NWB current-clamp sweeps with explicit unit checks."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from .neuron import Cell
from .official_b001 import run,rest_state

def load_sweeps(path):
    import h5py
    with h5py.File(path) as f:
      stim={int(g.attrs['sweep_number']):g for g in f['stimulus/presentation'].values()}
      for g in f['acquisition'].values():
        i=int(g.attrs['sweep_number']);q=stim[i]
        v=g['data'];a=q['data']
        rate=float(g['starting_time'].attrs['rate']);arate=float(q['starting_time'].attrs['rate'])
        if rate!=arate or v.shape!=a.shape:continue
        # DANDI voltage attribute conversion=1e-12 conflicts with unit volt,
        # description and amplitudes. Preserve both; inferred raw-volts is exploratory.
        vs=np.asarray(v[:],float);rawrange=(float(vs.min()),float(vs.max()))
        vc=float(v.attrs.get('conversion',1));vo=float(v.attrs.get('offset',0))
        ic=float(a.attrs.get('conversion',1));io=float(a.attrs.get('offset',0))
        current=(np.asarray(a[:],float)*ic+io)*1e12
        declared=(vs*vc+vo)*1000
        if v.attrs.get('unit')!='volts' or a.attrs.get('unit')!='amperes':continue
        inferred=vc!=1 and .005 < np.max(np.abs(vs)) < .2 and np.max(np.abs(declared))<.001 and 'Volt' in str(g.attrs.get('description',''))
        voltage=vs*1000 if inferred else declared
        if not 5<np.max(np.abs(voltage))<200:continue
        yield i,voltage,current,rate,dict(conversion=vc,offset=vo,inferred_raw_volts=inferred,rawrange=rawrange,current_conversion=ic,current_offset=io,declared_range=[float(declared.min()),float(declared.max())],description=str(g.attrs.get('description','')))

def measure(v,i,rate):
    active=np.flatnonzero(np.abs(i)>1e-6)
    if len(active)==0:return None
    l,r=int(active[0]),int(active[-1])+1
    if not l or not np.allclose(i[l:r],np.median(i[l:r]),atol=.01,rtol=.001):return None
    dt=1000/rate;duration=(r-l)*dt
    if abs(duration-800)>2:return None
    base=float(np.median(v[max(0,l-round(10/dt)):l]));steady=float(np.median(v[r-round(10/dt):r]));A=float(np.median(i[l:r]))
    peaks,_=find_peaks(v[l:r],height=0,prominence=25,distance=round(1/dt))
    peaks+=l
    ap=[]
    for p in peaks:
        lo=max(l,p-round(4/dt));hi=min(r,p+round(6/dt))
        dv=np.diff(v[lo:p+1])/dt
        d=np.flatnonzero(dv>=20)
        if not len(d):continue
        # Last contiguous run of threshold crossings before peak is noisier; use
        # last crossing into derivative >=20 before maximum derivative.
        j=int(np.argmax(dv));above=dv>=20
        while j>0 and above[j-1]:j-=1
        onset=lo+j;amplitude=float(v[p]-v[onset]);half=v[onset]+amplitude/2
        u=np.flatnonzero(v[onset:p+1]>=half);down=np.flatnonzero(v[p:hi]<=half)
        ap.append(dict(threshold=float(v[onset]),peak=float(v[p]),amplitude=amplitude,half_width=float((p+down[0]-onset-u[0])*dt) if len(u) and len(down) else None,upstroke=float(dv.max())))
    tau=None
    if A<0:
        cross=np.flatnonzero(v[l:r]<=base+.6321205588*(steady-base))
        tau=float(cross[0]*dt) if len(cross) else None
    isi=np.diff(peaks)*dt
    return dict(amp_pA=A,duration_ms=duration,baseline_mv=base,steady_mv=steady,resistance_MOhm=1000*(steady-base)/A if A<0 else None,tau_ms=tau,count=len(peaks),latency_ms=float((peaks[0]-l)*dt) if len(peaks) else None,adapt=float(np.mean(np.diff(isi)/(isi[1:]+isi[:-1]))) if len(isi)>1 else None,ap=ap,raw_peak_indices=peaks.tolist(),onset=l,offset=r,recovery_mv=float(np.median(v[-max(1,round(5/dt)):])))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('data',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args()
    import h5py
    selection=json.loads((args.data/'selection.json').read_text());out=[]
    rest=rest_state('lif',.025)
    for a in selection['assets']:
        p=args.data/Path(a['path']).name
        if not p.exists() or p.stat().st_size!=a['size']:continue
        with h5py.File(p) as f:age=f['general/subject/age'][()].decode()
        rows=[]
        for idx,v,i,rate,units in load_sweeps(p):
            row=measure(v,i,rate)
            if row is None:continue
            y,inp,sp=run('lif',.025,[(800,row['amp_pA']),(200,0)],rest) if abs(row['amp_pA'])<=2000 else (None,None,None)
            if y is not None:row['lif_count']=int(np.sum(sp<800));row['lif_first_ms']=float(sp[0]) if len(sp) else None
            row.update(sweep=idx,rate_hz=rate,units=units);rows.append(row)
        out.append(dict(asset_id=a['asset_id'],path=a['path'],sha256=hashlib.sha256(p.read_bytes()).hexdigest(),age=age,rows=sorted(rows,key=lambda r:r['amp_pA'])))
    args.output.write_text(json.dumps(dict(selection=selection,files=out,h5py_version=h5py.__version__,note='Raw-volts inference explicit; not validated NWB unit metadata; diagnostic only'),indent=2,allow_nan=False),encoding='utf8')
    for f in out:
        print(f['path'],f['age'],len(f['rows']),[(round(r['amp_pA']),r['count'],r.get('lif_count')) for r in f['rows']],flush=True)
if __name__=='__main__':main()
