"""DS-B001 default single-cell audit; physical and model current units remain separate."""
from pathlib import Path
import json, platform,time,hashlib,subprocess
import numpy as np
from .neuron import Cell,SPECS,hh_currents
ROOT=Path(__file__).resolve().parents[1]
KIND=('lif','izh_rs','izh_ib','hh')
AMP={'lif':list(range(-100,501,20)),'izh_rs':list(range(21)),'izh_ib':list(range(21)),'hh':list(range(21))}
PULSE={'lif':list(range(200,1001,100)),'izh_rs':list(range(5,41,5)),'izh_ib':list(range(5,41,5)),'hh':list(range(5,51,5))}
def run(kind,dt,segments,rest):
    n=Cell(kind,dt=dt);n.y=tuple(rest);states=[n.y];spikes=[];inputs=[0.]
    for duration,amp in segments:
        for _ in range(round(duration/dt)):
            v=n.step(amp);states.append(n.y);inputs.append(amp);spikes.extend(v['spikes_ms'])
    return np.array(states),np.array(inputs),np.array(spikes)
def rest_state(kind,dt):
    n=Cell(kind,dt=dt)
    for _ in range(round(500/dt)):n.step(0)
    return n.y
def ap_stats(y,sp,dt):
    if len(sp)==0:return None
    k=round(sp[0]/dt);lo=max(0,k-round(5/dt));hi=min(len(y),k+round(10/dt))
    trace=y[lo:hi,0];dv=np.diff(trace)/dt
    peak=int(np.argmax(trace))
    onset_candidates=np.flatnonzero(dv[:peak]>=20.)
    if not len(onset_candidates):return None
    onset=int(onset_candidates[0]);amp=float(trace[peak]-trace[onset]);half=trace[onset]+amp/2
    up=np.flatnonzero(trace[:peak+1]>=half);down=np.flatnonzero(trace[peak:]<=half)
    width=float((peak+down[0]-up[0])*dt) if len(up) and len(down) else None
    return dict(threshold=float(trace[onset]),peak=float(trace[peak]),amplitude=amp,half_width_ms=width,max_dvdt=float(dv[:peak].max()),min_dvdt=float(dv[peak:].min()))
def main():
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    out=ROOT/'.official-runs'/('DS-B001-'+sha[:12]);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();rows=[]
    for k in KIND:
      for dt in (SPECS[k].dt,SPECS[k].dt/2):
        rest=rest_state(k,dt);v0=float(rest[0]);sweeps=[];pulse_rows=[];fail=[]
        def measure(name,seg):
          try:
            y,inp,sp=run(k,dt,seg,rest);np.savez_compressed(out/(name+'.npz'),state=y,current=inp,spikes_ms=sp,dt_ms=dt)
            return y,sp
          except (ArithmeticError,ValueError,OverflowError) as e:
            fail.append(dict(name=name,error=str(e)));return None,None
        prefix=k+'-'+str(dt)
        for amp in AMP[k]:
            y,sp=measure(prefix+'-step-'+str(amp),[(800,amp),(200,0)])
            if y is None:continue
            s=sp[sp<800];isi=np.diff(s)
            adapt=float(np.mean(np.diff(isi)/(isi[1:]+isi[:-1]))) if len(isi)>1 else None
            sweeps.append(dict(amp=amp,count=len(s),latency=float(s[0]) if len(s) else None,adapt=adapt,rest=v0,final_voltage=float(y[-1,0]),recovery_error=float(y[-1,0]-v0),ap=ap_stats(y,s,dt) if k=='hh' else None))
        passive_amp=-100 if k=='lif' else -1
        y,sp=measure(prefix+'-passive',[(800,passive_amp),(200,0)])
        passive=None
        if y is not None:
            steady=float(y[round(790/dt):round(800/dt),0].mean());delta=steady-v0;cross=np.flatnonzero(y[:round(800/dt),0]<=v0+.6321205588*delta)
            passive=dict(amp=passive_amp,steady=steady,delta_mv=delta,tau_ms=float(cross[0]*dt) if len(cross) else None,resistance_MOhm=1000*delta/passive_amp if k=='lif' else None)
        single=None
        for amp in PULSE[k]:
          y,sp=measure(prefix+'-pulse-'+str(amp),[(5,amp),(100,0)])
          if y is None:continue
          if len(sp)==1:single=amp;break
        if single is not None:
          for gap in (1,2,5,10,20,50,100):
            for factor in (1,2):
              a2=single*factor
              if a2> (2000 if k=='lif' else 40 if k.startswith('izh') else 50):continue
              y,sp=measure(prefix+f'-pair-{gap}-{factor}',[(5,single),(gap,0),(5,a2),(100,0)])
              if y is not None:pulse_rows.append(dict(gap=gap,factor=factor,spikes=sp.tolist(),after_second=int(np.sum(sp>=5+gap))))
        ionic=None
        if k=='hh':
            currents=hh_currents(rest,SPECS[k].params);ionic=dict(rest_currents=currents,net=sum(currents),gates=rest[1:])
        rows.append(dict(model=k,unit=SPECS[k].current_unit,params=SPECS[k].params,dt=dt,rest=rest,sweeps=sweeps,passive=passive,paired_pulse=pulse_rows,single_pulse_amp=single,ionic=ionic,failures=fail))
        print(k,dt,len(sweeps),len(fail),'rest',v0,flush=True)
    result=dict(commit=sha,protocol_sha256=hashlib.sha256((ROOT/'experiments/DS-B001-PROTOCOL.md').read_bytes()).hexdigest(),wall_s=time.perf_counter()-start,python=platform.python_version(),numpy=np.__version__,rows=rows)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    (out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.glob('*.npz'))),encoding='utf8')
if __name__=='__main__':main()
