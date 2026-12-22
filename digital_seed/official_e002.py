"""Registered DS-E002, deterministic CPU-only, no GUI state."""
import json, math, hashlib, itertools, subprocess, sys, time, platform
from pathlib import Path
import numpy as np
from .synapse import Network, Edge

ROOT=Path(__file__).resolve().parents[1]
DT=(.1,.05,.025,.0125); WEIGHTS=(0,50,-50,100,-100,200,-200); DELAYS=(2,5,10); TAUS=(2,5,10)

def run():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    out=ROOT/'.official-runs'/('DS-E002-'+commit[:12]);out.mkdir(parents=True,exist_ok=False);raw=out/'traces';raw.mkdir()
    start=time.perf_counter();allruns=[];groups=[];fail=[]
    def record(name,edges,dt,segments,n=2):
        net=Network(n,edges,dt);t=time.perf_counter();err=None
        try:
            for duration,current in segments:net.run(duration,current)
        except (ValueError,ArithmeticError,OverflowError) as e:err=str(e)
        row=net.snapshot();tms=np.array([r['t_ms'] for r in net.rows]);v=np.array([r['voltage_mv'] for r in net.rows]);curr=np.array([r['synapse_pa'] for r in net.rows]);
        np.savez_compressed(raw/(name+'.npz'),t_ms=tms,voltage_mv=v,synapse_pa=curr,external_pa=np.array(net.inputs))
        m={'name':name,'dt':dt,'edges':row['edges'],'segments':segments,'spikes_ms':net.spikes,'events':net.events,'pending':net.pending,'status':'OK' if err is None else 'FAILED','error':err,'wall_s':time.perf_counter()-t,'v_min':v.min(axis=0).tolist(),'v_max':v.max(axis=0).tolist()};allruns.append(m)
        if err:fail.append(m)
        return m,tms,v,curr
    for w,d,tau in itertools.product(WEIGHTS,DELAYS,TAUS):
        runset=[]
        for dt in DT:
            m,t,v,g=record(f'single-w{w}-d{d}-tau{tau}-dt{dt}',[Edge(0,1,w,d,tau)],dt,[(12,[400,0]),(88,[0,0])]);runset.append((m,t,v,g))
            ev=m['events'];a=ev[0]['arrival_ms'] if ev else math.inf
            good=m['status']=='OK' and len(m['spikes_ms'][0])==1 and len(ev)==int(w!=0) and np.all(abs(v[t<a-1e-9,1]+65)<1e-8)
            if w:good=good and abs(ev[0]['delivered_ms']-m['spikes_ms'][0][0]-d)<=1e-8 and (np.max(v[:,1]+65)>=.1 if w>0 else np.min(v[:,1]+65)<=-.1)
            else:good=good and np.all(abs(v[:,1]+65)<1e-8)
            m['h1_pass']=bool(good)
            if not good:fail.append({'kind':'H1','name':m['name']})
        m,t,v,g=runset[-1];coarse,tc,vc,_=runset[-2];sub=not m['spikes_ms'][1] and not coarse['spikes_ms'][1]
        if sub:
            x=np.maximum(t-(m['events'][0]['arrival_ms'] if m['events'] else 1e9),0);exact=.1*w*tau/(tau-20)*(np.exp(-x/tau)-np.exp(-x/20));analytic=float(np.max(abs(v[:,1]+65-exact)))
            convergence=float(np.max(abs(vc[:,1]-np.interp(tc,t,v[:,1]))));pass_h2=analytic<=.01 and convergence<=.05
        else:
            a,b=m['spikes_ms'][1],coarse['spikes_ms'][1];analytic=None;convergence=max((abs(x-y) for x,y in zip(a,b)),default=0.);pass_h2=len(a)==len(b) and convergence<=.1
        groups.append({'w':w,'delay':d,'tau':tau,'h1':all(x[0]['h1_pass'] for x in runset),'h2':bool(pass_h2),'analytic_max_mv':analytic,'fine_difference':convergence,'subthreshold':sub})
        if not pass_h2:fail.append({'kind':'H2','w':w,'delay':d,'tau':tau})
    conv=[]
    for label,edges in [('one',[Edge(0,2,100)]),('two',[Edge(0,2,100),Edge(1,2,100)]),('mixed',[Edge(0,2,100),Edge(1,2,-100)])]:conv.append(record(label,edges,DT[-1],[(12,[400,400,0]),(88,[0,0,0])],3))
    a,b,c=conv;sumerr=float(np.max(abs((b[2][:,2]+65)-2*(a[2][:,2]+65))));cancelerr=float(np.max(abs(c[2][:,2]+65)));h3=not any(m[0]['spikes_ms'][2] for m in conv) and sumerr<=.01 and cancelerr<=.01
    bg={}
    for w in (0,100,-100):
        m,*_=record(f'background-{w}',[Edge(0,1,w)],DT[-1],[(100,[400,190])]);bg[str(w)]=len(m['spikes_ms'][1])
    h4=bg['100']>=bg['0']+1 and bg['-100']<=bg['0']-1
    result={'commit':commit,'protocol_sha256':hashlib.sha256((ROOT/'experiments/DS-E002-PROTOCOL.md').read_bytes()).hexdigest(),'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'energy':'NOT MEASURED','wall_s':time.perf_counter()-start,'h1':all(g['h1'] for g in groups),'h2':all(g['h2'] for g in groups),'h3':bool(h3),'h4':bool(h4),'summation_max_error_mv':sumerr,'cancellation_max_error_mv':cancelerr,'background_counts':bg,'groups':groups,'runs':allruns,'failures':fail}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');(out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  traces/{p.name}\n' for p in sorted(raw.glob('*.npz'))),encoding='utf8')
    print(out,{k:result[k] for k in ('h1','h2','h3','h4','background_counts','wall_s')},'failures',len(fail),flush=True)

if __name__=='__main__':run()
