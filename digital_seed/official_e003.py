"""Fixed recurrent rings, locked DS-E003. No adaptation of weights."""
import hashlib,itertools,json,platform,subprocess,time
from pathlib import Path
import numpy as np
from .synapse import Network,Edge
ROOT=Path(__file__).resolve().parents[1]
DT=(.05,.025,.0125)

def run():
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    o=ROOT/'.official-runs'/('DS-E003-'+sha[:12]);o.mkdir(parents=True,exist_ok=False);tr=o/'traces';tr.mkdir();start=time.perf_counter();runs=[];groups=[]
    def record(n,w,d,mode,dt):
        edges=[Edge(i,i+1,w,d,20) for i in range(n-1)]
        if mode!='open':edges.append(Edge(n-1,0,-w if mode=='inhibitory' else w,d,20))
        net=Network(n,edges,dt,recurrent=True);name=f'n{n}-w{w}-d{d}-{mode}-dt{dt}';err=None;t0=time.perf_counter()
        try:net.run(12,[0]*n if mode=='silent' else [400]+[0]*(n-1)).run(588,[0]*n)
        except (ValueError,ArithmeticError,OverflowError) as e:err=str(e)
        t=np.array([r['t_ms'] for r in net.rows]);v=np.array([r['voltage_mv'] for r in net.rows]);g=np.array([r['synapse_pa'] for r in net.rows]);np.savez_compressed(tr/(name+'.npz'),t_ms=t,voltage_mv=v,synapse_pa=g,external_pa=np.array(net.inputs[:len(t)-1]),attempted_external_pa=np.array(net.inputs[len(t)-1:]))
        late=[sum(500<=s<600 for s in sp) for sp in net.spikes];causal=all(abs(e['delivered_ms']-e['sent_ms']-d)<=1e-8 for e in net.events)
        row={'name':name,'n':n,'w':w,'delay':d,'mode':mode,'dt':dt,'status':'OK' if err is None else 'STOPPED','error':err,'elapsed_ms':net.time,'spikes_ms':net.spikes,'events':net.events,'pending':net.pending,'late_counts':late,'causal':causal,'wall_s':time.perf_counter()-t0,'final_state':net.sample()};runs.append(row);return row
    cases=list(itertools.product((3,6),(100,300,500),(2,5,10),('closed','open','inhibitory')))+[(n,500,d,'silent') for n,d in itertools.product((3,6),(2,5,10))]
    for n,w,d,mode in cases:
        rows=[record(n,w,d,mode,dt) for dt in DT];a,b=rows[-2:];equal=all(len(x)==len(y) for x,y in zip(a['spikes_ms'],b['spikes_ms']));dif=max((abs(x-y) for l,r in zip(a['spikes_ms'],b['spikes_ms']) for x,y in zip(l,r)),default=0.);valid=a['status']==b['status']=='OK' and equal and dif<=.2 and a['late_counts']==b['late_counts'] and all(r['causal'] for r in rows)
        groups.append({'n':n,'w':w,'delay':d,'mode':mode,'converged':valid,'max_spike_delta_ms':dif,'counts_equal':equal,'fine':b['name'],'fine_late':b['late_counts'],'fine_status':b['status'],'fine_elapsed_ms':b['elapsed_ms']})
    def selected(pred):return [g for g in groups if pred(g)]
    h1cases=selected(lambda g:g['mode'] in ('silent','open') or (g['w']==100 and g['mode']=='closed'))
    h1=all(g['converged'] and not any(g['fine_late']) for g in h1cases)
    h2cases=selected(lambda g:g['mode']=='closed' and g['w']==500);h2counts={str(n):sum(g['converged'] and all(g['fine_late']) for g in h2cases if g['n']==n) for n in (3,6)}
    h2=all(v>=2 for v in h2counts.values()) and all(g['converged'] and not any(g['fine_late']) for g in groups if g['mode']=='open' and g['w']==500)
    h3cases=selected(lambda g:g['mode']=='inhibitory' and g['w']==500);h3=all(g['converged'] and not any(g['fine_late']) for g in h3cases)
    result={'commit':sha,'protocol_sha256':hashlib.sha256((ROOT/'experiments/DS-E003-PROTOCOL.md').read_bytes()).hexdigest(),'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(),'wall_s':time.perf_counter()-start,'h1':h1,'h2':h2,'h2_counts':h2counts,'h3':h3,'groups':groups,'runs':runs,'stops':sum(r['status']!='OK' for r in runs),'converged':sum(g['converged'] for g in groups),'energy':'NOT MEASURED'}
    (o/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8');(o/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  traces/{p.name}\n' for p in sorted(tr.glob('*.npz'))),encoding='utf8');print(o,{k:result[k] for k in ('h1','h2','h2_counts','h3','stops','converged','wall_s')},flush=True)
if __name__=='__main__':run()
