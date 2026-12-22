"""DS-E003-B: frozen inhibition grid and descriptive rhythm metrics."""
import hashlib,itertools,json,platform,subprocess,time
from pathlib import Path
import numpy as np
from .synapse import Network,Edge
ROOT=Path(__file__).resolve().parents[1]

def rhythms(spikes):
    late=[np.array([t for t in s if 600<=t<1000]) for s in spikes];cv=[];pairs=[]
    for s in late:
        isi=np.diff(s);cv.append(float(np.std(isi)/np.mean(isi)) if len(isi)>=3 else None)
    for i,j in itertools.permutations(range(6),2):
        if len(late[i]) and len(late[j]):pairs.append(float(np.mean(np.min(abs(late[i][:,None]-late[j][None,:]),axis=1)<=2)))
    return {'late_counts':[len(s) for s in late],'rate_hz':[len(s)/.4 for s in late],'isi_cv':cv,'coincidence_fraction':float(np.mean(pairs)) if pairs else None,'pairs_defined':len(pairs)}

def run():
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    o=ROOT/'.official-runs'/('DS-E003-B-'+sha[:12]);o.mkdir(parents=True,exist_ok=False);tr=o/'traces';tr.mkdir();rows=[];groups=[];t0=time.perf_counter()
    for d,w,silent in itertools.product((5,10),(0,-50,-100,-200,-300),(False,True)):
        pair=[]
        for dt in (.025,.0125):
            edges=[Edge(i,(i+1)%6,500,d,20) for i in range(6)]+([Edge(i,(i+2)%6,w,d,10) for i in range(6)] if w else [])
            net=Network(6,edges,dt,recurrent=True);name=f'd{d}-i{w}-silent{int(silent)}-dt{dt}';err=None
            try:net.run(12,[0]*6 if silent else [400,0,0,0,0,0]).run(988,[0]*6)
            except (ArithmeticError,ValueError,OverflowError) as e:err=str(e)
            t=np.array([r['t_ms'] for r in net.rows]);np.savez_compressed(tr/(name+'.npz'),t_ms=t,voltage_mv=np.array([r['voltage_mv'] for r in net.rows]),synapse_pa=np.array([r['synapse_pa'] for r in net.rows]),external_pa=np.array(net.inputs[:len(t)-1]),attempted_external_pa=np.array(net.inputs[len(t)-1:]))
            m={'name':name,'delay':d,'inhibitory_weight':w,'silent':silent,'dt':dt,'status':'OK' if err is None else 'STOPPED','error':err,'elapsed_ms':net.time,'spikes_ms':net.spikes,'events':net.events,'pending':net.pending,'metrics':rhythms(net.spikes) if not err else None};rows.append(m);pair.append(m)
        a,b=pair;diff=max((abs(x-y) for l,r in zip(a['spikes_ms'],b['spikes_ms']) for x,y in zip(l,r)),default=0.);ok=a['status']==b['status']=='OK' and all(len(x)==len(y) for x,y in zip(a['spikes_ms'],b['spikes_ms'])) and diff<=.2 and a['metrics']['late_counts']==b['metrics']['late_counts']
        groups.append({'delay':d,'inhibitory_weight':w,'silent':silent,'converged':ok,'max_spike_delta_ms':diff,'fine':b['name'],'metrics':b['metrics'],'fine_status':b['status']})
    counts={str(d):sum(g['converged'] and min(g['metrics']['late_counts'])>=3 for g in groups if not g['silent'] and g['delay']==d and g['inhibitory_weight']!=0) for d in (5,10)}
    h=all(v>=1 for v in counts.values()) and all(g['converged'] and not any(g['metrics']['late_counts']) for g in groups if g['silent'])
    result={'commit':sha,'protocol_sha256':hashlib.sha256((ROOT/'experiments/DS-E003-B-PROTOCOL.md').read_bytes()).hexdigest(),'python':platform.python_version(),'numpy':np.__version__,'wall_s':time.perf_counter()-t0,'h_b':h,'success_counts':counts,'stops':sum(r['status']!='OK' for r in rows),'groups':groups,'runs':rows,'energy':'NOT MEASURED'}
    (o/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8');(o/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  traces/{p.name}\n' for p in sorted(tr.glob('*.npz'))),encoding='utf8');print(o,{k:result[k] for k in ('h_b','success_counts','stops','wall_s')},flush=True)
if __name__=='__main__':run()
