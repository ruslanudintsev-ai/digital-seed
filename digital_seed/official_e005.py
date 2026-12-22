"""Official, fail-closed DS-E005 runner; raw trajectories stay local."""
import hashlib,json,platform,subprocess,time
from pathlib import Path
import numpy as np
from .memory import *

ROOT=Path(__file__).resolve().parents[1]
EXPERIMENT='DS-E005'

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(net,path,step=1):
    rows=net.rows[::step]
    if rows[-1] is not net.rows[-1]:rows.append(net.rows[-1])
    np.savez_compressed(path,t_ms=[r['t_ms'] for r in rows],
        voltage_mv=[r['voltage_mv'] for r in rows],synapse_pa=[r['synapse_pa'] for r in rows],
        weight_pa=[r.get('weight_pa',weights(net)) for r in rows])
def checkpoints(net,patterns,path,label):
    info={'label':label,'weights':weights(net),'probes':{}}
    cues=[(p,tuple(i for i in nodes if i!=omit),nodes,f'{p}-{omit}') for p,nodes in patterns.items() for omit in nodes]
    cues += [(p,nodes,nodes,f'{p}-full') for p,nodes in patterns.items()]
    cues += [('zero',(),(),'zero')]
    for p,cue,target,key in cues:
        probe=frozen_probe(net,cue)
        save(probe,path/f'{label}-{key}.npz')
        info['probes'][key]={**score(probe,target,cue),'target':list(target),'cue':list(cue),'pattern':p}
    return info

def condition(seed,mode,dt,out):
    patterns,edges=design(seed);net=build(seed,mode,dt)
    path=out/f'{seed}-{mode}-{dt}';path.mkdir()
    records=[];status='OK';error=None
    phases=[('A',patterns['A']),('B',patterns['B']),('rest',()),('C',patterns['C'])]
    def train_chunk(label,index,pattern):
        if pattern:exposure(net,pattern,mode=='sequential')
        else:net.run(100,[0.]*N)
        save(net,path/f'train-{label}-{index:02}.npz',round(1/dt))
        net.rows=[net.sample()];net.inputs.clear()
    try:
        records.append(checkpoints(net,patterns,path,'initial'))
        for label,pattern in phases:
            for i in range(CYCLES if pattern else 10):train_chunk(label,i,pattern)
            records.append(checkpoints(net,patterns,path,label))
    except (ValueError,ArithmeticError,OverflowError) as e:
        status='STOPPED';error=str(e)
        save(net,path/'partial.npz',round(1/dt))
    detail={'seed':seed,'mode':mode,'dt':dt,'status':status,'error':error,
            'patterns':patterns,'edges':[e.__dict__ for e in edges],
            'checkpoints':records,'training_spikes':net.spikes,'training_deliveries':net.events,
            'updates':[r.log if r is not None else [] for r in net.rules],'scaling':getattr(net,'scaling',[]),'end_ms':net.time}
    (path/'detail.json').write_text(json.dumps(detail,allow_nan=False),encoding='utf8')
    return {k:v for k,v in detail.items() if k not in ('training_spikes','training_deliveries','updates','scaling','edges')}

def hits(r,stage,p):
    check=next(x for x in r['checkpoints'] if x['label']==stage)
    return sum(v['exact'] for k,v in check['probes'].items() if v['pattern']==p and not k.endswith('full'))
def signature(cp):
    return [(k,v['active'],v['exact']) for k,v in cp['probes'].items()]
def summary(rows):
    groups=[]
    for seed in SEEDS:
        for mode in MODES:
            a,b=[r for r in rows if r['seed']==seed and r['mode']==mode]
            valid=a['status']==b['status']=='OK'
            diff=max((max(abs(x-y) for x,y in zip(p['weights'],q['weights'])) for p,q in zip(a['checkpoints'],b['checkpoints'])),default=None)
            conv=valid and diff<=2 and all(signature(p)==signature(q) for p,q in zip(a['checkpoints'],b['checkpoints']))
            groups.append({'seed':seed,'mode':mode,'converged':conv,'max_weight_delta':diff})
    hebb=[r for r in rows if r['mode']=='hebb']; controls=[r for r in rows if r['mode'] in ('fixed','sequential')]
    def assess(required,predicate):
        if not all(r['status']=='OK' for r in required) or not all(g['converged'] for g in groups if g['mode'] in {r['mode'] for r in required}):return 'INCONCLUSIVE'
        return 'SUPPORTED' if predicate() else 'NOT SUPPORTED'
    h1=assess(hebb+controls,lambda:all(hits(r,'initial','A')<=1 and hits(r,'A','A')==3 for r in hebb) and all(hits(r,'A','A')<=1 for r in controls))
    h2=assess(hebb,lambda:all(hits(r,'B','A')>=2 and hits(r,'B','B')>=2 and r['checkpoints'][2]['probes']['zero']['exact'] for r in hebb))
    h3=assess(hebb,lambda:all(max(abs(a-b) for a,b in zip(r['checkpoints'][2]['weights'],r['checkpoints'][3]['weights']))<=1e-8 and signature(r['checkpoints'][2])==signature(r['checkpoints'][3]) for r in hebb))
    h4=assess(hebb,lambda:all(any(r['checkpoints'][3]['probes'][k]['exact'] and not v['exact'] for k,v in r['checkpoints'][4]['probes'].items() if v['pattern'] in ('A','B') and not k.endswith('full')) for r in hebb))
    return {'groups':groups,'hypotheses':{'H1':h1,'H2':h2,'H3':h3,'H4':h4}}

def main():
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    out=ROOT/'.official-runs'/(EXPERIMENT+'-'+sha[:12]);out.mkdir(parents=True,exist_ok=False)
    t=time.perf_counter();rows=[]
    for seed in SEEDS:
        for mode in MODES:
            for dt in DT:
                r=condition(seed,mode,dt,out);rows.append(r)
                print(seed,mode,dt,r['status'],[(p['label'],sum(v['exact'] for k,v in p['probes'].items() if not k.endswith('full'))) for p in r['checkpoints']],flush=True)
    result={'commit':sha,'protocol_sha256':digest(ROOT/('experiments/'+EXPERIMENT+'-PROTOCOL.md')),'python':platform.python_version(),'numpy':np.__version__,'wall_s':time.perf_counter()-t,'energy':'NOT MEASURED','runs':rows,**summary(rows)}
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    (out/'RAW-SHA256.txt').write_text(''.join(f'{digest(p)}  {p.relative_to(out).as_posix()}\n' for p in sorted(out.rglob('*')) if p.is_file() and p.name!='RAW-SHA256.txt'),encoding='utf8')
    print(out,result['hypotheses'],result['wall_s'],flush=True)
if __name__=='__main__':main()
