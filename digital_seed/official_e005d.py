"""Run the registered screen; cloud replication of Windows local run."""
import hashlib,json,platform,subprocess,time
from pathlib import Path
from .retention import *
ROOT=Path(__file__).resolve().parents[1]
def aggregate(r):
    stages=[]
    for s in r['steps']:
        items=s['rest'];a=[x for x in items if not x['ambiguous']];b=[x for x in items if x['ambiguous']]
        stages.append({'unique_correct':sum(x['exact'] for x in a),'unique_total':len(a),'ambig_correct':sum(x['exact'] for x in b),'ambig_valid':sum(x['valid_choice'] for x in b),'ambig_total':len(b),'per_pattern':s['metrics'],'replay_count':s['replay_count']})
    return stages
def main():
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    out=ROOT/'.official-runs'/('DS-E005-D-'+sha[:12]);out.mkdir(parents=True,exist_ok=False)
    t=time.perf_counter();rows=[]
    for seed in SEEDS:
        for mode in MODES:
            r=trial(seed,mode);assert len(r['patterns'])==CAP
            assert all(np.isfinite(v).all() for step in r['steps'] for v in map(np.array,step['state'].values()))
            assert all(np.min(v)>=0 and np.max(v)<=1+1e-12 for step in r['steps'] for k,v in ((k,np.array(step['state'][k])) for k in ('w','slow','encoder','decoder')))
            assert not Network(seed,mode).recall(vector(()))[0].any()
            a=aggregate(r);(out/f'{seed}-{mode}.json').write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf8')
            rows.append({'seed':seed,'mode':mode,'stages':a})
    d=trial(SEEDS[0],'metaplasticity');original=json.loads((out/f'{SEEDS[0]}-metaplasticity.json').read_text())
    deterministic=json.dumps(d,sort_keys=True)==json.dumps(original,sort_keys=True)
    modes={}
    for m in MODES:
        a=[r for r in rows if r['mode']==m]
        mean=lambda k:float(np.mean([x['stages'][k]['unique_correct']/x['stages'][k]['unique_total'] for x in a]))
        modes[m]={'three_mean':mean(2),'six_mean':mean(-1),'all_three':all(x['stages'][2]['unique_correct']==x['stages'][2]['unique_total'] for x in a),'all_six':all(x['stages'][-1]['unique_correct']==x['stages'][-1]['unique_total'] for x in a)}
    h3=[]
    for m in MODES:
        if m in ('baseline','fixed'):continue
        candidate=[x for x in rows if x['mode']==m];b=[x for x in rows if x['mode']=='baseline']
        if modes[m]['six_mean']-modes['baseline']['six_mean']>=.15 and all(x['stages'][2]['per_pattern'][2][0]>=y['stages'][2]['per_pattern'][2][0] for x,y in zip(candidate,b)):h3.append(m)
    results={'commit':sha,'protocol_sha256':hashlib.sha256((ROOT/'experiments/DS-E005-D-PROTOCOL.md').read_bytes()).hexdigest(),'python':platform.python_version(),'numpy':np.__version__,'wall_s':time.perf_counter()-t,'deterministic':deterministic,'hypotheses':{'H1':[m for m,v in modes.items() if v['all_three']],'H2':[m for m,v in modes.items() if v['all_six']],'H3':h3,'H4':deterministic and all(v['unique_correct']==0 for x in rows if x['mode']=='fixed' for v in x['stages'])},'modes':modes,'runs':rows}
    (out/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')
    (out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.glob('*.json'))),encoding='utf8')
    print(out,results['hypotheses'],modes,flush=True)
if __name__=='__main__':main()
