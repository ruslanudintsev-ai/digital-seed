"""Counterfactual probe only; no saved state enters learning."""
from pathlib import Path
import json, numpy as np
from .context_stability import Stable
from .context_sequence import choose
ROOT=Path(__file__).resolve().parents[1]

def probe(raw,ws,ts):
    dt=raw['dt']
    stage={s['experience']:s for s in raw['stages']}
    w,t=stage[ws],stage[ts]
    n=Stable(raw['seed'],'threshold')
    n.wi=np.array(w['wi'],np.float32);n.wo=np.array(w['wo'],np.float32);n.theta=np.array(t['theta'],np.float32)
    ports=np.unique([z[2] for z in raw['patterns']]);results=[]
    for row in stage[512]['raw']:
        if row['kind']!='both':continue
        gap=row['gap'];s=n.run([(0,row['a']),(gap,row['b'])],dt)
        lo=gap+15;hi=2*gap+30;pred=choose(s,ports,dt,lo,hi)
        early=bool(s[:round(lo/dt),ports].any())
        active=[int(i) for i in np.flatnonzero(s[round(lo/dt):round(hi/dt),ports].sum(axis=0))]
        results.append(dict(a=row['a'],b=row['b'],c=row['c'],gap=gap,pred=int(pred),early=early,hidden=np.flatnonzero(s[:round(lo/dt),12:].sum(axis=0)).tolist(),active=active))
    return results

def main():
    path=next((ROOT/'.official-runs').glob('DS-E009-F-*'))
    manifest=json.loads((path/'results.json').read_text());rows=[]
    for item in manifest['rows']:
        raw=json.loads((path/(item['name']+'.json')).read_text());stages={s['experience']:s for s in raw['stages']}
        assert np.array_equal(stages[512]['wi'],stages[2048]['wi'])
        probes={f'{w}-{t}':probe(raw,w,t) for w in (512,2048) for t in (512,2048)}
        for k in (512,2048):
            assert sum(r['pred']==r['c'] and not r['early'] for r in probes[f'{k}-{k}'])==stages[k]['metrics']['both']['correct']
        rows.append(dict(seed=raw['seed'],mode=raw['mode'],dt=raw['dt'],probes=probes,weight_drift=float(np.linalg.norm(np.array(stages[512]['wo'])-np.array(stages[2048]['wo']))),threshold_drift=float(np.linalg.norm(np.array(stages[512]['theta'])-np.array(stages[2048]['theta'])))))
    out=ROOT/'experiments/DS-E009-G';out.mkdir(exist_ok=True)
    (out/'diagnostic.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    for dt in (1.,.5):
        for mode in dict.fromkeys(r['mode'] for r in rows):
            rr=[r for r in rows if r['dt']==dt and r['mode']==mode]
            print(dt,mode, {key:sum(x['pred']==x['c'] and not x['early'] for r in rr for x in r['probes'][key]) for key in rr[0]['probes']})
if __name__=='__main__':main()

