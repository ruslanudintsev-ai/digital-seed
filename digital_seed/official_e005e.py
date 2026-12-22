"""Held-out spiking check of local weight competition; not the rate model."""
from . import official_e005 as runner
from .retention_spikes import *
def main():
    runner.SEEDS=SEEDS_E
    runner.DT=(.1,.05)
    runner.MODES=MODES_E
    runner.CYCLES=40
    runner.N=7
    runner.design=design_b
    runner.build=build_e
    runner.exposure=exposure_e
    runner.frozen_probe=probe_b
    runner.score=score_b
    runner.EXPERIMENT='DS-E005-E'
    # Primary stage summary assumes Hebb arm; use separate unique cue metrics.
    def summarize(rows):
        import itertools
        groups=[];data=[]
        for seed,mode in itertools.product(SEEDS_E,MODES_E):
            a,b=[r for r in rows if r['seed']==seed and r['mode']==mode]
            diff=max((max(abs(x-y) for x,y in zip(p['weights'],q['weights'])) for p,q in zip(a['checkpoints'],b['checkpoints'])),default=None)
            ok=a['status']==b['status']=='OK' and diff is not None and diff<=2 and all(runner.signature(p)==runner.signature(q) for p,q in zip(a['checkpoints'],b['checkpoints']))
            groups.append(dict(seed=seed,mode=mode,converged=ok,max_weight_delta=diff))
        for r in rows:
            cp=[]
            for p in r['checkpoints']:
                k=p['label'];seen=() if k=='initial' else ('A',) if k=='A' else ('A','B') if k in ('B','rest') else ('A','B','C')
                hit={}
                ambiguities=[]
                for pattern in seen:
                    items=[]
                    for key,v in p['probes'].items():
                        if v['pattern']!=pattern or key.endswith('full'):continue
                        matches=[q for q in seen if set(v['cue'])<=set(r['patterns'][q])]
                        if len(matches)>1:
                            ambiguities.append(dict(cue=v['cue'],target=pattern,active=v['active'],valid=any(set(v['active'])==set(r['patterns'][q]) for q in matches)))
                        else:items.append(v['exact'])
                    hit[pattern]=[sum(items),len(items)]
                cp.append(dict(label=k,unique=hit,ambiguous=ambiguities))
            data.append(dict(seed=r['seed'],mode=r['mode'],dt=r['dt'],status=r['status'],checkpoints=cp))
        protected=[r for r in data if r['mode']=='protected'];base=[r for r in data if r['mode']=='baseline']
        valid=all(g['converged'] for g in groups)
        old=lambda r:sum(r['checkpoints'][-1]['unique'][k][0] for k in ('A','B'))
        new=lambda r:r['checkpoints'][-1]['unique']['C'][0]
        h1=valid and all(old(x)>=old(y)+1 for x,y in zip(protected,base))
        h2=valid and all(new(x)==2 and old(x)==5 for x in protected)
        return {'groups':groups,'unique_results':data,'hypotheses':{'H1':'SUPPORTED' if h1 else 'NOT SUPPORTED' if valid else 'INCONCLUSIVE','H2':'SUPPORTED' if h2 else 'NOT SUPPORTED' if valid else 'INCONCLUSIVE'}}
    runner.summary=summarize
    runner.main()
if __name__=='__main__':main()
