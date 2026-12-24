"""Sequential context cohorts, same neural learning rule as E009-H."""
import numpy as np
from .context_selectivity import Selective,P,H
from .context_sequence import choose
from .context_coverage import GAPS
SEEDS=tuple(range(20270691,20270703))
MODES=('baseline','ltd','competition','ltd_competition','shuffled','repeat')

def patterns(seed):
    rng=np.random.default_rng(seed);p=rng.permutation(P);a=p[:4];b=p[4:8];o=p[8:10]
    cohorts=[]
    for aa,bb in (((0,1),(0,1)),((0,1),(2,3)),((2,3),(0,1))):
        flip=int(rng.integers(2))
        cohorts.append([(int(a[i]),int(b[j]),int(o[(ii^jj)^flip])) for ii,i in enumerate(aa) for jj,j in enumerate(bb)])
    return cohorts

def trial(seed,mode,dt):
    rng=np.random.default_rng(seed+20000);g=patterns(seed)
    n=Selective(seed,'ltd_competition' if mode in ('shuffled','repeat') else mode)
    ports=np.unique([z[2] for cohort in g for z in cohort]);stages=[];history=[]
    def eval_at(stage):
        rows=[]
        for cid,cohort in enumerate(g):
            for gap in GAPS:
                for a,b,c in cohort:
                    for kind,seq in [('both',[(0,a),(gap,b)]),('first',[(0,a)]),('middle',[(gap,b)])]:
                        s=n.run(seq,dt);lo=gap+15;hi=2*gap+30;pr=choose(s,ports,dt,lo,hi);early=bool(s[:round(lo/dt),ports].any())
                        rows.append(dict(cohort=cid,kind=kind,a=a,b=b,c=c,gap=gap,pred=int(pr),early=early,active=int(np.count_nonzero(s[round(lo/dt):round(hi/dt),ports].sum(axis=0))),hidden=np.flatnonzero(s[:round(lo/dt),P:].sum(axis=0)).tolist(),spikes=np.argwhere(s).tolist()))
        per=[]
        correct=lambda r:r['pred']==r['c'] and not r['early']
        for cid,cohort in enumerate(g):
            rr=[r for r in rows if r['cohort']==cid and r['kind']=='both']
            full=sum(all(correct(r) for r in rr if r['a']==a and r['b']==b) for a,b,c in cohort)
            hidden=set(i for r in rr if correct(r) for i in r['hidden'])
            per.append(dict(correct=sum(map(correct,rr)),total=len(rr),full=full,hidden=sorted(hidden),ambiguous=sum(r['active']>1 for r in rr),silent=sum(r['active']==0 for r in rr),wrong=sum(r['pred']!=-1 and r['pred']!=r['c'] and not r['early'] for r in rr)))
        union=set().union(*(set(v['hidden']) for v in per));reuse=set(i for i in union if sum(i in c['hidden'] for c in per)>1)
        stages.append(dict(stage=stage,per=per,raw=rows,reuse=len(reuse),shared=sorted(reuse),used=len(union),single=sum(r['pred']!=-1 for r in rows if r['kind']!='both'),wo=n.wo.tolist(),theta=n.theta.tolist(),weak=int(np.sum(n.wo<.05))))
    eval_at(0)
    for k in range(3):
        c=g[0] if mode=='repeat' else g[k]
        seq=[v for v in c for _ in range(128)];rng.shuffle(seq);outcomes=np.array([v[2] for v in seq]);rng.shuffle(outcomes)
        for i,(a,b,z) in enumerate(seq):
            if mode=='shuffled':z=int(outcomes[i])
            gap=float(rng.choice((35,40,45)));s=n.run([(0,a),(gap,b),(gap*2,z)],dt,True)
            history.append(dict(stage=k,a=a,b=b,c=z,gap=gap,spikes=np.argwhere(s).tolist()))
        eval_at(k+1)
    return dict(seed=seed,mode=mode,dt=dt,patterns=g,stages=stages,training=history)
