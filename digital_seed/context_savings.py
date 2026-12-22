"""Paired sequential savings study with identical familiar exposure schedule."""
import numpy as np
from .context_capacity import patterns
from .context_selectivity import Selective,P,H
from .context_sequence import choose
from .context_coverage import GAPS
SEEDS=tuple(range(20270731,20270743))
MODES=('familiar','naive','novel','repeat','no_exposure')
CHECKS=(0,16,32,64,128,256,512)

def schedule(seed,cohort,phase):
    rng=np.random.default_rng(seed+phase*100000)
    seq=[v for v in cohort for _ in range(128)];rng.shuffle(seq)
    return [(a,b,c,float(rng.choice((35,40,45)))) for a,b,c in seq]

def trial(seed,mode,dt):
    g=patterns(seed);n=Selective(seed,'competition');ports=np.unique([z[2] for cs in g for z in cs])
    stages=[];training=[]
    def evaluate(phase,k):
        rows=[]
        for cid,cohort in enumerate(g):
            for gap in GAPS:
                for a,b,c in cohort:
                    s=n.run([(0,a),(gap,b)],dt);lo=gap+15;hi=2*gap+30;pr=choose(s,ports,dt,lo,hi);early=bool(s[:round(lo/dt),ports].any())
                    rows.append(dict(cohort=cid,a=a,b=b,c=c,gap=gap,pred=int(pr),early=early,spikes=np.argwhere(s).tolist()))
        per=[sum(r['pred']==r['c'] and not r['early'] for r in rows if r['cohort']==i) for i in range(3)]
        stages.append(dict(phase=phase,experience=k,per=per,raw=rows,wo=n.wo.tolist(),theta=n.theta.tolist()))
    def train(cohort,phase,track,tag):
        if track:evaluate(tag,0)
        for i,(a,b,c,gap) in enumerate(schedule(seed,cohort,phase)):
            s=n.run([(0,a),(gap,b),(gap*2,c)],dt,True)
            training.append(dict(phase=tag,a=a,b=b,c=c,gap=gap,spikes=np.argwhere(s).tolist()))
            if track and i+1 in CHECKS:evaluate(tag,i+1)
    if mode in ('familiar','repeat','no_exposure'):
        train(g[0],0,True,'first')
    if mode in ('familiar','novel','no_exposure'):
        train(g[1],1,False,'B');evaluate('after_B',512)
        train(g[2],2,False,'C');evaluate('after_C',512)
    if mode=='repeat':
        train(g[0],1,False,'repeat_B');train(g[0],2,False,'repeat_C');evaluate('after_C',512)
    if mode=='no_exposure':
        evaluate('probe',0)
        for _ in range(512):n.run([],dt,False)
        evaluate('probe',512)
    elif mode=='naive':
        train(g[0],0,True,'probe')
    else:
        train(g[0],0,True,'probe')
    return dict(seed=seed,mode=mode,dt=dt,patterns=g,stages=stages,training=training)
