# Fixed-budget reuse experiment C: the same limited network sees increasing class count.
# Synthetic shapes and contexts are evaluator-generated, not fixed output slots.
import numpy as np
from itertools import combinations
from .scale_learning import ScaledNet,D,readout,predict
from .structural import RewireLayer

def environment(seed):
    rng=np.random.default_rng(seed);p=rng.permutation(D);candidates=list(combinations(p[:12],4));rng.shuffle(candidates)
    shapes=[]
    for c in candidates:
        if all(len(set(c)&set(q))<=2 for q in shapes):shapes.append(c)
        if len(shapes)==12:break
    ctx=[(p[12],),(p[13],),(p[12],p[13]),()]
    def x(c,k,stress=False):
        v=rng.uniform(0,.05,D);v[list(shapes[c])]=rng.uniform(.8,1,4);v[list(ctx[k])]=.8
        if stress:
            v[shapes[c][int(rng.integers(4))]]=0.;v=np.clip(v+rng.normal(0,.12,D),0,1)
        return v.astype(np.float32)
    train=[[(i,k,x(i,k)) for k in (0,1) for _ in range(12)] for i in range(len(shapes))]
    refs=[(i,k,x(i,k)) for i in range(len(shapes)) for k in (0,1) for _ in range(4)]
    tests=[(i,k,x(i,k,True)) for i in range(len(shapes)) for k in (2,3) for _ in range(4)]
    return train,refs,tests,shapes

def trial(seed,mode,dt=1.):
    tr,refs,tests,shapes=environment(seed);n=ScaledNet(128,1,'learn',seed);l=RewireLayer(D,112,np.random.default_rng(seed+1001),mode);n.layers=[l];stages=[];history=[];oldref=None
    for i,batch in enumerate(tr):
        for _,_,x in batch:
            a,_=n.run(x,dt,True);history.append(dict(input=x.tolist(),response=a.tolist()))
        if i+1 not in (3,6,9,12):continue
        rr=[(c,k,n.run(x,dt)[0]) for c,k,x in refs if c<=i];cent=readout(rr,range(i+1))
        if i==2:oldref=cent.copy()
        raw=[]
        for c,k,x in tests:
            if c>i:continue
            a,sp=n.run(x,dt);raw.append(dict(label=c,context=k,input=x.tolist(),response=a.tolist(),prediction=predict(a,cent),frozen_old=predict(a,oldref) if c<3 else None))
        # Count output reuse: number of identities activating each cell above 0.5 spike on average.
        reuse=np.sum(np.array(list(cent.values()))>.5,axis=0)
        stages.append(dict(n_patterns=i+1,correct=sum(r['label']==r['prediction'] for r in raw),total=len(raw),old_correct=sum(r['label']==r['frozen_old'] for r in raw if r['label']<3),old_total=24,raw=raw,groups_per_neuron=reuse.tolist(),edges=int(l.mask.sum()),births=l.births,deaths=l.deaths,state=n.state()))
    return dict(seed=seed,mode=mode,dt=dt,stages=stages,patterns=[list(map(int,x)) for x in shapes],training=history)
