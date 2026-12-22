"""Factorial environmental stream: shared shape features, varying context. Labels only in evaluator."""
from itertools import product
import numpy as np
from .self_organization import Encoder,D,M

MODES=('fixed','hebb','competition','homeostasis','meta','adapted')
SEEDS=(20270110,20270111,20270112,20270113,20270114,20270115)
# Three identity prototypes across 6 sensory axes; two nuisance axes.
# contexts 0/1 have seen single nuisance feature; context 2 has both, 3 neither.
CONTEXTS=((1,0),(0,1),(1,1),(0,0))
NOISE=('clean','noise','missing','noise_missing')
TRAIN_PER_CONTEXT=24
TEST_PER=6

def environment(seed):
    rng=np.random.default_rng(seed)
    order=rng.permutation(D)
    proto=[order[[0,1,2]],order[[0,1,3]],order[[0,1,4]]]
    nuisance=order[6:8]
    def example(c,k,stress):
        x=rng.uniform(0,.07,D)
        x[proto[c]]=rng.uniform(.82,1.,3)
        for j,on in enumerate(CONTEXTS[k]):
            if on:x[nuisance[j]]=rng.uniform(.65,.90)
        if stress in ('missing','noise_missing'):
            # withhold one of two shared features, NOT sole discriminating feature
            x[proto[c][int(rng.integers(0,2))]]=0.
        if stress in ('noise','noise_missing'):
            x=np.clip(x+rng.normal(0,.15,D),0,1)
        return x
    train=[]
    for cats in ((0,1),(2,)):
        seq=[(c,k) for c,k in product(cats,(0,1)) for _ in range(TRAIN_PER_CONTEXT)]
        rng.shuffle(seq)
        train.append([(c,k,example(c,k,'clean')) for c,k in seq])
    ref=[(c,k,example(c,k,'clean')) for c,k in product(range(3),(0,1)) for _ in range(TEST_PER)]
    tests=[(c,k,s,example(c,k,s)) for c,k,s in product(range(3),(2,3),NOISE) for _ in range(TEST_PER)]
    return train,ref,tests,[p.tolist() for p in proto],nuisance.tolist()

def observe(e,rows):
    out=[]
    for row in rows:
        c,k,x=row[0],row[1],row[-1];s=row[2] if len(row)==4 else 'reference'
        a,net=e.response(x)
        out.append(dict(label=c,context=k,stress=s,input=x.tolist(),response=a.tolist(),spikes=net.spikes if net else None))
    return out

def centroids(rows,classes=(0,1,2)):
    return {c:np.mean([r['response'] for r in rows if r['label']==c],axis=0) for c in classes}

def predict(v,refs):
    scores={}
    for k,c in refs.items():
        den=np.linalg.norm(v)*np.linalg.norm(c)
        scores[k]=float(v@c/den) if den>0 else -2.
    best=max(scores.values());w=[k for k,v in scores.items() if abs(v-best)<1e-9]
    return w[0] if len(w)==1 and best>-2 else None

def metrics(rows,refs,oldrefs=None):
    m={}
    for stress in NOISE:
        a=[r for r in rows if r['stress']==stress]
        c=[r for r in a if r['label']==2];old=[r for r in a if r['label']!=2]
        y=[predict(np.array(r['response']),refs)==r['label'] for r in a]
        z=[predict(np.array(r['response']),refs)==r['label'] for r in c]
        old_score=[predict(np.array(r['response']),oldrefs)==r['label'] for r in old] if oldrefs is not None else None
        same=[];different=[]
        for ra in a:
            for rb in a:
                if ra['context']>=rb['context']:continue
                va=np.array(ra['response']);vb=np.array(rb['response']);den=np.linalg.norm(va)*np.linalg.norm(vb)
                if den>0:(same if ra['label']==rb['label'] else different).append(float(va@vb/den))
        gap=float(np.mean(same)-np.mean(different)) if same and different else None
        m[stress]=dict(gap=gap,correct=sum(y),total=len(y),new_correct=sum(z),new_total=len(z),old_frozen=sum(old_score) if old_score is not None else None,old_total=len(old),silent=sum(not any(r['response']) for r in a),active=float(np.mean(np.array([r['response'] for r in a])>0)))
    return m

class InvariantEncoder(Encoder):
    """Local trace candidate; slow postsynaptic response trace, no label or context."""
    def __init__(self,seed,mode,spiking=False,dt=.1):
        super().__init__(seed,'meta' if mode=='adapted' else mode,spiking,dt)
        self.variant=mode
        self.trace=np.zeros(M)
    def train(self,x):
        if self.variant!='adapted':return super().train(x)
        a,net=self.response(x)
        pre=x if net is None else np.array([len(s) for s in net.spikes[:D]],float)
        pre=pre/max(1.,pre.max())
        post=a/max(1. if self.spiking else .12,a.max())
        self.trace=.5*self.trace+.5*post
        eta=.06/(1+2*self.meta)
        self.w+=eta*self.trace[:,None]*(pre[None,:]-4*self.w)
        self.w=np.maximum(.001,self.w);self.w/=self.w.sum(axis=1,keepdims=True)
        self.meta=np.minimum(2,.985*self.meta+.05*post[:,None]*pre[None,:])
        self.theta=np.clip(.995*self.theta+.012*(post-.18),0,.4)
        return a
    def state(self):
        return dict(**super().state(),trace=self.trace.tolist())

def trial(seed,mode,spiking=False,dt=.1):
    train,ref,tests,proto,nuisance=environment(seed);e=InvariantEncoder(seed,mode,spiking,dt)
    # Frozen evaluation data and labels never enter train().
    stages=[];history=[];oldrefs=None
    for k in range(3):
        if k>0:
            for c,ctx,x in train[k-1]:
                a=e.train(x);history.append(dict(context=ctx,input=x.tolist(),response=a.tolist(),state=e.state()))
        rr=observe(e,ref);tt=observe(e,tests);refs=centroids(rr)
        if k==1:oldrefs=centroids(rr,(0,1))
        stages.append(dict(label=('initial','AB','ABC')[k],reference=rr,tests=tt,metrics=metrics(tt,refs,oldrefs if k==2 else None),state=e.state()))
    return dict(seed=seed,mode=mode,spiking=spiking,dt=dt,prototypes=proto,nuisance=nuisance,stages=stages,training=history)
