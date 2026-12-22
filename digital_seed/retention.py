"""Coarse-grained binary activity network; not a replacement for LIF."""
from itertools import combinations
import numpy as np
N=12
H=32
K=4
MODES=('baseline','consolidation','metaplasticity','replay','separation','combined','fixed')
SEEDS=(20261228,20261229,20261230,20261231)
CAP=6
TRAIN=40
REPLAY=8
def patterns(seed,count=CAP):
    rng=np.random.default_rng(seed)
    order=rng.permutation(N).tolist()
    p=[tuple(sorted(order[:3])),tuple(sorted(order[3:6])),tuple(sorted([order[0],order[1],order[3]]))]
    candidates=list(combinations(range(N),3));rng.shuffle(candidates)
    for x in candidates:
        if all(len(set(x)&set(q))<=1 for q in p) and any(set(x)&set(q) for q in p):
            p.append(x)
            if len(p)==count:break
    return p[:count]
def vector(indices,n=N):
    a=np.zeros(n);a[list(indices)]=1.;return a
class Network:
    def __init__(self,seed,mode,eta=.13):
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode;self.eta=eta;self.rng=np.random.default_rng(seed+851)
        self.w=np.zeros((N,N));self.slow=np.zeros_like(self.w);self.meta=np.zeros_like(self.w)
        self.project=self.rng.uniform(0,1,(H,N));self.encoder=np.zeros((H,N));self.decoder=np.zeros((N,H))
        self.replays=[];self.logs=[];self.last_hidden=np.zeros(H)
    def use(self,trait):return self.mode in (trait,'combined')
    def effective(self):
        return .55*self.w+.45*self.slow if self.use('consolidation') else self.w
    def hidden(self,x,train=False):
        score=self.project@x/3+1.2*self.encoder@x/3
        if not np.any(x):return np.zeros(H)
        idx=np.argsort(-score,kind='stable')[:K]
        return vector(idx,H)
    def present(self,x,source='environment'):
        if self.mode=='fixed':return
        if x.shape!=(N,) or not np.all((x==0)|(x==1)):raise ValueError('binary activity only')
        pair=np.outer(x,x);post=x[:,None]
        lr=self.eta/(1+3*self.meta) if self.use('metaplasticity') else self.eta
        self.w+=lr*post*(pair*(1-self.w)-.28*(1-pair)*self.w)
        np.fill_diagonal(self.w,0)
        if self.use('consolidation'):
            self.slow+=.025*(self.w-self.slow)
        if self.use('metaplasticity'):
            self.meta=.994*self.meta+.07*pair
            self.meta=np.minimum(self.meta,2)
            np.fill_diagonal(self.meta,0)
        if self.use('separation'):
            h=self.hidden(x,True);self.last_hidden=h
            self.encoder+=self.eta*h[:,None]*(x[None,:]-self.encoder)
            self.decoder+=self.eta*h[None,:]*(x[:,None]-self.decoder)
        self.logs.append((source,int(x.sum()),float(self.w.max())))
    def recall(self,cue,steps=5):
        x=cue.copy(); trace=[x.copy()];hs=[]
        for _ in range(steps):
            syn=self.effective()@x
            if self.use('separation'):
                h=self.hidden(x);hs.append(h.copy())
                syn=.55*syn+.8*self.decoder@h/K*2
            score=syn+1.25*cue
            y=np.zeros(N)
            candidates=np.flatnonzero(score>=1.05)
            idx=candidates[np.argsort(-score[candidates],kind='stable')[:3]]
            y[idx]=1
            trace.append(y.copy());x=y
        return x,np.array(trace),np.array(hs)
    def rest(self,n=REPLAY):
        for _ in range(n):
            cue=vector(self.rng.choice(N,2,replace=False))
            if self.use('replay'):
                x,trace,_=self.recall(cue)
                active=np.flatnonzero(x)
                if len(active)==3 and np.array_equal(trace[-1],trace[-2]):
                    self.present(x,'internal');self.replays.append({'cue':np.flatnonzero(cue).tolist(),'active':active.tolist()})
            if self.use('consolidation'):self.slow+=.025*(self.w-self.slow)
    def state(self):
        return {k:getattr(self,k).tolist() for k in ('w','slow','meta','encoder','decoder')}
def evaluate(net,seen):
    items=[]
    allp=list(seen)
    for ix,p in enumerate(allp):
        for cue in combinations(p,2):
            matches=[j for j,q in enumerate(allp) if set(cue)<=set(q)]
            x,tr,hs=net.recall(vector(cue))
            active=tuple(np.flatnonzero(x).tolist())
            items.append(dict(pattern=ix,cue=cue,ambiguous=len(matches)>1,exact=active==p,
                 valid_choice=any(active==allp[j] for j in matches),active=active,trace=tr.tolist(),hidden=hs.tolist()))
    return items
def metrics(items,n):
    res=[]
    for i in range(n):
        a=[v for v in items if v['pattern']==i and not v['ambiguous']]
        res.append([sum(v['exact'] for v in a),len(a)])
    return res
def trial(seed,mode,count=CAP,eta=.13):
    ps=patterns(seed,count);net=Network(seed,mode,eta);steps=[]
    for k,p in enumerate(ps):
        pre=evaluate(net,ps[:k+1])
        for _ in range(TRAIN):
            net.present(vector(p));net.rest(1)
        post=evaluate(net,ps[:k+1])
        net.rest(40);after=evaluate(net,ps[:k+1])
        steps.append(dict(pattern=p,before=pre,post=post,rest=after,metrics=metrics(after,k+1),state=net.state(),replay_count=len(net.replays)))
    return dict(seed=seed,mode=mode,patterns=ps,steps=steps,replays=net.replays,updates=net.logs)
