"""Unlabelled competitive sensory representations. No pattern-specific connectivity."""
import random
import numpy as np
from .neuron import Cell
from .synapse import Network,Edge

D=8
M=6
MODES=('fixed','hebb','competition','homeostasis','meta')
SEEDS=(20270103,20270104,20270105,20270106,20270107,20270108)
TRAIN=32

def environment(seed):
    rng=np.random.default_rng(seed)
    a=rng.permutation(D)
    proto=[a[[0,1,2,3]],a[[0,1,4,5]],a[[2,3,4,6]]]
    def example(c):
        x=rng.uniform(0,.12,D)
        x[proto[c]]=rng.uniform(.75,1.,4)
        return x
    train=[[(int(k),example(int(k))) for k in rng.permutation(np.repeat(np.arange(2),TRAIN))],
           [(2,example(2)) for _ in range(TRAIN)]]
    test=[(k,example(k)) for k in range(3) for _ in range(12)]
    return train,test,[p.tolist() for p in proto]

class Encoder:
    def __init__(self,seed,mode,spiking=False,dt=.1):
        self.mode=mode;self.spiking=spiking;self.dt=dt
        rng=np.random.default_rng(seed+101)
        self.w=rng.uniform(.6,1.4,(M,D));self.w/=self.w.sum(axis=1,keepdims=True)
        self.theta=np.zeros(M);self.meta=np.zeros((M,D));self.counts=[]
    def response(self,x,raw=False):
        if not self.spiking:
            score=self.w@x-self.theta
            a=np.maximum(0,score-.30)
            if self.mode in ('competition','homeostasis','meta'):
                a=np.maximum(0,a-.82*a.max())
            return a, None
        # Input currents drive eight LIF sensory cells; only actual sensory spikes
        # propagate through the random plastic feedforward synapses.
        edges=[Edge(i,D+j,float(1250*self.w[j,i]),1,8) for j in range(M) for i in range(D)]
        if self.mode in ('competition','homeostasis','meta'):
            edges += [Edge(D+j,D+k,-300,1,8) for j in range(M) for k in range(M) if j!=k]
        net=Network(D+M,edges,self.dt,recurrent=True)
        for j in range(M):
            net.cells[D+j].params['threshold']=-50+float(self.theta[j]*12)
        net.run(20,list(x*440)+[0.]*M).run(20,[0.]*(D+M))
        a=np.array([len(s) for s in net.spikes[D:]],float)
        return a,net
    def train(self,x):
        a,net=self.response(x)
        if self.mode=='fixed':return a
        if net is None:
            pre=x
        else:
            pre=np.array([len(s) for s in net.spikes[:D]],float)
            pre=pre/max(1.,pre.max())
        post=a/max(.12,a.max()) if not self.spiking else a/max(1.,a.max())
        # Local trial-integrated pre/post plasticity, not STDP; budget normalization.
        co=post[:,None]*pre[None,:]
        gain=.12/(1+3*self.meta) if self.mode=='meta' else .12
        self.w+=gain*post[:,None]*(pre[None,:]-self.w*4)
        self.w=np.maximum(.001,self.w);self.w/=self.w.sum(axis=1,keepdims=True)
        if self.mode=='meta':self.meta=np.minimum(2,.985*self.meta+.05*co)
        if self.mode in ('homeostasis','meta'):
            self.theta=np.clip(.995*self.theta+.035*(post-.18),0,.8)
        return a
    def state(self):
        return dict(w=self.w.tolist(),theta=self.theta.tolist(),meta=self.meta.tolist())

def evaluate(enc,test):
    result=[]
    for label,x in test:
        a,net=enc.response(x)
        result.append(dict(label=label,input=x.tolist(),response=a.tolist(),spikes=net.spikes if net else None))
    return result

def metrics(rows,old_reference=None):
    x=np.array([r['response'] for r in rows]);y=np.array([r['label'] for r in rows])
    # leave-one-out nearest centroid by cosine; zero = incorrect, ties incorrect.
    def classify(classes,ref=None):
        ans=[]
        for i in np.flatnonzero(np.isin(y,classes)):
            v=x[i]; sims=[]
            for k in classes:
                ids=np.flatnonzero(y==k);ids=ids[ids!=i]
                c=x[ids].mean(axis=0) if ref is None else ref[k]
                sims.append(float(v@c/(np.linalg.norm(v)*np.linalg.norm(c))) if np.linalg.norm(v)*np.linalg.norm(c)>0 else -2.)
            win=np.flatnonzero(np.isclose(sims,max(sims),atol=1e-9,rtol=0))
            ans.append((int(y[i]),int(len(win)==1 and max(sims)>-2 and classes[win[0]]==y[i])))
        return ans
    cent={int(k):x[y==k].mean(axis=0) for k in np.unique(y)}
    all_pred=classify([0,1,2]);old_pred=classify([0,1]);cor=sum(v for _,v in all_pred);n=len(all_pred);old=sum(v for _,v in old_pred);o=len(old_pred);c_correct=sum(v for k,v in all_pred if k==2)
    frozen=classify([0,1],old_reference) if old_reference is not None else None
    frozen_old,frozen_total=(sum(v for _,v in frozen),len(frozen)) if frozen is not None else (None,None)
    within=[];between=[]
    for i in range(len(x)):
        for j in range(i):
            den=np.linalg.norm(x[i])*np.linalg.norm(x[j])
            if den>0:(within if y[i]==y[j] else between).append(float(x[i]@x[j]/den))
    separation=float(np.mean(within)-np.mean(between)) if within and between else None
    return dict(correct=cor,total=n,c_correct=c_correct,c_total=int(np.sum(y==2)),old_correct=old,old_total=o,frozen_old=frozen_old,frozen_total=frozen_total,separation=separation,active_fraction=float(np.mean(x>0)),silent=int(np.sum(np.sum(x,axis=1)==0)),centroids={k:v.tolist() for k,v in cent.items()},used=int(np.sum(x.sum(axis=0)>0)))

def trial(seed,mode,spiking=False,dt=.1):
    train,test,proto=environment(seed);e=Encoder(seed,mode,spiking,dt)
    stages=[];training=[]
    def take(label):
        rows=evaluate(e,test);ref={int(k):np.array(v) for k,v in stages[-1]['metrics']['centroids'].items()} if label=='ABC' else None
        stages.append(dict(label=label,rows=rows,metrics=metrics(rows,ref),state=e.state()))
    take('initial')
    for k,phase in enumerate(train):
        for _,x in phase:
            a=e.train(x);training.append(dict(input=x.tolist(),response=a.tolist(),state=e.state()))
        take('AB' if k==0 else 'ABC')
    return dict(seed=seed,mode=mode,spiking=spiking,dt=dt,prototypes=proto,stages=stages,training=training)
