"""Vectorized discrete LIF representation model for scale/depth ablations."""
import numpy as np
from itertools import product
D=16
SIZES=(32,64,128,256,512)
SEEDS=(20270120,20270121,20270122,20270123,20270124,20270125)
MODES=('fixed','learn')
DEPTHS=(1,2)
STRESS=('clean','noise','missing','both')
def dataset(seed):
    r=np.random.default_rng(seed);p=r.permutation(D)
    # common features, unique shape features, context. Random permutation is environmental.
    shapes=[p[[0,1,2+i,6+i]] for i in range(4)]
    contexts=[(p[10],),(p[11],),(p[10],p[11]),()]
    def make(c,k,s):
        x=r.uniform(0,.06,D);x[shapes[c]]=r.uniform(.8,1,4)
        x[list(contexts[k])]=r.uniform(.65,.9,len(contexts[k]))
        if s in ('missing','both'):x[shapes[c][int(r.integers(0,2))]]=0
        if s in ('noise','both'):x=np.clip(x+r.normal(0,.15,D),0,1)
        return x.astype(np.float32)
    tr=[]
    for cats in ((0,1,2),(3,)):
        seq=[(c,k) for c,k in product(cats,(0,1)) for _ in range(16)];r.shuffle(seq);tr.append([(c,k,make(c,k,'clean')) for c,k in seq])
    refs=[(c,k,make(c,k,'clean')) for c,k in product(range(4),(0,1)) for _ in range(6)]
    test=[(c,k,s,make(c,k,s)) for c,k,s in product(range(4),(2,3),STRESS) for _ in range(6)]
    return tr,refs,test

class Layer:
    def __init__(self,nin,nout,rng,mode):
        self.w=rng.uniform(.5,1.5,(nout,nin)).astype(np.float32);self.w/=self.w.sum(axis=1,keepdims=True)
        self.adapt=np.zeros(nout,np.float32);self.meta=np.zeros_like(self.w);self.mode=mode;self.gain=4.5
    def respond(self,pre,dt=1.):
        # pre shape [time, channels], values 0/1 actual spikes, each step delayed by one bin.
        T=len(pre);n=self.w.shape[0];v=np.zeros(n,np.float32);cur=np.zeros(n,np.float32);inh=0.;refr=np.zeros(n,np.int8)
        trace=np.zeros((T,n),np.float32);a=np.exp(-dt/20);b=np.exp(-dt/8)
        drives=pre@self.w.T
        for t in range(1,T):
            cur=cur*b+drives[t-1]*self.gain
            v=v*a+(1-a)*(cur-inh)
            v[refr>0]=0;np.maximum(refr-1,0,out=refr)
            fire=v>=1+self.adapt
            trace[t]=fire;v[fire]=0;refr[fire]=max(1,round(2/dt))
            inh=.6*inh+1.1*float(fire.mean())
        return trace
    def learn(self,pre,post):
        if self.mode=='fixed':return
        x=pre.sum(axis=0);x/=max(1.,float(x.max()))
        z=post.sum(axis=0);z/=max(1.,float(z.max()))
        eta=.08/(1+2*self.meta)
        self.w+=eta*z[:,None]*(x[None,:]-4*self.w)
        self.w=np.maximum(self.w,1e-5);self.w/=self.w.sum(axis=1,keepdims=True)
        self.meta=np.minimum(2,.985*self.meta+.05*z[:,None]*x[None,:])
        self.adapt=np.clip(.995*self.adapt+.015*(z-.18),0,.65)

class ScaledNet:
    def __init__(self,size,depth,mode,seed):
        if size<D+2:raise ValueError('size')
        r=np.random.default_rng(seed+1001)
        rest=size-D;ns=[rest] if depth==1 else [rest//2,rest-rest//2]
        self.layers=[Layer(a,b,r,mode) for a,b in zip([D]+ns,ns)]
        self.size=size;self.depth=depth
        if depth==2:self.layers[1].gain=25.
    def run(self,x,dt=1.,learn=False):
        # deterministic sensory LIF spiking using input current; 40 ms stimulus, 20 rest.
        T=round(100/dt);pre=np.zeros((T,D),np.float32);v=np.zeros(D,np.float32);a=np.exp(-dt/20)
        ref=np.zeros(D,np.int8)
        for t in range(T):
            v=v*a+(1-a)*x*(2.7 if t*dt<60 else 0)
            v[ref>0]=0;np.maximum(ref-1,0,out=ref);f=v>=1;pre[t]=f;v[f]=0;ref[f]=max(1,round(2/dt))
        for l in self.layers:
            post=l.respond(pre,dt)
            if learn:l.learn(pre,post)
            pre=post
        return pre.sum(axis=0),pre
    def state(self):
        return [dict(w=l.w.tolist(),adapt=l.adapt.tolist(),meta=l.meta.tolist()) for l in self.layers]
    @property
    def edges(self):return sum(l.w.size for l in self.layers)

def readout(rows,classes):
    return {c:np.mean([v for label,_,v in rows if label==c],axis=0) for c in classes}
def predict(x,ref):
    score=[]
    for k,v in ref.items():
        n=np.linalg.norm(x)*np.linalg.norm(v);score.append((float(x@v/n) if n else -2.,k))
    score.sort(reverse=True)
    return score[0][1] if score[0][0]>-2 and score[0][0]-score[1][0]>1e-8 else None
def evaluate(net,refs,tests,dt,old=None):
    rr=[(c,k,net.run(x,dt)[0]) for c,k,x in refs];cent=readout(rr,range(4))
    raw=[];m={}
    for c,k,s,x in tests:
        a,sp=net.run(x,dt);raw.append(dict(class_id=c,context=k,stress=s,input=x.tolist(),response=a.tolist(),spikes=np.argwhere(sp).tolist(),pred=predict(a,cent),prior=predict(a,old) if old is not None and c<3 else None))
    for s in STRESS:
        a=[v for v in raw if v['stress']==s];oldrows=[v for v in a if v['class_id']<3];new=[v for v in a if v['class_id']==3]
        m[s]=dict(correct=sum(v['pred']==v['class_id'] for v in a),total=len(a),old=sum(v['prior']==v['class_id'] for v in oldrows) if old is not None else None,old_total=len(oldrows),new=sum(v['pred']==3 for v in new),new_total=len(new),silent=sum(not any(v['response']) for v in a),active=float(np.mean(np.array([v['response'] for v in a])>0)))
    return m,raw,cent
def trial(seed,size,depth,mode,dt=1.):
    tr,refs,tests=dataset(seed);net=ScaledNet(size,depth,mode,seed);stages=[];old=None;hist=[]
    for k in range(2):
        for c,ctx,x in tr[k]:
            a,_=net.run(x,dt,True);hist.append(dict(input=x.tolist(),response=a.tolist()))
        metrics,raw,cent=evaluate(net,refs,tests,dt,old)
        if k==0:old={c:cent[c] for c in range(3)}
        stages.append(dict(stage=k,metrics=metrics,raw=raw,state=net.state()))
    return dict(seed=seed,size=size,depth=depth,mode=mode,dt=dt,edges=net.edges,stages=stages,training=hist)
