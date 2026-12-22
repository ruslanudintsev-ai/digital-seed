"""Context-dependent next-event anticipation using local recency and spiking dynamics."""
import numpy as np
from numba import njit
from .event_sequence import SequenceNet,choose,N
SEEDS=(20270511,20270512,20270513,20270514,20270515,20270516)
MODES=('fixed','stdp','long40','long100','long200')

@njit(cache=True,fastmath=False)
def dynamics(x,w,meta,learn,tau,dt):
    steps=len(x);v=np.zeros(N,np.float32);ref=np.zeros(N,np.int16)
    tr=np.zeros(N,np.float32);ring=np.zeros((201,N),np.float32)
    cur=np.zeros(N,np.float32);sp=np.zeros((steps,N),np.float32)
    a=np.exp(-dt/12);b=np.exp(-dt/6);d=np.exp(-dt/tau)
    delay=round(75/dt)
    for t in range(steps):
        arr=ring[t%201].copy();ring[t%201]=0
        for j in range(N):
            drive=np.float32(0)
            for i in range(N):drive+=w[j,i]*arr[i]
            # Longer propagation branch uniformly for all edges, no port roles.
            cur[j]=cur[j]*b+1.5*drive
            v[j]=v[j]*a+(1-a)*(cur[j]+x[t,j])
            if ref[j]>0:v[j]=0;ref[j]-=1
            if v[j]>=1:sp[t,j]=1;v[j]=0;ref[j]=round(8/dt)
        if learn:
            for j in range(N):
                for i in range(N):
                    if i==j:continue
                    plus=sp[t,j]*tr[i];minus=sp[t,i]*tr[j];rate=.055/(1+meta[j,i])
                    w[j,i]=min(5.,max(0.,w[j,i]+rate*(plus*(5-w[j,i])-.55*minus*w[j,i])))
                    meta[j,i]=min(2.,.9995*meta[j,i]+.001*plus)
        for j in range(N):tr[j]=tr[j]*d+sp[t,j]
        ring[(t+delay)%201]+=sp[t]
    return sp

def pulses(seq,dt,duration=240):
    x=np.zeros((round(duration/dt),N),np.float32)
    for t,c in seq:
        s=round(t/dt);x[s:s+round(5/dt),c]=8.
    return x

class ContextNet:
    def __init__(self,seed,mode):
        self.mode=mode;self.base=SequenceNet(seed,'fixed' if mode=='fixed' else 'stdp',1.5)
        self.w=self.base.w;self.meta=self.base.meta
    def run(self,seq,dt,learn=False,duration=240):
        if self.mode in ('fixed','stdp'):
            return self.base.run(seq,dt,learn,duration=duration)
        return dynamics(pulses(seq,dt,duration),self.w,self.meta,learn,float(self.mode[4:]),dt)

def probe(net,patterns,dt,delay):
    # Middle pulse is identical. Count anticipatory spikes near expected second interval.
    ports=np.array([p[2] for p in patterns]);rows=[]
    for a,b,c in patterns:
        seq=[(0,a),(delay,b)];sp=net.run(seq,dt,False,duration=200)
        lo=delay+15;hi=2*delay+30
        pred=choose(sp,ports,dt,lo,hi)
        early=bool(sp[:round(lo/dt),ports].any())
        rows.append(dict(context=int(a),middle=int(b),target=int(c),pred=pred,delay=delay,early=early,silent=not bool(sp[round(lo/dt):round(hi/dt),ports].any()),spikes=np.argwhere(sp).tolist()))
    return rows
def metrics(rows):return dict(correct=sum(r['pred']==r['target'] and not r['early'] for r in rows),raw_correct=sum(r['pred']==r['target'] for r in rows),total=len(rows),early=sum(r['early'] for r in rows),silent=sum(r['silent'] for r in rows))
def trial(seed,mode,dt):
    rng=np.random.default_rng(seed);p=rng.permutation(N)
    groups=[[(p[0],p[1],p[2]),(p[3],p[1],p[4])],[(p[5],p[6],p[7]),(p[8],p[6],p[9])]]
    net=ContextNet(seed,mode);stages=[];training=[]
    for k in range(3):
        if k:
            train=[s for s in groups[k-1] for _ in range(96)];rng.shuffle(train)
            for a,b,c in train:
                gap=float(rng.choice((35,40,45)));sp=net.run([(0,a),(gap,b),(gap*2,c)],dt,True)
                training.append(dict(events=[int(a),int(b),int(c)],gap=gap,spikes=np.argwhere(sp).tolist()))
        old=[r for gap in (30.,40.,50.) for r in probe(net,groups[0],dt,gap)]
        new=[r for gap in (30.,40.,50.) for r in probe(net,groups[1],dt,gap)]
        middle=[]
        for g in groups:
            b=g[0][1];ports=np.array([p[2] for p in g]);sp=net.run([(40,b)],dt,False,duration=200)
            middle.append(dict(middle=int(b),spikes=np.argwhere(sp).tolist(),prediction=choose(sp,ports,dt,55,110)))
        stages.append(dict(stage=k,old=metrics(old),new=metrics(new),old_raw=old,new_raw=new,middle_only=middle,w=net.w.tolist(),meta=net.meta.tolist()))
    return dict(seed=seed,mode=mode,dt=dt,patterns=[[[int(i) for i in z] for z in g] for g in groups],stages=stages,training=training)

