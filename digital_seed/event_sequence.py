"""Modality-independent event learning: local timing plasticity, actual next-event spikes."""
import numpy as np
from numba import njit
SEEDS=(20270431,20270432,20270433,20270434,20270435,20270436)
MODES=('fixed','stdp','hebb')
N=12
@njit(cache=True,fastmath=False)
def simulate(events,w,meta,mode,dt,gain=1.):
    # Event ports are generic sensory cells; no class labels, output lookup or teacher signal.
    steps=len(events);v=np.zeros(N,np.float32);ref=np.zeros(N,np.int16);trace=np.zeros(N,np.float32)
    ring=np.zeros((round(35/dt)+1,N),np.float32);delay=round(35/dt)
    cur=np.zeros(N,np.float32);sp=np.zeros((steps,N),np.float32);a=np.exp(-dt/12);b=np.exp(-dt/6);d=np.exp(-dt/35)
    for t in range(steps):
        arrival=ring[t%len(ring)].copy();ring[t%len(ring)]=0
        for j in range(N):
            drive=np.float32(0)
            for i in range(N):drive+=w[j,i]*arrival[i]
            cur[j]=cur[j]*b+drive*gain
            v[j]=v[j]*a+(1-a)*(cur[j]+events[t,j])
            if ref[j]>0:v[j]=0;ref[j]-=1
            if v[j]>=1:sp[t,j]=1;v[j]=0;ref[j]=round(8/dt)
        # Causal local pre/post update with a decaying spike trace, no class target.
        if mode!=0:
            for j in range(N):
                for i in range(N):
                    if i==j:continue
                    plus=sp[t,j]*trace[i];minus=sp[t,i]*trace[j]
                    if mode==2:plus+=minus;minus=0.
                    rate=.055/(1+meta[j,i])
                    w[j,i]=min(5.,max(0.,w[j,i]+rate*(plus*(5-w[j,i])-.55*minus*w[j,i])))
                    meta[j,i]=min(2.,.9995*meta[j,i]+.001*plus)
        for j in range(N):trace[j]=trace[j]*d+sp[t,j]
        ring[(t+delay)%len(ring)]+=sp[t]
    return sp
def events(seq,dt,spacing=40.,duration=250.):
    x=np.zeros((round(duration/dt),N),np.float32)
    for t,c in seq:
        s=round(t/dt);x[s:s+round(5/dt),c]=8.
    return x
class SequenceNet:
    def __init__(self,seed,mode,gain=1.):
        r=np.random.default_rng(seed+111);self.w=r.uniform(.02,.08,(N,N)).astype(np.float32);np.fill_diagonal(self.w,0)
        self.meta=np.zeros_like(self.w);self.mode=mode;self.gain=gain
    def run(self,seq,dt=1.,learn=False,spacing=40.,duration=250.):
        return simulate(events(seq,dt,spacing,duration),self.w,self.meta,0 if not learn or self.mode=='fixed' else (1 if self.mode=='stdp' else 2),dt,self.gain)
def choose(sp,ports,dt,lo,hi):
    # External observer reads actual spontaneous spikes, before the omitted event would arrive.
    v=sp[round(lo/dt):round(hi/dt),ports].sum(axis=0);m=v.max()
    return int(ports[np.argmax(v)]) if m>0 and np.sum(v==m)==1 else -1
def probe(net,pairs,dt):
    rows=[];ports=np.array([b for _,b in pairs])
    for a,b in pairs:
        for spacing in (35.,40.,45.):
            sp=net.run([(0,a)],dt,False,duration=160.)
            pred=choose(sp,ports,dt,30,80)
            rows.append(dict(cue=int(a),expected=int(b),prediction=pred,spacing=spacing,spikes=np.argwhere(sp).tolist(),silent=not bool(sp[round(30/dt):round(80/dt),ports].any())))
    return rows
def score(rows):return dict(correct=sum(r['prediction']==r['expected'] for r in rows),total=len(rows),silent=sum(r['silent'] for r in rows))
def trial(seed,mode,dt,gain=1.):
    rng=np.random.default_rng(seed);p=rng.permutation(N);pairs=list(zip(p[:4],p[4:8]));new=list(zip(p[8:10],p[10:12]));net=SequenceNet(seed,mode,gain)
    out=[];training=[]
    for stage in range(3):
        if stage:
            batch=pairs if stage==1 else new
            order=[pair for pair in batch for _ in range(64)];rng.shuffle(order)
            for a,b in order:
                gap=float(rng.choice((35,40,45)));sp=net.run([(0,a),(gap,b)],dt,True)
                training.append(dict(cue=int(a),following=int(b),gap=gap,spikes=np.argwhere(sp).tolist()))
        oldrows=probe(net,pairs,dt);newrows=probe(net,new,dt)
        out.append(dict(stage=stage,old=score(oldrows),new=score(newrows),old_raw=oldrows,new_raw=newrows,w=net.w.tolist(),meta=net.meta.tolist()))
    return dict(seed=seed,mode=mode,dt=dt,pairs=[[int(a),int(b)] for a,b in pairs],novel=[[int(a),int(b)] for a,b in new],stages=out,training=training)

