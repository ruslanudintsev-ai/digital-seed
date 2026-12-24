"""Two levels of random local spiking connections, no templates or class targets."""
import numpy as np
from numba import njit
from .spatial_vision import corpus,evaluate
from .vision_accel import FastVisualNet
SEEDS=(20270421,20270422,20270423,20270424)
MODES=('single-fixed','single-learn','narrow-fixed','narrow-learn','overlap-fixed','overlap-learn','feedback-fixed','feedback-learn')

@njit(cache=True,fastmath=False)
def simulate(x,phase,src,w,sign,dt):
    T=round(100/dt);out=np.zeros((T,128),np.float32);inp=np.zeros((T,256),np.float32)
    vs=phase.copy();rs=np.zeros(256,np.int16);v=np.zeros(128,np.float32);cur=v.copy();inh=v.copy();ref=np.zeros(128,np.int16)
    a=np.exp(-dt/20);b=np.exp(-dt/8);bi=np.exp(-dt/12);reset=max(1,round(2/dt));precount=np.zeros((128,32),np.float32)
    for t in range(T):
        for i in range(256):
            vs[i]=vs[i]*a+(1-a)*x[i]*(2.7 if t*dt<60 else 0)
            if rs[i]>0:vs[i]=0;rs[i]-=1
            if vs[i]>=1:inp[t,i]=1;vs[i]=0;rs[i]=reset
        if t==0:continue
        for j in range(128):
            exc=np.float32(0);neg=np.float32(0)
            for k in range(32):
                q=src[j,k];s=inp[t-1,q] if q<256 else out[t-1,q-256]
                if s:
                    precount[j,k]+=s
                    if sign[j,k]==1:exc+=w[j,k]
                    elif sign[j,k]==-1:neg+=w[j,k]
            cur[j]=cur[j]*b+exc
            inh[j]=inh[j]*bi+neg
            v[j]=v[j]*a+(1-a)*np.float32(cur[j]-inh[j])
            if ref[j]>0:v[j]=0;ref[j]-=1
            if v[j]>=1:out[t,j]=1;v[j]=0;ref[j]=reset
    return out,precount

class Hierarchy:
    def __init__(self,seed,mode):
        self.mode=mode;self.rng=np.random.default_rng(seed+1001)
        self.phase=np.random.default_rng(seed+1002).uniform(0,.9,256).astype(np.float32)
        self.src=np.zeros((128,32),np.int64);self.sign=np.zeros((128,32),np.int8)
        self.w=np.zeros((128,32),np.float32);self.meta=np.zeros_like(self.w)
        grid=np.array([(2*y+1,2*x+1) for y in range(8) for x in range(8)])
        pix=np.array([(y,x) for y in range(16) for x in range(16)])
        broad=not mode.startswith('narrow')
        for j in range(128):
            k=j%64;pos=grid[k];dist=np.sum((grid-pos)**2,axis=1);near=np.argsort(dist,kind='stable')
            neighbors=near[near!=k][:4]
            if j<64:
                dp=np.sum((pix-pos)**2,axis=1)
                p=np.argsort(dp,kind='stable')[:49 if broad else 24]
                self.src[j,:24]=self.rng.choice(p,24,replace=False)
                self.sign[j,:24]=1
                self.src[j,24:28]=256+neighbors;self.sign[j,24:28]=-1
                self.src[j,28:]=320+near[:4];self.sign[j,28:]=1 if mode.startswith('feedback') else 0
            else:
                # Random distinct connections within overlapping, wider first-level fields.
                pool=near[:49 if broad else 28]
                self.src[j,:28]=256+self.rng.choice(pool,28,replace=False);self.sign[j,:28]=1
                self.src[j,28:]=320+neighbors;self.sign[j,28:]=-1
            e=self.sign[j]==1;n=self.sign[j]==-1
            self.w[j,e]=self.rng.uniform(.5,1.5,e.sum());self.w[j,e]*=(28. if j<64 else 42.)/self.w[j,e].sum()
            self.w[j,n]=2.2
    @property
    def edges(self):return self.src.size
    def run(self,x,dt=1.,learn=False):
        out,pre=simulate(x,self.phase,self.src,self.w,self.sign,dt)
        if learn and self.mode.endswith('learn'):
            e=self.sign==1
            # Local coincidence and per-cell homeostatic synaptic normalization.
            p=np.clip(pre/4,0,1);z=np.clip(out.sum(axis=0)/4,0,1)
            total=np.where(np.arange(128)<64,28.,42.).astype(np.float32)[:,None]
            w=self.w/total
            w=np.where(e,np.maximum(w+.035/(1+2*self.meta)*z[:,None]*(p-4*w),1e-5),0)
            norm=w.sum(axis=1,keepdims=True);self.w=np.where(e,w/norm*total,self.w)
            self.meta=np.where(e,np.minimum(2,.985*self.meta+.05*z[:,None]*p),self.meta)
        # Report both levels as separately located spikes, same 128-coordinate evaluator.
        return out.sum(axis=0),out
    def state(self):return dict(src=self.src.tolist(),sign=self.sign.tolist(),w=self.w.tolist(),meta=self.meta.tolist())

def trial(seed,mode,dt):
    n=FastVisualNet(seed) if mode.startswith('single') else Hierarchy(seed,mode)
    train,refs,test=corpus(seed);old=None;out=[];training=[]
    for i in range(5):
        if i:
            for _,x in train[i-1]:
                a,_=n.run(x,dt,mode.endswith('learn'));training.append(dict(input=x.tolist(),response=a.tolist()))
        m,raw,old=evaluate(n,refs,test,dt,old)
        out.append(dict(stage=('initial','center','shift','scale','rotate')[i],metrics=m,raw=raw,state=n.state()))
    return dict(seed=seed,mode=mode,dt=dt,stages=out,training=training)

