"""Fixed budget, reusable feature slots; structural plasticity sandbox."""
import numpy as np
from .scale_learning import dataset,STRESS
from .scale_learning import ScaledNet,Layer,readout,predict,evaluate

class RewireLayer(Layer):
    def __init__(self,nin,nout,rng,mode,k=8):
        super().__init__(nin,nout,rng,'learn' if mode!='fixed' else 'fixed')
        self.rng=rng;self.k=min(k,nin);self.mode_rewire=mode
        self.mask=np.zeros((nout,nin),bool)
        for j in range(nout):self.mask[j,rng.choice(nin,self.k,replace=False)]=True
        self.w*=self.mask;self.w/=self.w.sum(axis=1,keepdims=True)
        self.usage=np.zeros_like(self.w);self.births=0;self.deaths=0
    def learn(self,pre,post):
        if self.mode_rewire=='fixed':return
        x=pre.sum(axis=0);x/=max(1.,float(x.max()));z=post.sum(axis=0);z/=max(1.,float(z.max()))
        # Credit is recent local pre/post coincidence; no target labels or class slot map.
        self.usage=.98*self.usage+.02*z[:,None]*x[None,:]
        eta=.08/(1+2*self.meta)
        self.w+=eta*z[:,None]*(x[None,:]-4*self.w)*self.mask
        self.w=np.where(self.mask,np.maximum(self.w,1e-5),0)
        self.meta=np.minimum(2,.985*self.meta+.05*z[:,None]*x[None,:])*self.mask
        self.adapt=np.clip(.995*self.adapt+.015*(z-.18),0,.65)
        if self.mode_rewire=='rewire':
            for j in np.flatnonzero(z>.25):
                active=np.flatnonzero(self.mask[j]);inactive=np.flatnonzero(~self.mask[j])
                if not len(inactive):continue
                weak=active[np.argmin(self.w[j,active]+.25*self.usage[j,active])]
                strong=inactive[np.argmax(self.usage[j,inactive])]
                if self.usage[j,strong]>self.usage[j,weak]+.04 and self.w[j,weak]<.10:
                    self.mask[j,weak]=False;self.w[j,weak]=0;self.meta[j,weak]=0
                    self.mask[j,strong]=True;self.w[j,strong]=.05;self.meta[j,strong]=0
                    self.births+=1;self.deaths+=1
        self.w/=self.w.sum(axis=1,keepdims=True)

def trial_reuse(seed,mode,size=128,dt=1.):
    tr,refs,tests=dataset(seed);net=ScaledNet(size,1,'learn',seed);net.layers=[RewireLayer(16,size-16,np.random.default_rng(seed+1001),mode)]
    old=None;result=[];hist=[]
    for k in range(2):
        for _,_,x in tr[k]:
            a,_=net.run(x,dt,True);hist.append(dict(input=x.tolist(),response=a.tolist()))
        m,raw,cent=evaluate(net,refs,tests,dt,old)
        if k==0:old={c:cent[c] for c in range(3)}
        l=net.layers[0];result.append(dict(metrics=m,raw=raw,state=net.state(),mask=l.mask.tolist(),usage=l.usage.tolist(),births=l.births,deaths=l.deaths,edges=int(l.mask.sum())))
    return dict(seed=seed,mode=mode,size=size,dt=dt,stages=result,training=hist)
