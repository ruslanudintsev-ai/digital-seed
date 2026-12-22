"""Optional JIT implementation of the unchanged DS-E008-B local-inhibit dynamics."""
import numpy as np
from numba import njit
from .vision import VisualNet

@njit(cache=True,fastmath=False)
def response(x,phase,w,inputs,nbr,theta,dt):
    T=round(100/dt);pre=np.zeros((T,256),np.float32);v=phase.copy();ref=np.zeros(256,np.int16)
    a=np.exp(-dt/20);b=np.exp(-dt/8);bi=np.exp(-dt/12);reset=max(1,round(2/dt))
    # NumPy original arithmetic uses Python scalar float64 with final float32 assignment.
    for t in range(T):
        for i in range(256):
            v[i]=v[i]*a+(1-a)*x[i]*(2.7 if t*dt<60 else 0)
            if ref[i]>0:v[i]=0;ref[i]-=1
            if v[i]>=1:pre[t,i]=1;v[i]=0;ref[i]=reset
    v=np.zeros(128,np.float32);cur=np.zeros(128,np.float32);inh=np.zeros(128,np.float32);ref2=np.zeros(128,np.int16)
    post=np.zeros((T,128),np.float32)
    for t in range(1,T):
        for j in range(128):
            drive=np.float32(0)
            for k in range(24):
                if pre[t-1,inputs[j,k]]:drive+=w[j,k]
            cur[j]=cur[j]*b+drive*np.float32(28.)
            inh[j]=inh[j]*bi+2.2*sum8(post,t-1,nbr[j])
            v[j]=v[j]*a+(1-a)*np.float32(cur[j]-inh[j])
            if ref2[j]>0:v[j]=0;ref2[j]-=1
            if v[j]>=1+theta[j]:post[t,j]=1;v[j]=0;ref2[j]=reset
    return pre,post
@njit(cache=True,fastmath=False)
def sum8(post,t,nbr):
    s=np.float32(0)
    for k in range(8):s+=post[t,nbr[k]]
    return s

class FastVisualNet(VisualNet):
    def __init__(self,seed):
        super().__init__(seed,'local-inhibit')
    def run(self,x,dt=1.,learn=False):
        pre,post=response(x,self.phase,self.w,self.inputs,self.nbr,self.theta,dt)
        if learn:
            p=np.clip(pre.sum(axis=0)[self.inputs]/4,0,1)
            z=np.clip(post.sum(axis=0)/4,0,1)
            self.w+=.035/(1+2*self.meta)*z[:,None]*(p-4*self.w)
            self.w=np.maximum(self.w,1e-5);self.w/=self.w.sum(axis=1,keepdims=True)
            self.meta=np.minimum(2,.985*self.meta+.05*z[:,None]*p)
        return post.sum(axis=0),post

