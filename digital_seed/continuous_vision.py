"""Continuous local neural dynamics and decaying postsynaptic eligibility traces."""
import numpy as np
from numba import njit
from .vision_accel import FastVisualNet
from .temporal_vision import stream_block,object_probes,stability
from .visual_experience import shape_probes,measurements,glyph_lesson
from .glyphs import corpus
from .vision import tuning
from copy import deepcopy
import json,hashlib

MODES=('reset','continuous','trace20','trace100','trace500')
SEEDS=(20270401,20270402,20270403)
POINTS=(0,4096,16384)
ORDERS=('ordered','shuffled')

@njit(cache=True,fastmath=False)
def frame(x,w,inputs,nbr,theta,dt,sv,sref,v,cur,inh,ref,lastpre,lastpost,posttrace,tau):
    T=round(100/dt);pre=np.zeros((T,256),np.float32);post=np.zeros((T,128),np.float32)
    assoc=np.zeros((128,24),np.float32)
    a=np.exp(-dt/20);b=np.exp(-dt/8);bi=np.exp(-dt/12);reset=max(1,round(2/dt))
    decay=np.exp(-dt/tau) if tau>0 else 0.
    for t in range(T):
        for i in range(256):
            sv[i]=sv[i]*a+(1-a)*x[i]*(2.7 if t*dt<60 else 0)
            if sref[i]>0:sv[i]=0;sref[i]-=1
            if sv[i]>=1:pre[t,i]=1;sv[i]=0;sref[i]=reset
        for j in range(128):
            drive=np.float32(0);h=np.float32(0)
            for k in range(24):
                if lastpre[inputs[j,k]]:drive+=w[j,k]
            for k in range(8):h+=lastpost[nbr[j,k]]
            cur[j]=cur[j]*b+drive*np.float32(28.)
            inh[j]=inh[j]*bi+2.2*h
            v[j]=v[j]*a+(1-a)*np.float32(cur[j]-inh[j])
            if ref[j]>0:v[j]=0;ref[j]-=1
            if v[j]>=1+theta[j]:post[t,j]=1;v[j]=0;ref[j]=reset
            if tau>0:
                posttrace[j]*=decay
                # Only a local trace of earlier output spikes associates adjacent inputs.
                for k in range(24):
                    if pre[t,inputs[j,k]]:assoc[j,k]+=posttrace[j]
                posttrace[j]=min(1.,posttrace[j]+post[t,j])
        lastpre[:]=pre[t];lastpost[:]=post[t]
    return pre,post,assoc

class ContinuousNet(FastVisualNet):
    def __init__(self,seed,mode):
        super().__init__(seed);self.mode_cont=mode;self.tau=int(mode[5:]) if mode.startswith('trace') else 0;self.reset_state()
    def reset_state(self):
        self.sv=self.phase.copy();self.sref=np.zeros(256,np.int16)
        self.v=np.zeros(128,np.float32);self.cur=self.v.copy();self.inh=self.v.copy();self.ref=np.zeros(128,np.int16)
        self.lastpre=np.zeros(256,np.float32);self.lastpost=np.zeros(128,np.float32);self.posttrace=np.zeros(128,np.float32)
    def frozen(self,x,dt=1.):
        # Each evaluator trial gets the same fast start and never affects training state.
        saved=self.fast_state();self.reset_state()
        try:return self.advance(x,dt,False)
        finally:self.restore_fast(saved)
    def fast_state(self):
        return [getattr(self,k).copy() for k in ('sv','sref','v','cur','inh','ref','lastpre','lastpost','posttrace')]
    def restore_fast(self,s):
        for k,x in zip(('sv','sref','v','cur','inh','ref','lastpre','lastpost','posttrace'),s):getattr(self,k)[:]=x
    def advance(self,x,dt,learn=True):
        if self.mode_cont=='reset':
            return super().run(x,dt,learn)
        pre,post,assoc=frame(x,self.w,self.inputs,self.nbr,self.theta,dt,self.sv,self.sref,self.v,self.cur,self.inh,self.ref,self.lastpre,self.lastpost,self.posttrace,self.tau)
        if learn:
            p=np.clip(pre.sum(axis=0)[self.inputs]/4,0,1);z=np.clip(post.sum(axis=0)/4,0,1)
            # Fixed convex mix with bounded temporal local coactivity. No goal or labels.
            hebb=z[:,None]*p
            if self.tau:hebb=.5*hebb+.5*np.clip(assoc/4,0,1)
            self.w+=.035/(1+2*self.meta)*(hebb-4*z[:,None]*self.w)
            self.w=np.maximum(self.w,1e-5);self.w/=self.w.sum(axis=1,keepdims=True)
            self.meta=np.minimum(2,.985*self.meta+.05*hebb)
        return post.sum(axis=0),post
    def run(self,x,dt=1.,learn=False):
        return self.advance(x,dt,True) if learn else self.frozen(x,dt)
    def state(self):
        return {**super().state(),'fast':[x.tolist() for x in self.fast_state()],'tau':self.tau,'mode_cont':self.mode_cont}

def trial(seed,mode,order,dt,fontdir,out):
    net=ContinuousNet(seed,mode);refs,tests=shape_probes(seed);groups=object_probes(seed)
    _,gr,gt=corpus(seed,fontdir);gt=[(c,f,s,x) for s,rr in gt.items() for c,f,x in rr]
    old=None;gold=None;results=[];hashes=[];name=f'{seed}-{mode}-{order}-{dt}'
    def checkpoint(n):
        nonlocal old,gold
        before=net.state()
        m,raw,old,cent=measurements(net,refs,tests,dt,old)
        gm,graw,gold,gcent=measurements(net,gr,gt,dt,gold)
        z=dict(experience=n,shape=m,glyph=gm,stability=stability(net,groups,dt),tuning=tuning(net,dt),state=net.state(),shape_raw=raw,glyph_raw=graw)
        assert net.state()==before
        results.append(z);print(name,n,m['clean']['correct'],z['stability']['margin'],flush=True)
        (out/f'{name}-checkpoint-{n}.json').write_text(json.dumps(z,allow_nan=False,separators=(',',':')),encoding='utf8')
    checkpoint(0)
    for b in range(POINTS[-1]//4096):
        x,perm=stream_block(seed,b);seq=np.arange(4096) if order=='ordered' else perm
        digest=hashlib.sha256(x.tobytes()).hexdigest();hashes.append(digest);counts=[]
        for i in seq:
            a,_=net.run(x[i],dt,True);counts.append(a.astype(np.uint16))
        np.savez_compressed(out/f'{name}-block-{b}.npz',input_digest=np.array(digest),order=seq,responses=np.asarray(counts))
        n=(b+1)*4096
        if n in POINTS:checkpoint(n)
    # No training-state alteration from tests. Letter lessons on independent copy.
    lesson=glyph_lesson(deepcopy(net),seed,dt,fontdir)
    return dict(seed=seed,mode=mode,order=order,dt=dt,stream_sha256=hashes,checkpoints=[dict(experience=s['experience'],shape=s['shape'],glyph=s['glyph'],stability={k:s['stability'][k] for k in ('same','different','same_family','margin')},tuning={k:s['tuning'][k] for k in ('responsive','selective','mean_osi')}) for s in results],lesson=lesson)

