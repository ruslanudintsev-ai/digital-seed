"""Local synaptic stability study; derived from context_competition without changing D/E."""
import numpy as np
from numba import njit
from .context_competition import P,H,N,Net
from .context_sequence import choose
from .context_coverage import GAPS
SEEDS=tuple(range(20270631,20270643))
MODES=('threshold','slow','meta','consolidation','meta_consolidation','slow_meta','shuffled')

@njit(cache=True,fastmath=False)
def simulate(x,wi,wo,theta,learn,comp,adapt,tau,dt,rate):
    T=len(x);sp=np.zeros((T,N),np.float32);trace=np.zeros(P,np.float32);elig=np.zeros(H,np.float32)
    v=np.zeros(N,np.float32);ref=np.zeros(N,np.int16);cur=np.zeros(P,np.float32)
    ring=np.zeros((round(35/dt)+1,H),np.float32);a=np.exp(-dt/12);b=np.exp(-dt/6);dec=np.exp(-dt/tau) if tau>0 else 0.;ed=np.exp(-dt/40)
    # Inhibitory competition is abstract, same hidden count and afferent budget.
    for t in range(T):
        arr=ring[t%len(ring)].copy();ring[t%len(ring)]=0;trace*=dec;elig*=ed
        for j in range(P):
            drive=np.float32(0)
            for h in range(H):drive+=wo[j,h]*arr[h]
            cur[j]=cur[j]*b+drive;v[j]=v[j]*a+(1-a)*(cur[j]+x[t,j])
            if ref[j]>0:v[j]=0;ref[j]-=1
            if v[j]>=1:sp[t,j]=1;v[j]=0;ref[j]=round(8/dt)
        for h in range(H):
            drive=np.float32(0)
            for j in range(P):
                if sp[t,j] and x[t,j]>0:
                    residual=np.float32(0)
                    for i in range(P):
                        if i!=j:residual+=wi[h,i]*trace[i]
                    drive+=wi[h,j]*residual
            v[P+h]=v[P+h]*a+drive
            if ref[P+h]>0:v[P+h]=0;ref[P+h]-=1
        win=-1;best=0.
        if comp:
            for h in range(H):
                margin=v[P+h]-(.7+theta[h])
                if margin>best:best=margin;win=h
        for h in range(H):
            fire=(h==win) if comp else v[P+h]>=.7+theta[h]
            if fire:
                sp[t,P+h]=1;v[P+h]=0;ref[P+h]=round(8/dt)
                if learn and adapt:
                    # Active afferents strengthen; inactive weaken by normalization. Local input activity only.
                    for j in range(P):
                        q=max(trace[j],sp[t,j] if x[t,j]>0 else 0.)
                        wi[h,j]=max(.05,wi[h,j]+.035*q*(1.5-wi[h,j]))
                    s=wi[h].sum()
                    for j in range(P):wi[h,j]*=10.8/s
            elif win>=0:
                v[P+h]=max(0.,v[P+h]-1.2)
        if learn:
            for j in range(P):
                if sp[t,j]:
                    for h in range(H):
                        wo[j,h]=min(5.,max(0.,wo[j,h]+.10*rate[j,h]*elig[h]*(5-wo[j,h])))
                # Depression at postsynaptic inactivity on each hidden arrival is not a label.
                for h in range(H):
                    if arr[h] and not sp[t,j]:wo[j,h]=max(0.,wo[j,h]-.001*rate[j,h]*wo[j,h])
        for j in range(P):
            if sp[t,j] and x[t,j]>0:trace[j]=1
        for h in range(H):elig[h]+=sp[t,P+h]
        ring[(t+round(35/dt))%len(ring)]+=sp[t,P:]
    if learn and adapt:
        for h in range(H):theta[h]=min(.8,max(0.,.99*theta[h]+.03*(sp[:,P+h].sum()-.25)))
    return sp


class Stable(Net):
    def __init__(self,seed,mode):
        super().__init__(seed,mode)
        self.meta=np.zeros_like(self.wo)
        self.slow=self.wo.copy()
    def run(self,seq,dt=1.,learn=False):
        x=np.zeros((round(250/dt),P),np.float32)
        for t,c in seq:x[round(t/dt):round(t/dt)+round(5/dt),c]=8
        use_meta=self.mode in ('meta','meta_consolidation','slow_meta','shuffled')
        use_slow=self.mode in ('consolidation','meta_consolidation')
        rate=(1/(1+4*self.meta)) if use_meta else np.ones_like(self.wo)
        old=self.wo.copy() if learn and use_meta else None
        s=simulate(x,self.wi,self.wo,self.theta,learn,True,False,75.,dt,rate)
        if learn:
            act=np.minimum(1.,s[:,P:].sum(axis=0))
            step,leak=(.00875,.99875) if self.mode in ('slow','slow_meta','shuffled') else (.035,.995)
            self.theta=np.clip(leak*self.theta+step*(act-.25),-.35,.8)
            if use_meta:
                # Each synapse tracks its own change, not an externally selected pattern.
                self.meta=.99*self.meta+.01*np.minimum(1.,np.abs(self.wo-old)*10)
            if use_slow:
                self.slow+=.02*(self.wo-self.slow)
                self.wo+=.005*(self.slow-self.wo)
        return s

def trial(seed,mode,dt):
    rng=np.random.default_rng(seed);p=rng.permutation(P)
    g=[(p[0],p[1],p[2]),(p[0],p[3],p[4]),(p[5],p[1],p[4]),(p[5],p[3],p[2])]
    n=Stable(seed,mode);ports=np.array([p[2],p[4]]);stages=[];history=[]
    def eval_at(k):
        raw=[]
        for gap in GAPS:
            for a,b,c in g:
                for kind,seq in [('both',[(0,a),(gap,b)]),('first',[(0,a)]),('middle',[(gap,b)])]:
                    s=n.run(seq,dt);lo=gap+15;hi=2*gap+30;pred=choose(s,ports,dt,lo,hi)
                    early=bool(s[:round(lo/dt),ports].any());raw.append(dict(kind=kind,a=int(a),b=int(b),c=int(c),gap=gap,pred=pred,early=early,hidden=np.flatnonzero(s[:round(lo/dt),P:].sum(axis=0)).tolist(),spikes=np.argwhere(s).tolist()))
        metrics={}
        for kind in ('both','first','middle'):
            rr=[x for x in raw if x['kind']==kind];metrics[kind]=dict(correct=sum(x['pred']==x['c'] and not x['early'] for x in rr),total=len(rr),unique=sum(x['pred']!=-1 for x in rr),early=sum(x['early'] for x in rr))
        coverage=sum(all(x['pred']==x['c'] and not x['early'] for x in raw if x['kind']=='both' and x['a']==a and x['b']==b) for a,b,c in g)
        stages.append(dict(experience=k,metrics=metrics,coverage=coverage,raw=raw,wi=n.wi.tolist(),wo=n.wo.tolist(),theta=n.theta.tolist(),meta=n.meta.tolist(),slow=n.slow.tolist()))
    eval_at(0)
    seq=[a for a in g for _ in range(512)];rng.shuffle(seq);outcomes=np.array([a[2] for a in seq]);rng.shuffle(outcomes)
    for i,(a,b,c) in enumerate(seq):
        if mode=='shuffled':c=outcomes[i]
        gap=float(rng.choice((35,40,45)))
        s=n.run([(0,a),(gap,b),(gap*2,c)],dt,True)
        history.append(dict(a=int(a),b=int(b),c=int(c),gap=gap,spikes=np.argwhere(s).tolist()))
        if i+1 in (128,512,1024,2048):eval_at(i+1)
    return dict(seed=seed,mode=mode,dt=dt,patterns=[[int(i) for i in z] for z in g],stages=stages,training=history)


