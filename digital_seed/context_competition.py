"""Temporal coincidence population with local competitive plasticity and homeostasis."""
import numpy as np
from numba import njit
from .context_sequence import choose
SEEDS=(20270601,20270602,20270603,20270604,20270605,20270606)
MODES=('fixed','uncompetitive','competitive','adaptive','shuffled','no_trace')
P=12;H=12;N=24

@njit(cache=True,fastmath=False)
def simulate(x,wi,wo,theta,learn,comp,adapt,tau,dt):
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
                        wo[j,h]=min(5.,max(0.,wo[j,h]+.10*elig[h]*(5-wo[j,h])))
                # Depression at postsynaptic inactivity on each hidden arrival is not a label.
                for h in range(H):
                    if arr[h] and not sp[t,j]:wo[j,h]=max(0.,wo[j,h]-.001*wo[j,h])
        for j in range(P):
            if sp[t,j] and x[t,j]>0:trace[j]=1
        for h in range(H):elig[h]+=sp[t,P+h]
        ring[(t+round(35/dt))%len(ring)]+=sp[t,P:]
    if learn and adapt:
        for h in range(H):theta[h]=min(.8,max(0.,.99*theta[h]+.03*(sp[:,P+h].sum()-.25)))
    return sp

class Net:
    def __init__(self,seed,mode):
        r=np.random.default_rng(seed+1001);self.mode=mode
        self.wi=r.uniform(.35,1.5,(H,P)).astype(np.float32);self.wo=r.uniform(.01,.04,(P,H)).astype(np.float32);self.theta=np.zeros(H,np.float32)
    def run(self,seq,dt=1.,learn=False):
        x=np.zeros((round(220/dt),P),np.float32)
        for t,c in seq:x[round(t/dt):round(t/dt)+round(5/dt),c]=8
        return simulate(x,self.wi,self.wo,self.theta,learn and self.mode!='fixed',self.mode!='uncompetitive',self.mode in ('adaptive','shuffled','no_trace'),0. if self.mode=='no_trace' else 75.,dt)

def trial(seed,mode,dt):
    rng=np.random.default_rng(seed);p=rng.permutation(P)
    patterns=[(p[0],p[1],p[2]),(p[0],p[3],p[4]),(p[5],p[1],p[4]),(p[5],p[3],p[2])]
    net=Net(seed,mode);ports=np.array([p[2],p[4]]);stages=[];train_log=[]
    for k in range(2):
        if k:
            seq=[a for a in patterns for _ in range(128)];rng.shuffle(seq)
            outcomes=np.array([row[2] for row in seq]);rng.shuffle(outcomes)
            for i,(a,b,c) in enumerate(seq):
                if mode=='shuffled':c=outcomes[i]
                gap=float(rng.choice((35,40,45)));s=net.run([(0,a),(gap,b),(gap*2,c)],dt,True)
                train_log.append(dict(a=int(a),b=int(b),c=int(c),gap=gap,spikes=np.argwhere(s).tolist()))
        rows=[]
        for gap in (30.,40.,50.):
            for a,b,c in patterns:
                for kind,events in [('both',[(0,a),(gap,b)]),('first',[(0,a)]),('middle',[(gap,b)])]:
                    s=net.run(events,dt);lo=gap+15;hi=2*gap+30;pred=choose(s,ports,dt,lo,hi)
                    early=bool(s[:round(lo/dt),ports].any());rows.append(dict(kind=kind,a=int(a),b=int(b),c=int(c),gap=gap,pred=pred,early=early,hidden=np.flatnonzero(s[:round(lo/dt),P:].sum(axis=0)).tolist(),spikes=np.argwhere(s).tolist()))
        metrics={}
        for kind in ('both','first','middle'):
            rr=[x for x in rows if x['kind']==kind];metrics[kind]=dict(total=len(rr),correct=sum(x['pred']==x['c'] and not x['early'] for x in rr),unique=sum(x['pred']!=-1 for x in rr),early=sum(x['early'] for x in rr))
        stages.append(dict(stage=k,metrics=metrics,raw=rows,wi=net.wi.tolist(),wo=net.wo.tolist(),theta=net.theta.tolist()))
    return dict(seed=seed,mode=mode,dt=dt,patterns=[[int(i) for i in z] for z in patterns],stages=stages,training=train_log)

