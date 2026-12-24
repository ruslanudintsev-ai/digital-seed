"""Generic nonlinear local temporal summation, not hardcoded event combinations."""
import numpy as np
from .context_sequence import choose
from numba import njit
SEEDS=(20270521,20270522,20270523,20270524,20270525,20270526)
MODES=('fixed','local','no_trace')
INPUTS=12;HIDDEN=12;N=24

@njit(cache=True,fastmath=False)
def simulate(x,wi,wo,learn,tau,dt):
    steps=len(x);sp=np.zeros((steps,N),np.float32)
    trace=np.zeros(INPUTS,np.float32);elig=np.zeros(HIDDEN,np.float32)
    v=np.zeros(N,np.float32);cur=np.zeros(INPUTS,np.float32);ref=np.zeros(N,np.int16)
    ring=np.zeros((round(35/dt)+1,HIDDEN),np.float32);a=np.exp(-dt/12);b=np.exp(-dt/6);d=np.exp(-dt/tau) if tau>0 else 0.;e=np.exp(-dt/40)
    for t in range(steps):
        arr=ring[t%len(ring)].copy();ring[t%len(ring)]=0
        trace*=d;elig*=e
        for j in range(INPUTS):
            drive=np.float32(0)
            for i in range(HIDDEN):drive+=wo[j,i]*arr[i]
            cur[j]=cur[j]*b+drive
            v[j]=v[j]*a+(1-a)*(cur[j]+x[t,j])
            if ref[j]>0:v[j]=0;ref[j]-=1
            if v[j]>=1:
                sp[t,j]=1;v[j]=0;ref[j]=round(8/dt)
        # Generic temporal coincidence: a current sensory spike is required,
        # summed local residual drive excludes the current port itself.
        for h in range(HIDDEN):
            drive=np.float32(0)
            for j in range(INPUTS):
                if sp[t,j] and x[t,j]>0:
                    residual=np.float32(0)
                    for i in range(INPUTS):
                        if i!=j:residual+=wi[h,i]*trace[i]
                    drive+=wi[h,j]*residual
            v[INPUTS+h]=v[INPUTS+h]*a+drive
            if ref[INPUTS+h]>0:v[INPUTS+h]=0;ref[INPUTS+h]-=1
            if v[INPUTS+h]>=.7:
                sp[t,INPUTS+h]=1;v[INPUTS+h]=0;ref[INPUTS+h]=round(8/dt)
        if learn:
            for j in range(INPUTS):
                if sp[t,j]:
                    for h in range(HIDDEN):
                        wo[j,h]=min(5.,max(0.,wo[j,h]+.10*elig[h]*(5-wo[j,h])))
            # Local presynaptic competition and decay on recent hidden activity; no teacher labels.
            for j in range(INPUTS):
                if sp[t,j] and x[t,j]==0:
                    for h in range(HIDDEN):wo[j,h]=max(0.,wo[j,h]-.01*elig[h]*wo[j,h])
        for j in range(INPUTS):
            if sp[t,j] and x[t,j]>0:trace[j]=1
        for h in range(HIDDEN):elig[h]+=sp[t,INPUTS+h]
        ring[(t+round(35/dt))%len(ring)]+=sp[t,INPUTS:]
    return sp

class Net:
    def __init__(self,seed,mode):
        r=np.random.default_rng(seed+1001);self.mode=mode
        self.wi=r.uniform(.35,1.5,(HIDDEN,INPUTS)).astype(np.float32)
        self.wo=r.uniform(.01,.04,(INPUTS,HIDDEN)).astype(np.float32)
    def run(self,seq,dt=1.,learn=False):
        x=np.zeros((round(220/dt),INPUTS),np.float32)
        for t,c in seq:x[round(t/dt):round(t/dt)+round(5/dt),c]=8
        return simulate(x,self.wi,self.wo,learn and self.mode!='fixed',0. if self.mode=='no_trace' else 75.,dt)

def trial(seed,mode,dt):
    r=np.random.default_rng(seed);p=r.permutation(INPUTS)
    # Crossed order creates context necessity: each first event predicts two different outcomes.
    groups=[[(p[0],p[1],p[2]),(p[0],p[3],p[4]),(p[5],p[1],p[4]),(p[5],p[3],p[2])]]
    net=Net(seed,mode);g=groups[0];ports=np.array([p[2],p[4]]);stages=[]
    for k in range(2):
        if k:
            seq=[a for a in g for _ in range(96)];r.shuffle(seq)
            for a,b,c in seq:
                gap=float(r.choice((35,40,45)));net.run([(0,a),(gap,b),(2*gap,c)],dt,True)
        rows=[]
        for gap in (30.,40.,50.):
            for a,b,c in g:
                for kind,events in [('both',[(0,a),(gap,b)]),('first',[(0,a)]),('middle',[(gap,b)])]:
                    s=net.run(events,dt);lo=gap+15;hi=2*gap+30;pred=choose(s,ports,dt,lo,hi)
                    early=bool(s[:round(lo/dt),ports].any());rows.append(dict(kind=kind,a=int(a),b=int(b),c=int(c),gap=gap,pred=pred,early=early,spikes=np.argwhere(s).tolist()))
        metrics={}
        for kind in ('both','first','middle'):
            rr=[x for x in rows if x['kind']==kind];metrics[kind]=dict(total=len(rr),correct=sum(x['pred']==x['c'] and not x['early'] for x in rr),unique=sum(x['pred']!=-1 for x in rr),early=sum(x['early'] for x in rr))
        stages.append(dict(stage=k,metrics=metrics,raw=rows,wi=net.wi.tolist(),wo=net.wo.tolist()))
    return dict(seed=seed,mode=mode,dt=dt,patterns=[[int(i) for i in z] for z in g],stages=stages)

