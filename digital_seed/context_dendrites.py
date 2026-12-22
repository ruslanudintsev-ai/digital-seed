"""Dendritic subunit experiment; same cell and contact count."""
import numpy as np
from numba import njit
from .context_competition import P,H,N,Net
from .context_sequence import choose
from .context_coverage import GAPS
SEEDS=tuple(range(20270751,20270763))
MODES=('point','linear','point_nonlinear','branch','branch_plastic','shuffled')

@njit(cache=True,fastmath=False)
def simulate(x,wi,wo,theta,learn,comp,adapt,tau,dt,rate,inh,ltd,competition,inhibition,branches,kind,branch_plastic,initial_budget):
    T=len(x);sp=np.zeros((T,N),np.float32);trace=np.zeros(P,np.float32);elig=np.zeros(H,np.float32)
    post=np.zeros(P,np.float32);prev=np.zeros(P,np.float32);pdec=np.exp(-dt/20);v=np.zeros(N,np.float32);ref=np.zeros(N,np.int16);cur=np.zeros(P,np.float32)
    ring=np.zeros((round(35/dt)+1,H),np.float32);a=np.exp(-dt/12);b=np.exp(-dt/6);dec=np.exp(-dt/tau) if tau>0 else 0.;ed=np.exp(-dt/40)
    # Inhibitory competition is abstract, same hidden count and afferent budget.
    for t in range(T):
        arr=ring[t%len(ring)].copy();ring[t%len(ring)]=0;trace*=dec;elig*=ed;post*=pdec
        for j in range(P):
            drive=np.float32(0)
            for h in range(H):drive+=wo[j,h]*arr[h]
            if inhibition:
                for k in range(P):drive-=inh[j,k]*prev[k]
            cur[j]=cur[j]*b+drive;v[j]=v[j]*a+(1-a)*(cur[j]+x[t,j])
            if ref[j]>0:v[j]=0;ref[j]-=1
            if v[j]>=1:sp[t,j]=1;v[j]=0;ref[j]=round(8/dt)
        for h in range(H):
            drive=np.float32(0)
            bd=np.zeros(3,np.float32)
            inp=np.zeros(P,np.float32)
            for j in range(P):
                if sp[t,j] and x[t,j]>0:
                    for i in range(P):
                        if i!=j:
                            q=wi[h,j]*wi[h,i]*trace[i]
                            drive+=q
                            bd[branches[h,j]]+=.5*q
                            bd[branches[h,i]]+=.5*q
                            inp[j]+=.5*q;inp[i]+=.5*q
            if kind==1:drive=bd.sum()
            elif kind==2:drive=min(2.,drive+.25*drive*drive)
            elif kind==3:
                drive=np.float32(0)
                for k in range(3):drive+=min(2.,bd[k]+.25*bd[k]*bd[k])
                drive=min(2.,drive)
            if learn and branch_plastic:
                for k in range(3):
                    if bd[k]>0:
                        for j in range(P):
                            if branches[h,j]==k:
                                wi[h,j]+= .005*min(1.,inp[j])*(1.5-wi[h,j])
                        total=np.float32(0)
                        for j in range(P):
                            if branches[h,j]==k:total+=wi[h,j]
                        for j in range(P):
                            if branches[h,j]==k:wi[h,j]*=initial_budget[h,k]/max(1e-8,total)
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
                    if ltd and arr[h]:wo[j,h]=max(0.,wo[j,h]-.035*post[j]*wo[j,h])
            if inhibition:
                for j in range(P):
                    for k in range(P):
                        if j!=k and (sp[t,j] or sp[t,k]):
                            both=sp[t,j]*max(post[k],sp[t,k])
                            single=sp[t,k]*(1-sp[t,j])
                            inh[j,k]=min(.4,max(0.,inh[j,k]+.012*both*(.4-inh[j,k])-.002*single*inh[j,k]))
        for j in range(P):
            if sp[t,j] and x[t,j]>0:trace[j]=1
            post[j]+=sp[t,j];prev[j]=sp[t,j]
        for h in range(H):elig[h]+=sp[t,P+h]
        ring[(t+round(35/dt))%len(ring)]+=sp[t,P:]
    if learn and adapt:
        for h in range(H):theta[h]=min(.8,max(0.,.99*theta[h]+.03*(sp[:,P+h].sum()-.25)))
    return sp
from .context_selectivity import Selective
from .context_capacity import patterns
import time

class Dendritic(Selective):
    def __init__(self,seed,mode):
        super().__init__(seed,mode)
        rng=np.random.default_rng(seed+40001)
        self.branches=np.array([rng.permutation(np.repeat(np.arange(3),4)) for _ in range(H)],np.int64)
        self.initial_budget=np.array([[self.wi[h,self.branches[h]==k].sum() for k in range(3)]for h in range(H)],np.float32)
    def run(self,seq,dt=1.,learn=False):
        x=np.zeros((round(250/dt),P),np.float32)
        for t,c in seq:x[round(t/dt):round(t/dt)+round(5/dt),c]=8
        kind={'point':0,'linear':1,'point_nonlinear':2,'branch':3,'branch_plastic':3,'shuffled':3}[self.mode]
        s=simulate(x,self.wi,self.wo,self.theta,learn,True,False,75.,dt,np.ones_like(self.wo),self.inh,False,True,False,self.branches,kind,self.mode in ('branch_plastic','shuffled'),self.initial_budget)
        if learn:
            act=np.minimum(1.,s[:,P:].sum(axis=0))
            self.theta=np.clip(.995*self.theta+.035*(act-.25),-.35,.8)
            self.wo*=np.minimum(1.,6./np.maximum(1e-9,self.wo.sum(axis=0)))[None,:]
        return s

def trial(seed,mode,dt):
    rng=np.random.default_rng(seed+20000);g=patterns(seed)
    start=time.perf_counter();n=Dendritic(seed,mode)
    ports=np.unique([z[2] for cohort in g for z in cohort]);stages=[];history=[]
    def eval_at(stage):
        rows=[]
        for cid,cohort in enumerate(g):
            for gap in GAPS:
                for a,b,c in cohort:
                    for kind,seq in [('both',[(0,a),(gap,b)]),('first',[(0,a)]),('middle',[(gap,b)])]:
                        s=n.run(seq,dt);lo=gap+15;hi=2*gap+30;pr=choose(s,ports,dt,lo,hi);early=bool(s[:round(lo/dt),ports].any())
                        rows.append(dict(cohort=cid,kind=kind,a=a,b=b,c=c,gap=gap,pred=int(pr),early=early,active=int(np.count_nonzero(s[round(lo/dt):round(hi/dt),ports].sum(axis=0))),hidden=np.flatnonzero(s[:round(lo/dt),P:].sum(axis=0)).tolist(),spikes=np.argwhere(s).tolist()))
        per=[]
        correct=lambda r:r['pred']==r['c'] and not r['early']
        for cid,cohort in enumerate(g):
            rr=[r for r in rows if r['cohort']==cid and r['kind']=='both']
            full=sum(all(correct(r) for r in rr if r['a']==a and r['b']==b) for a,b,c in cohort)
            hidden=set(i for r in rr if correct(r) for i in r['hidden'])
            per.append(dict(correct=sum(map(correct,rr)),total=len(rr),full=full,hidden=sorted(hidden),ambiguous=sum(r['active']>1 for r in rr),silent=sum(r['active']==0 for r in rr),wrong=sum(r['pred']!=-1 and r['pred']!=r['c'] and not r['early'] for r in rr)))
        union=set().union(*(set(v['hidden']) for v in per));reuse=set(i for i in union if sum(i in c['hidden'] for c in per)>1)
        stages.append(dict(stage=stage,per=per,raw=rows,reuse=len(reuse),shared=sorted(reuse),used=len(union),single=sum(r['pred']!=-1 for r in rows if r['kind']!='both'),wo=n.wo.tolist(),theta=n.theta.tolist(),weak=int(np.sum(n.wo<.05)),wi=n.wi.tolist()))
    eval_at(0)
    for k in range(3):
        c=g[0] if mode=='repeat' else g[k]
        seq=[v for v in c for _ in range(128)];rng.shuffle(seq);outcomes=np.array([v[2] for v in seq]);rng.shuffle(outcomes)
        for i,(a,b,z) in enumerate(seq):
            if mode=='shuffled':z=int(outcomes[i])
            gap=float(rng.choice((35,40,45)));s=n.run([(0,a),(gap,b),(gap*2,z)],dt,True)
            history.append(dict(stage=k,a=a,b=b,c=z,gap=gap,spikes=np.argwhere(s).tolist()))
        eval_at(k+1)
    return dict(seed=seed,mode=mode,dt=dt,patterns=g,stages=stages,training=history,branches=n.branches.tolist(),wall_s=time.perf_counter()-start)
