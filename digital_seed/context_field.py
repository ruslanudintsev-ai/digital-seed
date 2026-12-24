"""Bounded local diffusive field; no centralized control in candidate modes."""
import numpy as np
from .context_selectivity import Selective,simulate,P,H
from .context_capacity import patterns
from .context_sequence import choose
from .context_coverage import GAPS
SEEDS=tuple(range(20270791,20270803))
MODES=('baseline','isolated','local','fast','mean_control','shuffled')

def neighborhood(seed):
    rng=np.random.default_rng(seed+80001)
    grid=rng.permutation(H).reshape(3,4)
    adj=np.zeros((H,4),np.int64)
    for i in range(3):
        for j in range(4):adj[grid[i,j]]=[grid[(i-1)%3,j],grid[(i+1)%3,j],grid[i,(j-1)%4],grid[i,(j+1)%4]]
    return adj

def field_step(c,act,adj,d):
    return (.98-d)*c+.02*act+d*c[adj].mean(axis=1)

class Field(Selective):
    def __init__(self,seed,mode):
        super().__init__(seed,mode)
        self.c=np.zeros(H,np.float32);self.adj=neighborhood(seed)
        self.total_spikes=0;self.total_change=0.
    def run(self,seq,dt=1.,learn=False):
        x=np.zeros((round(250/dt),P),np.float32)
        for t,k in seq:x[round(t/dt):round(t/dt)+round(5/dt),k]=8
        c=np.full(H,self.c.mean(),np.float32) if self.mode=='mean_control' else self.c
        rate=np.ones_like(self.wo) if self.mode=='baseline' else np.ones_like(self.wo)/(1+4*c[None,:])
        old=self.wo.copy() if learn else None
        s=simulate(x,self.wi,self.wo,self.theta,learn,True,False,75.,dt,rate,self.inh,False,True,False)
        if learn:
            act=np.minimum(1.,s[:,P:].sum(axis=0))
            self.theta=np.clip(.995*self.theta+.035*(act-.25),-.35,.8)
            self.wo*=np.minimum(1.,6./np.maximum(1e-9,self.wo.sum(axis=0)))[None,:]
            d=.4 if self.mode=='fast' else (.1 if self.mode in ('local','mean_control','shuffled') else 0.)
            self.c=field_step(self.c,act,self.adj,d)
            self.total_spikes+=int(s.sum());self.total_change+=float(np.abs(self.wo-old).sum())
        return s

def trial(seed,mode,dt):
    rng=np.random.default_rng(seed+20000);g=patterns(seed)
    n=Field(seed,mode)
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
        stages.append(dict(stage=stage,per=per,raw=rows,reuse=len(reuse),shared=sorted(reuse),used=len(union),single=sum(r['pred']!=-1 for r in rows if r['kind']!='both'),wo=n.wo.tolist(),theta=n.theta.tolist(),weak=int(np.sum(n.wo<.05)),field=n.c.tolist(),field_mean=float(n.c.mean()),field_std=float(n.c.std()),total_spikes=n.total_spikes,total_change=n.total_change))
    eval_at(0)
    for k in range(3):
        c=g[0] if mode=='repeat' else g[k]
        seq=[v for v in c for _ in range(128)];rng.shuffle(seq);outcomes=np.array([v[2] for v in seq]);rng.shuffle(outcomes)
        for i,(a,b,z) in enumerate(seq):
            if mode=='shuffled':z=int(outcomes[i])
            gap=float(rng.choice((35,40,45)));s=n.run([(0,a),(gap,b),(gap*2,z)],dt,True)
            history.append(dict(stage=k,a=a,b=b,c=z,gap=gap,spikes=np.argwhere(s).tolist()))
        eval_at(k+1)
    return dict(seed=seed,mode=mode,dt=dt,patterns=g,stages=stages,training=history,adjacency=n.adj.tolist())
