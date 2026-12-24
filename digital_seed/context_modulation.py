"""Endogenous cell-local modulation of outgoing/incoming plasticity."""
import numpy as np
from .context_selectivity import Selective,simulate,P,H
from .context_capacity import patterns
from .context_sequence import choose
from .context_coverage import GAPS
SEEDS=tuple(range(20270771,20270783))
MODES=('baseline','constant','pre','post','resource','shuffled')

class Modulated(Selective):
    def __init__(self,seed,mode):
        super().__init__(seed,mode)
        self.activity=np.zeros(P+H,np.float32)
        self.resource=np.ones(H,np.float32)
        self.total_spikes=0;self.total_change=0.
    def run(self,seq,dt=1.,learn=False):
        x=np.zeros((round(250/dt),P),np.float32)
        for t,c in seq:x[round(t/dt):round(t/dt)+round(5/dt),c]=8
        rate=np.ones_like(self.wo)
        if self.mode=='constant':rate*=.5
        elif self.mode=='pre':rate*=1/(1+4*self.activity[P:])[None,:]
        elif self.mode=='post':rate*=1/(1+4*self.activity[:P])[:,None]
        elif self.mode in ('resource','shuffled'):rate*=self.resource[None,:]
        old=self.wo.copy() if learn else None
        s=simulate(x,self.wi,self.wo,self.theta,learn,True,False,75.,dt,rate,self.inh,False,True,False)
        if learn:
            act=np.minimum(1.,s.sum(axis=0))
            self.theta=np.clip(.995*self.theta+.035*(act[P:]-.25),-.35,.8)
            self.wo*=np.minimum(1.,6./np.maximum(1e-9,self.wo.sum(axis=0)))[None,:]
            self.activity=.98*self.activity+.02*act
            self.resource=np.clip(self.resource+.015*(1-self.resource)-.03*act[P:],.15,1.)
            self.total_spikes+=int(s.sum());self.total_change+=float(np.abs(self.wo-old).sum())
        return s

def trial(seed,mode,dt):
    rng=np.random.default_rng(seed+20000);g=patterns(seed)
    n=Modulated(seed,mode)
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
        stages.append(dict(stage=stage,per=per,raw=rows,reuse=len(reuse),shared=sorted(reuse),used=len(union),single=sum(r['pred']!=-1 for r in rows if r['kind']!='both'),wo=n.wo.tolist(),theta=n.theta.tolist(),weak=int(np.sum(n.wo<.05)),activity=n.activity.tolist(),resource=n.resource.tolist(),total_spikes=n.total_spikes,total_change=n.total_change))
    eval_at(0)
    for k in range(3):
        c=g[0] if mode=='repeat' else g[k]
        seq=[v for v in c for _ in range(128)];rng.shuffle(seq);outcomes=np.array([v[2] for v in seq]);rng.shuffle(outcomes)
        for i,(a,b,z) in enumerate(seq):
            if mode=='shuffled':z=int(outcomes[i])
            gap=float(rng.choice((35,40,45)));s=n.run([(0,a),(gap,b),(gap*2,z)],dt,True)
            history.append(dict(stage=k,a=a,b=b,c=z,gap=gap,spikes=np.argwhere(s).tolist()))
        eval_at(k+1)
    return dict(seed=seed,mode=mode,dt=dt,patterns=g,stages=stages,training=history)
