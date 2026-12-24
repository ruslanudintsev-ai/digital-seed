"""Study coverage via local homeostatic threshold, normalization, and varied timing."""
import numpy as np
from .context_competition import simulate,Net,P,H
from .context_sequence import choose
SEEDS=tuple(range(20270611,20270623))
MODES=('baseline','threshold','synaptic','both','varied','both_varied','shuffled')
GAPS=(25.,30.,40.,50.,55.)

class Covered(Net):
    def __init__(self,seed,mode):
        super().__init__(seed,mode);self.freq=np.full(H,.25,np.float32)
    def run(self,seq,dt=1.,learn=False):
        x=np.zeros((round(250/dt),P),np.float32)
        for t,c in seq:x[round(t/dt):round(t/dt)+round(5/dt),c]=8
        s=simulate(x,self.wi,self.wo,self.theta,learn,True,False,75.,dt)
        if learn:
            # Distinct mechanisms: intrinsic threshold and local afferent scale
            # from the neuron's own recent firing, no label or winner map.
            act=np.minimum(1.,s[:,P:].sum(axis=0))
            self.freq=.98*self.freq+.02*act
            if self.mode in ('threshold','both','both_varied','shuffled'):
                self.theta=np.clip(.995*self.theta+.035*(act-.25),-.35,.8)
            if self.mode in ('synaptic','both','both_varied','shuffled'):
                self.wi*=np.exp(.025*(.25-self.freq))[:,None]
                self.wi=np.clip(self.wi,.15,2.5)
        return s

def trial(seed,mode,dt):
    rng=np.random.default_rng(seed);p=rng.permutation(P)
    g=[(p[0],p[1],p[2]),(p[0],p[3],p[4]),(p[5],p[1],p[4]),(p[5],p[3],p[2])]
    n=Covered(seed,mode);ports=np.array([p[2],p[4]]);stages=[];history=[]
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
        stages.append(dict(experience=k,metrics=metrics,coverage=coverage,raw=raw,wi=n.wi.tolist(),wo=n.wo.tolist(),theta=n.theta.tolist(),freq=n.freq.tolist()))
    eval_at(0)
    seq=[a for a in g for _ in range(256)];rng.shuffle(seq);outcomes=np.array([a[2] for a in seq]);rng.shuffle(outcomes)
    for i,(a,b,c) in enumerate(seq):
        if mode=='shuffled':c=outcomes[i]
        gap=float(rng.choice((30,35,40,45,50) if mode in ('varied','both_varied','shuffled') else (35,40,45)))
        s=n.run([(0,a),(gap,b),(gap*2,c)],dt,True)
        history.append(dict(a=int(a),b=int(b),c=int(c),gap=gap,spikes=np.argwhere(s).tolist()))
        if i+1 in (128,512,1024):eval_at(i+1)
    return dict(seed=seed,mode=mode,dt=dt,patterns=[[int(i) for i in z] for z in g],stages=stages,training=history)

