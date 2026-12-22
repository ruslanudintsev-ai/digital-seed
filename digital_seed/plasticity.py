"""Local event-timing plasticity; no task labels, optimizers or learned priors."""
from math import exp
from .synapse import Network

class PairRule:
    """All-to-all exponential traces; a simultaneous pair contributes zero.

    Exact timestamp groups are handled using past-only traces. Each update is
    bounded either by soft distance-to-bound factors or hard clipping.
    """
    def __init__(self,weight,rule='stdp',soft=True,maximum=500.,a_plus=30.,a_minus=36.,tau=20.):
        if rule not in ('stdp','hebb','fixed') or not 0<=weight<=maximum<=500 or min(a_plus,a_minus,tau)<=0:raise ValueError('invalid plasticity configuration')
        self.w=float(weight);self.rule=rule;self.soft=soft;self.maximum=maximum;self.ap=a_plus;self.am=a_minus;self.tau=tau;self.pre=[];self.post=[];self.log=[];self.time=-1.
    def event(self,kind,t):
        if kind not in ('pre','post') or t<self.time-1e-9:raise ValueError('invalid event order')
        self.time=max(self.time,t);self.pre=[x for x in self.pre if t-x<=20*self.tau];self.post=[x for x in self.post if t-x<=20*self.tau]
        past=self.post if kind=='pre' else self.pre
        trace=sum(exp(-(t-x)/self.tau) for x in past if t-x>1e-9)
        delta=0.
        if self.rule!='fixed':
            positive=kind=='post' or self.rule=='hebb';factor=(1-self.w/self.maximum if positive else self.w/self.maximum) if self.soft else 1.
            delta=(self.ap if positive else -self.am)*factor*trace
        old=self.w;self.w=max(0.,min(self.maximum,self.w+delta));self.log.append({'t_ms':t,'event':kind,'before':old,'after':self.w,'raw_delta':delta});(self.pre if kind=='pre' else self.post).append(t)

class PlasticNetwork(Network):
    def __init__(self,n,edges,dt=.05,*,rule='stdp',soft=True,recurrent=False):
        self.rules=[PairRule(e.weight_pa,rule,soft) if e.weight_pa>=0 else None for e in edges];self.learning=True
        super().__init__(n,edges,dt,recurrent=recurrent)
    def _weight(self,idx):
        r=self.rules[idx];return r.w if r else self.edges[idx].weight_pa
    def _transmits(self,idx):
        return bool(self.learning and self.rules[idx] and self.rules[idx].rule!="fixed") or super()._transmits(idx)
    def _pre(self,idx,t):
        if self.learning and self.rules[idx]:self.rules[idx].event('pre',t)
    def _posts(self,events):
        if not self.learning:return
        for t,i in events:
            for j,e in enumerate(self.edges):
                if e.target==i and self.rules[j]:self.rules[j].event('post',t)
    def sample(self):
        s=super().sample();s['weight_pa']=[self._weight(i) for i in range(len(self.edges))];return s
    def snapshot(self):
        return {**super().snapshot(),'weights_pa':[self._weight(i) for i in range(len(self.edges))],'updates':[r.log if r else [] for r in self.rules]}
