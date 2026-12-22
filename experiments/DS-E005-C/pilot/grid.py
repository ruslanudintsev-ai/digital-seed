from digital_seed.memory_b import *
from digital_seed.plasticity import PairRule
import itertools
for cap,inh,amp,tau,limit in [(500,300,15,8,850),(500,300,15,8,1000),(500,300,15,8,1150),(400,500,30,12,1000),(400,500,30,12,1150)]:
    p,e=design(12345)
    es=[Edge(x.source,x.target,x.weight_pa,5,tau) for x in e]+[Edge(i,6,250,5,10) for i in range(6)]+[Edge(6,i,-inh,8,8) for i in range(6)]
    n=PlasticNetwork(7,es,.1,rule='hebb',recurrent=True)
    for j,ed in enumerate(es):
        if ed.target==6:n.rules[j]=PairRule(ed.weight_pa,'fixed')
        elif ed.source!=6:n.rules[j]=PairRule(ed.weight_pa,'hebb',maximum=cap,a_plus=amp)
    def train(pattern):
        exposure_b(n,pattern)
        for j in range(6):
            rs=[n.rules[k] for k,ed in enumerate(es) if ed.target==j and ed.source!=6]
            total=sum(r.w for r in rs)
            if total>limit:
                for r in rs:r.w*=limit/total
        n.rows=[n.sample()];n.inputs.clear()
    def hits(k):
        return sum(score_b(probe_b(n,[i for i in p[k] if i!=j]),p[k],[])['exact'] for j in p[k])
    try:
        arr=[]
        for k in ('A','B','C'):
            for _ in range(40):train(p[k])
            arr.append([hits(k) for k in ('A','B','C')])
        print(cap,inh,amp,tau,limit,arr,flush=True)
    except Exception as e:print(cap,inh,amp,tau,limit,'STOP',e,flush=True)
