from digital_seed.memory import *
from digital_seed.plasticity import PairRule
import itertools
def net7(seed,dt,cap,inh,amp,tau=20):
    p,e=design(seed)
    es=[Edge(x.source,x.target,x.weight_pa,5,tau) for x in e]+[Edge(i,6,300,2,15) for i in range(6)]+[Edge(6,i,-inh,2,15) for i in range(6)]
    net=PlasticNetwork(7,es,dt,rule='hebb',recurrent=True)
    for j,ed in enumerate(es):
        if ed.target==6:net.rules[j]=PairRule(ed.weight_pa,'fixed')
        elif ed.source!=6:net.rules[j]=PairRule(ed.weight_pa,'hebb',maximum=cap,a_plus=amp)
    return net,p
def go(net,x):
    net.run(12,stimulus(x)+[0]).run(88,[0]*7)
    net.rows=[net.sample()];net.inputs.clear()
def test(net,x):
    e=[Edge(e.source,e.target,net._weight(i),e.delay_ms,e.tau_ms) for i,e in enumerate(net.edges)]
    pr=Network(7,e,net.dt,recurrent=True).run(12,stimulus(x)+[0]).run(88,[0]*7)
    return {i for i in range(6) if pr.spikes[i]}
for cap,inh,amp,tau in itertools.product((300,400),(100,200,300),(15,),(8,12,20)):
    n,p=net7(12345,.1,cap,inh,amp,tau)
    try:
        for _ in range(24):go(n,p['A'])
        a=sum(test(n,[i for i in p['A'] if i!=j])==set(p['A']) for j in p['A'])
        for _ in range(24):go(n,p['B'])
        s=[sum(test(n,[i for i in p[k] if i!=j])==set(p[k]) for j in p[k]) for k in ('A','B')]
        print(cap,inh,amp,tau,a,s,flush=True)
    except Exception as e: print(cap,inh,amp,tau,type(e).__name__,str(e),flush=True)
