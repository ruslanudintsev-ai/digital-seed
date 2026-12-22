"""DS-E005-B: inhibition and reduced synaptic time constant."""
from .memory import *
from .plasticity import PairRule

SEEDS_B=(20261224,20261225)
MODES_B=('hebb','fixed','sequential')
CYCLES_B=40

def design_b(seed):
    patterns,e=design(seed)
    edges=[Edge(x.source,x.target,x.weight_pa,5,8) for x in e]
    edges += [Edge(i,6,250,5,10) for i in range(N)]
    edges += [Edge(6,i,-300,8,8) for i in range(N)]
    return patterns,edges

def build_b(seed,mode,dt):
    _,edges=design_b(seed)
    net=PlasticNetwork(7,edges,dt,rule='hebb' if mode=='sequential' else mode,recurrent=True)
    for j,e in enumerate(edges):
        if e.target==6:net.rules[j]=PairRule(e.weight_pa,'fixed')
        elif e.source!=6:net.rules[j]=PairRule(e.weight_pa,'fixed' if mode=='fixed' else 'hebb',a_plus=15)
    return net

def drive(nodes):return stimulus(nodes)+[0.]
def exposure_b(net,pattern,sequential=False):
    for x in [(i,) for i in pattern] if sequential else [pattern]:
        net.run(12,drive(x)).run(88,[0.]*7)
    return net
def probe_b(net,cue):
    edges=[Edge(e.source,e.target,w,e.delay_ms,e.tau_ms) for e,w in zip(net.edges,weights(net))]
    return Network(7,edges,net.dt,recurrent=True).run(12,drive(cue)).run(88,[0.]*7)
def score_b(net,target,cue):
    active={i for i in range(N) if net.spikes[i]}
    missing=set(target)-set(cue)
    return {'active':sorted(active),'missing_recalled':len(missing&active),'missing_total':len(missing),
            'extra':sorted(active-set(target)),'exact':active==set(target),'spikes':net.spikes}
