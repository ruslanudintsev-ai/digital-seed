"""DS-E005: uniform recurrent topology, local plasticity, independent frozen probes."""
import random
from .synapse import Network, Edge
from .plasticity import PlasticNetwork

N=6
SEEDS=(20261222,20261223)
MODES=('hebb','stdp','fixed','sequential')
DT=(.05,.025)
CYCLES=24
STIM=400.
DURATION=12
REST=88

def design(seed):
    rng=random.Random(seed)
    order=list(range(N));rng.shuffle(order)
    patterns={'A':tuple(order[:3]),'B':tuple(order[3:]),'C':tuple([order[0],order[1],order[3]])}
    edges=[Edge(i,j,rng.uniform(90,110),5,20) for i in range(N) for j in range(N) if i!=j]
    return patterns,edges

def stimulus(nodes):
    return [STIM if i in nodes else 0. for i in range(N)]

def build(seed,mode,dt):
    _,edges=design(seed)
    return PlasticNetwork(N,edges,dt,rule='hebb' if mode=='sequential' else mode,recurrent=True)

def exposure(net,pattern,sequential=False):
    if sequential:
        for i in pattern:net.run(12,stimulus((i,))).run(88,[0.]*N)
    else:
        net.run(DURATION,stimulus(pattern)).run(REST,[0.]*N)
    return net

def weights(net):
    return [net._weight(i) for i in range(len(net.edges))]

def frozen_probe(net,cue):
    # Dynamics and plastic traces reset. Only the actual learned weights transfer.
    edges=[Edge(e.source,e.target,w,e.delay_ms,e.tau_ms) for e,w in zip(net.edges,weights(net))]
    return Network(N,edges,net.dt,recurrent=True).run(12,stimulus(cue)).run(88,[0.]*N)

def score(probe,target,cue):
    active={i for i,s in enumerate(probe.spikes) if s}
    missing=set(target)-set(cue)
    extra=active-set(target)
    return {'active':sorted(active),'missing_recalled':len(missing & active),'missing_total':len(missing),
            'extra':sorted(extra),'exact':active==set(target),'spikes':probe.spikes}
