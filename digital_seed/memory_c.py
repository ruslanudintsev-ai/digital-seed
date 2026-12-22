"""DS-E005-C: a local incoming-weight budget limits positive feedback."""
from .memory_b import *
SEEDS_C=(20261226,20261227)
DT_C=(.1,.05)
BUDGET=1000.

def build_c(seed,mode,dt):
    net=build_b(seed,mode,dt)
    net.scaling=[]
    return net

def exposure_c(net,pattern,sequential=False):
    exposure_b(net,pattern,sequential)
    # No target, pattern identity or reward enters scaling; a cell sees its own incoming weights.
    for j in range(N):
        rs=[(k,net.rules[k]) for k,e in enumerate(net.edges) if e.target==j and e.source<N]
        total=sum(r.w for _,r in rs)
        if total>BUDGET:
            for k,r in rs:
                old=r.w;r.w*=BUDGET/total
                net.scaling.append({'t_ms':net.time,'edge':k,'before':old,'after':r.w})
    net.rows[-1]=net.sample()
    return net
