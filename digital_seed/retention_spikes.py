"""Spiking DS-E005-E: soft age-dependent allocation of local weight budget."""
from .memory_c import *
SEEDS_E=(20270101,20270102)
MODES_E=('baseline','protected','fixed')
STRENGTH=3.
def build_e(seed,mode,dt):
    n=build_b(seed,'fixed' if mode=='fixed' else 'hebb',dt)
    n.scaling=[];n.maturity=[0.]*30;n.mode_e=mode
    return n
def exposure_e(n,p,sequential=False):
    exposure_b(n,p,sequential)
    for i,r in enumerate(n.rules[:30]):
        n.maturity[i]=.98*n.maturity[i]+.02*max(0,(r.w-200)/150)
    for j in range(6):
        ix=[k for k,e in enumerate(n.edges) if e.target==j and e.source<6]
        tot=sum(n.rules[k].w for k in ix)
        if tot>1000:
            if n.mode_e=='protected':
                for _ in range(5):
                    excess=sum(n.rules[k].w for k in ix)-1000
                    denom=sum(n.rules[k].w/(1+STRENGTH*n.maturity[k]) for k in ix)
                    if denom<=0 or excess<=1e-9:break
                    for k in ix:
                        r=n.rules[k];old=r.w
                        r.w=max(0,r.w-excess*(r.w/(1+STRENGTH*n.maturity[k]))/denom)
                        n.scaling.append(dict(t_ms=n.time,edge=k,before=old,after=r.w,maturity=n.maturity[k]))
            else:
                for k in ix:
                    r=n.rules[k];old=r.w;r.w*=1000/tot
                    n.scaling.append(dict(t_ms=n.time,edge=k,before=old,after=r.w,maturity=n.maturity[k]))
    n.rows[-1]=n.sample()
    return n
