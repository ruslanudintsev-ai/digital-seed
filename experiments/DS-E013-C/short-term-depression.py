"""DS-E013-C: short-term depression on presynaptic input; no task IDs."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
from numba import njit
p=Path(__file__).resolve().parents[1]/'DS-E013-A'/'sequential-all.py'
s=importlib.util.spec_from_file_location('a',p);a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

# Eq.2 Tsodyks & Markram 1997, normalized by first EPSC.
@njit
def run(w,eta,x,r,U,tau,dt,old):
    q=np.exp(-dt/tau)
    n=np.zeros(2,np.int64);captured=np.zeros(2,np.int64)
    accepted=np.zeros(2,np.int64);first=np.full(2,-1,np.int64)
    for i,row in enumerate(x):
        r[:]=1-(1-r)*q
        v=row*r
        z=w@v;winner=np.argmax(z);f=a.activation(z[winner])
        pair=int(np.count_nonzero(row)>1);n[pair]+=1
        captured[pair]+=int(old[winner])
        if first[pair]<0:first[pair]=int(old[winner])
        accepted[pair]+=int(f>.5)
        # Preserve ALL update and annealing; input now delivered via depressed synapses.
        w[winner]+=eta[winner]*v
        eta[winner]*=1-.1/(1+np.exp(-100*(f-.7)))
        for j in range(len(r)):
            if row[j]>0:r[j]*=1-U
    return n,captured,accepted,first

def check():
    # Compare normalized EPSC recurrence with the published equation directly.
    for U,tau in ((.67,.8),(.55,.45)):
        for dt in (.05,.2,1.):
            r=1.;prev=U
            for _ in range(100):
                r=(1-U)*r
                r=1-(1-r)*np.exp(-dt/tau)
                prev=prev*(1-U)*np.exp(-dt/tau)+U*(1-np.exp(-dt/tau))
                assert abs(U*r-prev)<1e-14
            assert abs(r-(1-np.exp(-dt/tau))/(1-(1-U)*np.exp(-dt/tau)))<1e-12
            # Silence recovers resource but has no effect on long-term weights.
            assert 1-(1-r)*np.exp(-10*tau/tau)>.99995

def main():
    check()
    modes=[('baseline',0.,.8,.2,False)]
    for U,tau,label in ((.67,.8,'fig1B'),(.55,.45,'fig1C')):
        for dt in (.05,.2,1.):
            modes.append((f'{label}_{dt:g}s',U,tau,dt,False))
    modes += [('late_fig1B_0.05s',.67,.8,.05,True),('late_fig1B_0.2s',.67,.8,.2,True)]
    rows=[]
    for seed in range(630001,630021):
        p=np.random.default_rng(seed).permutation(4).tolist();A=tuple(sorted(p[:2]))
        initial=np.random.default_rng(seed+2000).uniform(.0008,.0012,(4,4));sets=a.testset(seed+1000)
        for family in ('disjoint','overlap'):
            B=tuple(sorted(p[2:] if family=='disjoint' else p[1:3]))
            streams=[a.stream(seed+i,pa) for i,pa in [(700,A),(800,B),(900,A)]]
            for label,U,tau,dt,late in modes:
                w=initial.copy();eta=np.full(4,.0005);r=np.ones(4);checks=[]
                old=np.zeros(4,dtype=np.bool_)
                for i,x in enumerate(streams):
                    if i==1:old=eta<1e-12
                    ww=w.copy();ee=eta.copy()
                    u=0. if late and i==0 else U
                    n,c,online,first=run(w,eta,x,r,u,tau,dt,old)
                    if u==0:
                        w0,e0=a.learn(ww,ee,x,3)
                        assert np.allclose(w,w0,rtol=0,atol=1e-12) and np.allclose(eta,e0,rtol=0,atol=1e-12)
                    assert np.isfinite(w).all() and np.isfinite(eta).all() and np.all((r>=0)&(r<=1))
                    assert (n.sum()==len(x)) and np.all(c<=n)
                    m=a.measure(w,eta,sets,A,B)
                    m.update(capture=(c/n).tolist(),first_capture=first.tolist(),online_winner_response=(online/n).tolist(),resource=r.tolist(),old=old.tolist())
                    checks.append(m)
                ch=checks[1];br=np.array(ch['branches'])
                distinct=any(i!=j and br[i,0]>=.9 and br[i,1]<=.1 and br[i,2]<=.1 and br[j,1]>=.9 and br[j,0]<=.1 and br[j,2]<=.1 for i in range(4) for j in range(4))
                rows.append(dict(seed=seed,family=family,mode=label,checks=checks,distinct=bool(distinct),pass_90_10=bool(ch['A']>=.9 and ch['B']>=.9 and ch['other_fp']<=.1)))
        print(seed,flush=True)
    summary={}
    for family in ('disjoint','overlap'):
        summary[family]={}
        for label,*_ in modes:
            rr=[r for r in rows if (r['family'],r['mode'])==(family,label)];cs=[r['checks'][1] for r in rr]
            summary[family][label]={**{k:float(np.mean([c[k] for c in cs])) for k in ('A','B','other_fp','singles_fp','both_balanced')},'old_capture_single_pair':np.mean([c['capture'] for c in cs],axis=0).tolist(),'online_single_pair':np.mean([c['online_winner_response'] for c in cs],axis=0).tolist(),'first_pair_capture':float(np.mean([c['first_capture'][1] for c in cs])),'distinct':sum(r['distinct'] for r in rr),'pass_90_10':sum(r['pass_90_10'] for r in rr),'stage_A_FP':float(np.mean([r['checks'][0]['other_fp'] for r in rr])),'return_A':float(np.mean([r['checks'][2]['A'] for r in rr])),'return_B':float(np.mean([r['checks'][2]['B'] for r in rr])),'return_FP':float(np.mean([r['checks'][2]['other_fp'] for r in rr]))}
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='Diagnostic adaptation of Tsodyks-Markram 1997 Eq2, DOI 10.1073/pnas.94.2.719. Eq2 presynaptic resource normalized to rested first EPSC; one event per nonzero channel per presentation, identical resource dynamics on all corresponding branch contacts, fixed event intervals hypothetical not fitted. All learning uses transmitted amplitude, same ALL annealing. Late modes turn depression on only after A solely as intervention. Test probes fully recovered resources and frozen weights. Not experimental physiology replication.',modes=modes,rows=rows,summary=summary),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

