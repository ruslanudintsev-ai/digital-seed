"""Sequential feature-combination pilot, inspired by ALL; not a reproduction of new biology."""
import itertools,json,sys
from pathlib import Path
import numpy as np
from numba import njit
MODES=('single_ALL','global_ALL','local_ALL','local_competition','local_recovery','no_anneal')
PAIRS=list(itertools.combinations(range(4),2)); PATTERNS=[()]+[(i,) for i in range(4)]+PAIRS
N=25500
@njit
def activation(z):return max(0.,(1/(1+np.exp(-10*(z-.5)))-.1)/.9)
@njit
def learn(w,eta,x,mode):
    for row in x:
        f=np.zeros(len(eta))
        for j in range(len(eta)):f[j]=activation(np.dot(w[j],row))
        # Generic winner from local branch activation, no context or category label.
        winner=np.argmax(f)
        if mode==3 or mode==4:
            # Early unresponsive branches are distinguished by raw drive, not their clipped response.
            winner=np.argmax(w@row)
        for j in range(len(eta)):
            if (mode==3 or mode==4) and j!=winner:continue
            w[j]+=eta[j]*row
            if mode!=5:
                fref=np.max(f) if mode==1 else f[j]
                eta[j]*=1-.1/(1+np.exp(-100*(fref-.7)))
                if mode==4:eta[j]=max(eta[j],1e-7)
    return w,eta

def stream(seed,pair):
    rng=np.random.default_rng(seed);c=rng.random(N);x=np.zeros((N,4));a,b=pair
    x[:,a]=np.maximum(0,rng.normal(1,.1,N))*(c<=.5882)
    x[:,b]=np.maximum(0,rng.normal(1.2,.1,N))*(c>=.4118)
    return x

def testset(seed):
    rng=np.random.default_rng(seed);sets=[]
    for pat in PATTERNS:
        x=np.zeros((512,4));
        for k in pat:x[:,k]=np.maximum(0,rng.normal(1.1,.1,512))
        sets.append(x)
    return np.array(sets)

def measure(w,eta,sets,pairA,pairB):
    z=sets@w.T;r=np.maximum(0,(1/(1+np.exp(np.clip(-10*(z-.5),-700,700)))-.1)/.9)
    branch=(r>.5).mean(axis=1);rate=(r.max(axis=2)>.5).mean(axis=1)
    a=PATTERNS.index(pairA);b=PATTERNS.index(pairB);neg=[i for i in range(len(PATTERNS)) if i not in (a,b)]
    specs=[]
    for j in range(len(w)):
        specs.append([float(branch[a,j]),float(branch[b,j]),float(branch[neg,j].max())])
    return dict(A=float(rate[a]),B=float(rate[b]),other_fp=float(rate[neg].mean()),worst_other_fp=float(rate[neg].max()),singles_fp=float(rate[1:5].mean()),both_balanced=float((.5*(rate[a]+rate[b])+1-rate[neg].mean())/2),rates=rate.tolist(),branches=specs,eta=eta.tolist(),weights=w.tolist())

def main():
    rows=[]
    for seed in range(610001,610021):
        rng=np.random.default_rng(seed);p=rng.permutation(4).tolist();A=tuple(sorted(p[:2]));
        for family in ('disjoint','overlap'):
            B=tuple(sorted(p[2:] if family=='disjoint' else p[1:3]));xA=stream(seed+700,A);xB=stream(seed+800,B);xR=stream(seed+900,A);sets=testset(seed+1000)
            # Same initial weights for four-branch conditions; one-row original comparator.
            initial=np.random.default_rng(seed+2000).uniform(.0008,.0012,(4,4))
            for m,mode in enumerate(MODES):
                w=initial[:1].copy() if m==0 else initial.copy();eta=np.full(len(w),.0005);check=[]
                for stage,x in [('A',xA),('B',xB),('return_A',xR)]:
                    w,eta=learn(w,eta,x,m);assert np.isfinite(w).all() and np.isfinite(eta).all()
                    check.append(dict(stage=stage,**measure(w,eta,sets,A,B)))
                rows.append(dict(seed=seed,family=family,mode=mode,pairA=A,pairB=B,checkpoints=check))
        print(seed,flush=True)
    summary={}
    for family in ('disjoint','overlap'):
        summary[family]={}
        for mode in MODES:
            rr=[r for r in rows if (r['family'],r['mode'])==(family,mode)];summary[family][mode]=[{k:float(np.mean([r['checkpoints'][j][k] for r in rr])) for k in ('A','B','other_fp','worst_other_fp','singles_fp','both_balanced')} for j in range(3)]
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='New sequential diagnostic, four raw positive channels, 25500 observations each A/B/A. Pair identity randomized; no labels received by learner. Four-branch model 16 weights, one-branch ALL comparator 4. Global ALL anneals all branches using max response; local anneals individually; competitive only highest raw-drive branch learns; recovery is eta floor 1e-7 not physiological metaplasticity. All branches unrestricted inputs; evaluator max readout is engineered, not learned. Tests include silence, all singles and all pairs. No biological/novelty claim.',patterns=PATTERNS,rows=rows,summary=summary),indent=2,allow_nan=False));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
