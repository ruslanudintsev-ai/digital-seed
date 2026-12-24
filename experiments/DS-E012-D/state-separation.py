"""Frozen state diagnostics; evaluator-only readouts across independent histories."""
import json, importlib.util, sys
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'DS-E012-B'/'frozen-recall-pilot.py'
s=importlib.util.spec_from_file_location('base',p);b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
N,X,Y=b.N,b.X,b.Y
LENGTHS=(5,20,40,100)

def histories(prob,seed,n=80):
    rng=np.random.default_rng(seed);c=np.repeat(np.arange(3),n);rng.shuffle(c)
    x=rng.integers(X,size=(len(c),max(LENGTHS)))
    u=rng.random(x.shape);py=prob[c[:,None],x];y=(u[...,None]>np.cumsum(py,axis=-1)[...,:-1]).sum(axis=-1)
    return c,x,y

def features(net,seq,proj):
    c,x,y=seq;rows=len(c);r=np.zeros((rows,N));th=np.zeros_like(r);pair=np.zeros_like(r);add=np.zeros_like(r);out={}
    for j in range(x.shape[1]):
        inp=np.concatenate((np.eye(X)[x[:,j]],np.eye(Y)[y[:,j]]),axis=1)
        z=inp@net.U.T-th+(r@net.W.T if net.mode!='leak' else 0)
        r=.85*r+.15/(1+np.exp(-np.clip(z,-30,30)));th=np.clip(th+.005*(r-.2),-3,3)
        pair=.85*pair+.15*proj[x[:,j]*Y+y[:,j]]
        add=.85*add+.15*(inp@net.U.T)
        if j+1 in LENGTHS:out[j+1]={'hidden':r.copy(),'additive':add.copy(),'pair_projection':pair.copy()}
    return out

def compare(A,ca,B,cb):
    # Train decoder only on evaluator histories; never modify learner.
    m=A.mean(axis=0);std=A.std(axis=0);std=np.maximum(std,1e-8)
    A=(A-m)/std;B=(B-m)/std
    cent=np.array([A[ca==c].mean(axis=0) for c in range(3)])
    dist=((B[:,None,:]-cent)**2).sum(axis=2)
    between=np.mean([np.linalg.norm(cent[i]-cent[j])**2 for i in range(3) for j in range(i)])
    within=np.mean(np.sum((B-cent[cb])**2,axis=1))
    A1=np.c_[A,np.ones(len(A))];B1=np.c_[B,np.ones(len(B))]
    w=np.linalg.solve(A1.T@A1+np.eye(N+1),A1.T@np.eye(3)[ca])
    return dict(centroid=float(np.mean(dist.argmin(axis=1)==cb)),ridge=float(np.mean((B1@w).argmax(axis=1)==cb)),separation=float(between/max(within,1e-12)))

def main():
    seeds=[420001,420011,420023,420037,420047,420061,420071,420089,420103,420121];rows=[]
    for seed in seeds:
        x,c,y,p=b.env.generate(seed,10000,True);proj=np.random.default_rng(seed+76).normal(size=(X*Y,N))/np.sqrt(N)
        # Different evaluator histories for train and test, kept identical across conditions.
        h=[histories(p,seed+i) for i in (100000,200000)]
        null=np.full_like(p,1/3);hn=[histories(null,seed+i) for i in (100000,200000)]
        for mode in ('leak','fixed','hebb'):
            net=b.Net(seed,mode)
            for t in (0,10000):
                if t:
                    for xx,yy in zip(x,y):net.update(xx,yy)
                digest=net.digest()
                for signal,sets in [('identifiable',h),('null',hn)]:
                    fa,fb=(features(net,seq,proj) for seq in sets)
                    for n in LENGTHS:
                        for k in fa[n]:
                            rows.append(dict(seed=seed,mode=mode,step=t,signal=signal,length=n,feature=k,**compare(fa[n][k],sets[0][0],fb[n][k],sets[1][0])))
                assert net.digest()==digest
            print(seed,mode,flush=True)
    summary=[]
    for signal in ('identifiable','null'):
        for t in (0,10000):
            for mode in ('leak','fixed','hebb'):
                for n in LENGTHS:
                    for k in ('hidden','additive','pair_projection'):
                        rr=[r for r in rows if (r['signal'],r['step'],r['mode'],r['length'],r['feature'])==(signal,t,mode,n,k)]
                        summary.append(dict(signal=signal,step=t,mode=mode,length=n,feature=k,**{m:float(np.mean([r[m] for r in rr])) for m in ('centroid','ridge','separation')}))
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='Evaluator-only supervised decoders on disjoint generated histories with true context fixed throughout each history. Not online inference. Frozen weights; fresh dynamic state. Pair projection is an engineered non-neural conjunctive control, not a proposed architecture. Additive control receives same learned U without sigmoid, recurrence or adaptation. All 12 features. Ten seeds reused from E012-C fresh group; not independent model selection. Chance 1/3.',rows=rows,summary=summary),indent=2,allow_nan=False))
    for r in summary:
        if r['length']==40 and r['step']==10000: print(r)
if __name__=='__main__':main()
