"""Three hidden contexts, six sensory cues, three outcomes; evaluator-only oracle."""
import sys,json,math
from pathlib import Path
import numpy as np
K=3;X=6;Y=3
def generate(seed,n,identifiable=True):
    rng=np.random.default_rng(seed)
    # Each latent state's mapping balances outcomes. Every cue has a different
    # preferred outcome in each context. Randomize cue and outcome labels per seed.
    base=np.array([0,0,1,1,2,2]); rng.shuffle(base)
    perm=rng.permutation(Y); offsets=rng.permutation(K)
    masks=np.array([perm[(base+c)%Y] for c in offsets])
    # All contexts have identical chance of a correct, stochastic outcome.
    prob=np.full((K,X,Y),.1)
    for c in range(K):
        prob[c,np.arange(X),masks[c]]=.8
    if not identifiable:prob[:]=1/Y
    cue=rng.integers(X,size=n);ctx=np.empty(n,dtype=int);out=np.empty(n,dtype=int);ctx[0]=rng.integers(K)
    for t in range(n):
        if t:
            old=ctx[t-1];ctx[t]=old
            if rng.random()<.01:ctx[t]=rng.choice([c for c in range(K) if c!=old])
        out[t]=rng.choice(Y,p=prob[ctx[t],cue[t]])
    return cue,ctx,out,prob
def score(p,y):
    p=np.asarray(p);mx=p.max();ties=np.flatnonzero(p==mx)
    return (float(y in ties)/len(ties),-math.log(max(float(p[y]),1e-12)))
def evaluate(cue,ctx,out,prob):
    K,X,Y=prob.shape
    pctx=np.ones(K)/K;counts=np.ones((X,Y));local={a:np.ones((X,Y))/Y for a in (.01,.03,.1,.3)}
    methods=['chance','shared_counts','known_filter','known_oracle','learned_oracle']+[f'recency_{a}' for a in local]
    recorded={k:[] for k in methods};learned=np.ones((K,X,Y));decode=[];switches=np.flatnonzero(np.diff(ctx))+1
    for x,c,y in zip(cue,ctx,out):
        prior=pctx*.99+(1-pctx)*.005
        dist={'chance':np.ones(Y)/Y,'shared_counts':counts[x]/counts[x].sum(),'known_filter':prior@prob[:,x,:],'known_oracle':prob[c,x],'learned_oracle':learned[c,x]/learned[c,x].sum()}
        dist.update({f'recency_{a}':table[x].copy() for a,table in local.items()})
        for k,v in dist.items():recorded[k].append(score(v,y))
        pctx=prior*prob[:,x,y];pctx/=pctx.sum();ties=np.flatnonzero(pctx==pctx.max())
        decode.append(float(c in ties)/len(ties))
        counts[x,y]+=1;learned[c,x,y]+=1
        for a,table in local.items():
            table[x]*=1-a;table[x,y]+=a
    # age since switch: non-overlapping bins, no double counting close switches.
    age=np.arange(len(ctx))-np.maximum.accumulate(np.where(np.r_[True,np.diff(ctx)!=0],np.arange(len(ctx)),0))
    visits=np.zeros(len(ctx),int);seen=set();visit=0
    for i,c in enumerate(ctx):
        if i==0 or c!=ctx[i-1]:visit=int(c in seen);seen.add(c)
        visits[i]=visit
    result={}
    for k,r in recorded.items():
        a=np.asarray(r);result[k]=dict(accuracy=float(a[:,0].mean()),logloss=float(a[:,1].mean()),return_first5=float(a[(visits==1)&(age<5),0].mean()),return_late=float(a[(visits==1)&(age>=20),0].mean()))
    return dict(metrics=result,filter_context_accuracy=float(np.mean(decode)),switches=len(switches))
def main():
    seeds=[300007,300017,300023,300043,300073,300089,300109,300119,300137,300149];rows=[]
    for ident in (True,False):
        for seed in seeds:
            x,c,y,p=generate(seed,10000,ident);r=evaluate(x,c,y,p)
            rows.append(dict(seed=seed,identifiable=ident,**r))
    summary={}
    for ident in (True,False):
        rr=[r for r in rows if r['identifiable']==ident]
        summary[str(ident)]={k:{m:float(np.mean([r['metrics'][k][m] for r in rr])) for m in rr[0]['metrics'][k]} for k in rr[0]['metrics']}
        summary[str(ident)]['context_decode']=float(np.mean([r['filter_context_accuracy'] for r in rr]))
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='Environment solvability only, no Digital Seed learning. Cue identity is observable, hidden context is never exposed except privileged oracles. Known filter knows mapping probabilities and transition rate; learned oracle receives labels but learns mappings online. Per-cue recency stores X*Y probabilities. Random mapping is a cyclic permutation, balanced across outcomes and contexts. Controls not proof of general context recognition.',rows=rows,summary=summary),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
