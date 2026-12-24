"""Independent implementation of Legenstein & Maass 2011 Eqs 1-6,9-12; no original code."""
import numpy as np
from numba import njit
import itertools,json,sys
from pathlib import Path
N=864; K=6
PAIRS=((0,2),(1,3),(1,4))
ALL_PAIRS=list(itertools.combinations(range(6),2))

@njit
def sim(w,u,lr,branch,rate,seconds,dt,seed,train,bsp,stabilize=True):
    # Reset fast state at start of each call; training invokes one continuous call.
    np.random.seed(seed)
    n=len(w);p=np.zeros(K);a=np.zeros(K);b=np.zeros(K)
    slow=np.zeros(n);fast=np.zeros(n);pretrace=np.zeros(n)
    last=np.full(n,-1.);est=np.full(n,10.)
    posttrace=0.;reset=0.;refract=0
    decay20=np.exp(-dt/.020);decay07=np.exp(-dt/.0007)
    decayplus=np.exp(-dt/.0168);decayminus=np.exp(-dt/.0337)
    steps=int(round(seconds/dt));persec=int(round(1/dt))
    bins=steps//persec+1
    history=np.zeros((bins,K));counts=np.zeros(bins,np.int64)
    dcounts=np.zeros((bins,K),np.int64);weight_history=np.zeros((bins,K,6))
    strength_history=np.zeros((bins,K));frozen=np.zeros((bins,K),np.int64)
    for i in range(steps):
        t=i*dt; stage=min(int(t/(seconds/len(rate))),len(rate)-1); ix=i//persec
        p[:]=0.;posttrace*=decayminus;reset*=decay20
        # Bernoulli bin approximation of Poisson, from published discretization.
        for j in range(n):
            slow[j]*=decay20;fast[j]*=decay07;pretrace[j]*=decayplus
            if np.random.random()<rate[stage,j//144]*dt:
                slow[j]+=1.;fast[j]+=1.
                if last[j]>=0:est[j]=.98*est[j]+.02/max(.005,t-last[j])
                last[j]=t
                if train:w[j]=max(0.,w[j]-lr[j]*.01*posttrace)
                pretrace[j]+=1.
            p[branch[j]]+=w[j]*1.3*(slow[j]-fast[j])
        soma=reset
        for k in range(K):
            a[k]=9. if p[k]>7. else 0.
            b[k]=p[k]+a[k]
            soma+=.8*p[k]+u[k]*a[k]
            history[ix,k]+=b[k]
            dcounts[ix,k]+=int(a[k]>0.)
        spike=False
        if refract>0:refract-=1
        else:
            spike=np.random.random()<min(1.,52.*np.exp((soma-20.)/4.)*dt)
        if spike:
            counts[ix]+=1;posttrace+=1.;reset-=10.;refract=int(round(.002/dt))-1
        if train:
            for j in range(n):
                k=branch[j]
                # All-pairs traces; simultaneous spikes excluded from LTP.
                pp=pretrace[j]-(1. if last[j]==t else 0.)
                update=.004*dt*(est[j]/40.)*(b[k]+1.)*1.3*(slow[j]-fast[j])
                if spike:
                    if b[k]>17.:update+=.02*(est[j]/40.)*pp
                    if last[j]==t:update-=.01
                w[j]=min(.15,max(0.,w[j]+lr[j]*update))
                if spike and stabilize and b[k]>16.5:
                    lr[j]*=.97
                    if lr[j]<.02:lr[j]=0.
            if bsp:
                for k in range(K):
                    if a[k]>0:u[k]+=.25*dt*(30.-(u[k]*a[k]+p[k]))
        if i%persec==persec-1 or i==steps-1:
            for k in range(K):
                strength_history[ix,k]=u[k]
            for j in range(n):
                weight_history[ix,branch[j],j//144]+=w[j]
                frozen[ix,branch[j]]+=int(lr[j]==0.)
    return counts,history*dt,dcounts,weight_history,strength_history,frozen

def drive(patterns):
    r=np.full((len(patterns),6),2.)
    for i,pat in enumerate(patterns):r[i,list(pat)]=35.
    return r

def main():
    rows=[]
    # First, Fig5 10 s. Then Fig6/7 45 s, Fig9A 120s with matched BSP ablation.
    cases=[('fig5',[(0,2)],10.,True),('fig6',PAIRS,45.,True),('fig9_bsp',PAIRS,120.,True),('fig9_no_bsp',PAIRS,120.,False)]
    seeds=range(640001,640006)
    for seed in seeds:
        rng=np.random.default_rng(seed);branch=rng.integers(0,6,N);initial=rng.uniform(.0025,.0225,N)
        for label,patterns,duration,bsp in cases:
            w=initial.copy();u=np.full(K,.5);lr=np.ones(N)
            h=sim(w,u,lr,branch,drive(patterns),duration,.0005,seed+1000,True,bsp)
            assert np.isfinite(w).all() and np.isfinite(u).all() and np.all((w>=0)&(w<=.15))
            tests=[]
            for j,p in enumerate(ALL_PAIRS):
                ww=w.copy();uu=u.copy();ll=lr.copy()
                h2=sim(ww,uu,ll,branch,drive([p]),.5,.0005,seed+2000+j,False,bsp)
                assert np.array_equal(w,ww) and np.array_equal(u,uu) and np.array_equal(lr,ll)
                tests.append(dict(pair=p,rate=int(h2[0].sum())*2,branch_spike_fraction=(h2[2].sum(axis=0)/1000).tolist()))
            positive=[r['rate'] for r in tests if r['pair'] in patterns];negative=[r['rate'] for r in tests if r['pair'] not in patterns]
            rows.append(dict(seed=seed,case=label,positive=positive,negative=negative,min_positive=min(positive),max_negative=max(negative),separated=min(positive)>max(negative),tests=tests,train_spikes=h[0].tolist(),branch_voltage=h[1].tolist(),branch_spike_steps=h[2].tolist(),summed_weights=h[3].tolist(),strength=h[4].tolist(),frozen=h[5].tolist(),branch_mapping=branch.tolist(),weights=w.tolist(),final_lr=lr.tolist()))
            print(seed,label,'positive',positive,'maxneg',max(negative),'u',np.round(u,2),flush=True)
            Path(sys.argv[1]).write_text(json.dumps(dict(rows=rows),allow_nan=False))
    summary={}
    for label,*_ in cases:
        rr=[r for r in rows if r['case']==label]
        summary[label]={'runs':len(rr),'positive_hz':float(np.mean([np.mean(r['positive']) for r in rr])),'negative_hz':float(np.mean([np.mean(r['negative']) for r in rr])),'min_positive_mean':float(np.mean([r['min_positive'] for r in rr])),'max_negative_mean':float(np.mean([r['max_negative'] for r in rr])),'separated':sum(r['separated'] for r in rr)}
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='Independent partial reconstruction of Legenstein Maass 2011. All-pairs traces and explicit update order assumed; no original source located. Fresh seeds, no tuning. Probes reset fast state, 0.5s per pair. 5 seeds per condition, not original 20. Figure6 condition uses Figure8-style pair probes.',rows=rows,summary=summary),allow_nan=False));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

