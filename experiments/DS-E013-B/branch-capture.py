"""Diagnostic of frozen-branch capture; no labels used in learning."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
from numba import njit
p=Path(__file__).resolve().parents[1]/'DS-E013-A'/'sequential-all.py';s=importlib.util.spec_from_file_location('a',p);a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
MODES=('raw_winner','eligible_winner','eligible_unrecognized','random_eligible')
@njit
def run(w,eta,x,mode,draw):
    # Counts separated by presence of two signals for evaluator only, never used by the rule.
    counts=np.zeros((2,4),np.int64);blocked=np.zeros(2,np.int64);skipped=np.zeros(2,np.int64);n=np.zeros(2,np.int64)
    for i,row in enumerate(x):
        z=w@row;f=np.empty(len(eta))
        for j in range(len(eta)):f[j]=a.activation(z[j])
        pair=int(np.count_nonzero(row)>1);n[pair]+=1
        raw=np.argmax(z);winner=raw
        if eta[raw]<1e-12:blocked[pair]+=1
        if mode!=0:
            if mode==2 and np.max(f)>.5:skipped[pair]+=1;continue
            valid=np.flatnonzero(eta>=1e-12)
            if len(valid)==0:skipped[pair]+=1;continue
            if mode==3:winner=valid[min(int(draw[i]*len(valid)),len(valid)-1)]
            else:winner=valid[np.argmax(z[valid])]
        counts[pair,winner]+=1
        w[winner]+=eta[winner]*row
        eta[winner]*=1-.1/(1+np.exp(-100*(f[winner]-.7)))
    return counts,blocked,skipped,n

def main():
    rows=[]
    for seed in range(620001,620021):
        rng=np.random.default_rng(seed);p=rng.permutation(4).tolist();A=tuple(sorted(p[:2]));initial=np.random.default_rng(seed+2000).uniform(.0008,.0012,(4,4));sets=a.testset(seed+1000)
        for family in ('disjoint','overlap'):
            B=tuple(sorted(p[2:] if family=='disjoint' else p[1:3]));streams=[a.stream(seed+i,pa) for i,pa in [(700,A),(800,B),(900,A)]]
            for m,mode in enumerate(MODES):
                w=initial.copy();eta=np.full(4,.0005);checks=[]
                for i,x in enumerate(streams):
                    ww=w.copy();ee=eta.copy();counts,blocked,skipped,n=run(w,eta,x,m,np.random.default_rng(seed+3000+i).random(len(x)))
                    assert np.all(counts.sum(axis=1)+skipped==n);assert np.isfinite(w).all() and np.isfinite(eta).all()
                    if m==0:
                        w0,e0=a.learn(ww,ee,x,3);assert np.allclose(w,w0,rtol=0,atol=1e-12) and np.allclose(eta,e0,rtol=0,atol=1e-12)
                    c=a.measure(w,eta,sets,A,B);c.update(counts=counts.tolist(),raw_frozen_fraction=(blocked/n).tolist(),skipped_fraction=(skipped/n).tolist(),delta_w=np.abs(w-ww).sum(axis=1).tolist(),available_before=int((ee>=1e-12).sum()),available_after=int((eta>=1e-12).sum()))
                    checks.append(c)
                ch=checks[1];br=np.array(ch['branches']);distinct=any(i!=j and br[i,0]>=.9 and br[i,1]<=.1 and br[i,2]<=.1 and br[j,1]>=.9 and br[j,0]<=.1 and br[j,2]<=.1 for i in range(len(br)) for j in range(len(br)))
                rows.append(dict(seed=seed,family=family,mode=mode,checks=checks,distinct=bool(distinct),pass_90_10=bool(ch['A']>=.9 and ch['B']>=.9 and ch['other_fp']<=.1)))
        print(seed,flush=True)
    summary={}
    for fam in ('disjoint','overlap'):
        summary[fam]={}
        for mode in MODES:
            rr=[r for r in rows if (r['family'],r['mode'])==(fam,mode)];cs=[r['checks'][1] for r in rr]
            summary[fam][mode]={**{k:float(np.mean([c[k] for c in cs])) for k in ('A','B','other_fp','singles_fp','both_balanced','available_before','available_after')},'frozen_single_pair':np.mean([c['raw_frozen_fraction'] for c in cs],axis=0).tolist(),'skipped_single_pair':np.mean([c['skipped_fraction'] for c in cs],axis=0).tolist(),'distinct':sum(r['distinct'] for r in rr),'pass_90_10':sum(r['pass_90_10'] for r in rr),'return_A':float(np.mean([r['checks'][2]['A'] for r in rr])),'return_B':float(np.mean([r['checks'][2]['B'] for r in rr]))}
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='New seeds and unchanged E013-A streams, 4 branches, 16 weights. Eligibility threshold 1e-12 excludes effectively frozen branches; unrecognized mode additionally skips if any response > .5, a deliberately engineered routing diagnostic; random eligible selects uniformly. Not biological metaplasticity or learned gating. Evaluation-only input pair counting. Raw mode checked against E013-A equation on each block.',rows=rows,summary=summary),indent=2,allow_nan=False));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
