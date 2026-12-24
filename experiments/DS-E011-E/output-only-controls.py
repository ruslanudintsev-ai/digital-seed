"""Minimal output-only and fixed-filter controls for DS-E011-D (no hidden context)."""
import sys,json,importlib.util
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'DS-E011-D'/'local-output-interaction.py'
spec=importlib.util.spec_from_file_location('prev',p);prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
sigmoid=prev.sigmoid
def trial(seed,obs,mode):
    rng=np.random.default_rng(seed);V=rng.normal(0,.05,(2,20));bias=np.zeros(2);feature=np.zeros(20);state=0.;scores=[];loss=[]
    # Constant features deliberately match the raw rate scale in E011-D (~.23).
    for i,bit in enumerate(obs):
        if i:
            p=sigmoid(V@feature+bias);q=float(p[1]/p.sum());scores.append(.5 if q==.5 else float((q>.5)==bit));loss.append(-np.log(max(q if bit else 1-q,1e-12)))
            diff=np.eye(2)[bit]-p;V+=.03*np.outer(diff,feature);bias+=.03*diff
        if mode=='constant':feature.fill(.23)
        elif mode=='symbol':feature.fill(.23*(2*bit-1))
        elif mode=='filter':
            state=.7*state+.3*(2*bit-1);feature.fill(.23*(1+.2*state)*(2*bit-1))
        elif mode=='zero':feature.fill(0.)
        else:raise ValueError(mode)
    return dict(accuracy=float(np.mean(scores)),last_half=float(np.mean(scores[len(scores)//2:])),logloss=float(np.mean(loss)),params=42)
def delta_probs(obs):
    # One exponentially updated probability of repeating; learns directly from previous observations.
    # Explicit transition statistic, not a proposed neural mechanism.
    out=[]
    for alpha in (.01,.03,.1,.3):
        p=.5;hits=[];loss=[]
        for prev_bit,bit in zip(obs[:-1],obs[1:]):
            same=prev_bit==bit
            hits.append(.5 if p==.5 else float((p>.5)==same))
            loss.append(-np.log(max(p if same else 1-p,1e-12)))
            p=(1-alpha)*p+alpha*same
        out.append(dict(alpha=alpha,accuracy=float(np.mean(hits)),last_half=float(np.mean(hits[len(hits)//2:])),logloss=float(np.mean(loss)),params=1))
    return out
def main():
    # Independent prespecified seeds, not prior pilot seeds; no parameter tuning on them.
    seeds=[200003,200009,200017,200023,200029,200033,200041,200063,200087,200117]
    rows=[]
    for seed in seeds:
        for case,biases in [('identifiable',np.array([.85,.15])),('indistinguishable',np.array([.5,.5]))]:
            obs,latent=prev.prev.pilot.env.generate(seed,10000,.01,biases)
            for mode in ('constant','symbol','filter','zero'):
                rows.append(dict(seed=seed,case=case,mode=mode,**trial(seed,obs,mode)))
            for d in delta_probs(obs):
                rows.append(dict(seed=seed,case=case,mode='delta_'+str(d['alpha']),**d))
            for rec,plastic in ((False,False),(True,False),(True,True)):
                rows.append(dict(seed=seed,case=case,mode=f'network_{rec}_{plastic}',**prev.trial(seed,obs,latent,rec,plastic,'multiply_raw',True)))
        print(seed,flush=True)
    summary={}
    for case in ('identifiable','indistinguishable'):
        summary[case]={}
        for mode in sorted(set(r['mode'] for r in rows)):
            rr=[r for r in rows if r['case']==case and r['mode']==mode]
            summary[case][mode]={k:float(np.mean([r[k] for r in rr])) for k in ('accuracy','last_half','logloss','params')}
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='Independent new stream seeds, frozen previous output-product configuration, minimal controls. Symbol-only 20 identical features at fixed .23 scale, no hidden network. Explicit scalar repetition estimator is a statistical comparison, not candidate. All score before updating, no labels.',rows=rows,summary=summary),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
