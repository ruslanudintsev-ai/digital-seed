"""Hidden-context stream solvability controls, not a neural learner.

The environment is a symmetric binary Markov process. Context changes are
unmarked, and each individual observation has the same marginal distribution.
Only evaluator/oracle sees the hidden state. Bayesian reference knows the
generative probabilities; that privilege is explicit and not part of C.
"""
import argparse, json, math
from pathlib import Path
import numpy as np

def generate(seed, n, hazard, biases):
    rng=np.random.default_rng(seed)
    context=np.empty(n,dtype=np.int8); symbol=np.empty(n,dtype=np.int8)
    context[0]=rng.integers(2); symbol[0]=rng.integers(2)
    for i in range(1,n):
        context[i]=context[i-1] ^ int(rng.random()<hazard)
        symbol[i]=symbol[i-1] ^ int(rng.random()>=biases[context[i]])
    return symbol,context

def evaluate(symbol,context,hazard,biases,shuffle=False,seed=0):
    if shuffle:
        # Jointly permute observations only: destroys history, retains marginal.
        symbol=np.random.default_rng(seed+1000000).permutation(symbol)
    count=np.ones((2,2)); posterior=np.array([.5,.5])
    out={k:[] for k in ('chance','markov_online','known_dynamics_filter','state_oracle')}
    context_hits=[]; naive_context_hits=[]
    for i in range(1,len(symbol)):
        prev=int(symbol[i-1]); obs=int(symbol[i])
        prior=posterior*(1-hazard)+posterior[::-1]*hazard
        stay=float(prior@biases)
        predictions=dict(chance=.5,markov_online=count[prev,1]/count[prev].sum(),
                         known_dynamics_filter=stay if prev else 1-stay,
                         state_oracle=biases[context[i]] if prev else 1-biases[context[i]])
        # All predictions are scored before updates. A probabilistic tie earns .5.
        for name,prob in predictions.items():
            p=float(prob if obs else 1-prob)
            out[name].append((.5 if prob==.5 else float((prob>.5)==bool(obs)),-math.log(max(p,1e-12))))
        likelihood=biases if obs==prev else 1-biases
        posterior=prior*likelihood;posterior/=posterior.sum()
        context_hits.append(.5 if posterior[0]==posterior[1] else float(np.argmax(posterior)==context[i]))
        naive_context_hits.append(float(context[i]==0))
        count[prev,obs]+=1
    stats={k:dict(accuracy=float(np.mean(v,axis=0)[0]),logloss=float(np.mean(v,axis=0)[1])) for k,v in out.items()}
    return dict(metrics=stats,filter_context_accuracy=float(np.mean(context_hits)),context0_fraction=float(np.mean(naive_context_hits)),symbol1_fraction=float(np.mean(symbol)),switches=int(np.count_nonzero(np.diff(context))))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    rows=[]; n=10000;hazard=.01;seeds=[104729,104743,104759,104761,104773,104779,104789,104801,104803,104827]
    for case,biases,shuffle in [('identifiable',np.array([.85,.15]),False),('indistinguishable',np.array([.5,.5]),False),('shuffled_observations',np.array([.85,.15]),True)]:
        for seed in seeds:
            obs,latent=generate(seed,n,hazard,biases)
            result=evaluate(obs,latent,hazard,biases,shuffle,seed)
            rows.append(dict(case=case,seed=seed,**result))
    summary={}
    for case in sorted(set(r['case'] for r in rows)):
        rr=[r for r in rows if r['case']==case]
        summary[case]={k:{m:float(np.mean([r['metrics'][k][m] for r in rr])) for m in ('accuracy','logloss')} for k in rr[0]['metrics']}
        summary[case]['context_accuracy']=float(np.mean([r['filter_context_accuracy'] for r in rr]))
    assert summary['identifiable']['known_dynamics_filter']['accuracy']>.7
    assert abs(summary['indistinguishable']['known_dynamics_filter']['accuracy']-.5)<.01
    assert abs(summary['shuffled_observations']['known_dynamics_filter']['accuracy']-.5)<.015
    args.output.write_text(json.dumps(dict(scope='Environment validation only; known-dynamics Bayesian reference and state oracle have privileged generative information; online Markov has observations only. No Digital Seed learning experiment or biological claim. Shuffled observations invalidate oracle as a meaningful upper bound.',n=n,hazard=hazard,seeds=seeds,rows=rows,summary=summary),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
