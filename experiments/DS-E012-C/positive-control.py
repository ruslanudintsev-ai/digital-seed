"""Privileged context gate positive control, matched E012-B readout, not a candidate."""
import copy, importlib.util, json, sys
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'DS-E012-B'/'frozen-recall-pilot.py'
spec=importlib.util.spec_from_file_location('base',p); b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
N,X,Y=b.N,b.X,b.Y

def gate(c):
    r=np.zeros(N);r[c*4:(c+1)*4]=.2*np.sqrt(3)
    return r

def probe(net,prob,mode,seed):
    if mode=='hidden':return b.probe(net,prob,seed)
    before=net.digest();scores=[]
    for c in range(3):
        labels=[c] if mode=='oracle' else range(3)
        scores.append(float(np.mean([b.acc(b.softmax(net.V[:,x,:]@gate(k)),int(np.argmax(prob[c,x]))) for x in range(X) for k in labels])))
    assert before==net.digest()
    return scores

def trial(seed,mode,cue,ctx,out,prob):
    net=b.Net(seed,'fixed');rng=np.random.default_rng(seed+555);records=[];hits=[];loss=[]
    labels=rng.integers(3,size=len(cue))
    for t,(x,c,y) in enumerate(zip(cue,ctx,out)):
        if t in (0,1000,3000,6000):records.append(dict(t=t,preferred_probe=probe(net,prob,mode,seed+1)))
        if mode=='hidden': pred=net.update(x,y)
        else:
            # Known current regime only in oracle. Sham gate receives independent random label.
            r=gate(c if mode=='oracle' else labels[t]);pred=b.softmax(net.V[:,x,:]@r)
            net.V[:,x,:]+=.1*np.outer(np.eye(Y)[y]-pred,r)
        hits.append(b.acc(pred,y));loss.append(-np.log(max(pred[y],1e-12)))
    records.append(dict(t=len(cue),preferred_probe=probe(net,prob,mode,seed+1)))
    h=np.array(hits);age=np.arange(len(ctx))-np.maximum.accumulate(np.where(np.r_[True,np.diff(ctx)!=0],np.arange(len(ctx)),0))
    seen=set();r=[];revisit=False
    for i,c in enumerate(ctx):
        if i==0 or ctx[i]!=ctx[i-1]:revisit=c in seen;seen.add(c)
        r.append(revisit)
    r=np.asarray(r)
    return dict(accuracy=float(h.mean()),logloss=float(np.mean(loss)),return_first5=float(h[r&(age<5)].mean()),return_late=float(h[r&(age>=20)].mean()),probe=records,allocated_params=int(net.W.size+net.U.size+net.V.size),trained_params=int(net.V.size))

def main():
    old=[300007,300017,300023,300043,300073,300089,300109,300119,300137,300149]
    fresh=[420001,420011,420023,420037,420047,420061,420071,420089,420103,420121]
    rows=[];modes=('oracle','sham','hidden')
    for group,seeds in [('paired',old),('fresh',fresh)]:
        for seed in seeds:
            x,c,y,p=b.env.generate(seed,10000,True)
            for mode in modes:rows.append(dict(group=group,seed=seed,mode=mode,**trial(seed,mode,x,c,y,p)))
            print(group,seed,flush=True)
    summary={}
    for group in ('paired','fresh'):
        summary[group]={}
        for mode in modes:
            rr=[r for r in rows if r['group']==group and r['mode']==mode]
            summary[group][mode]={k:float(np.mean([r[k] for r in rr])) for k in ('accuracy','logloss','return_first5','return_late','allocated_params','trained_params')}
            summary[group][mode]['probe_steps']=[dict(t=r['t'],mean=float(np.mean([a['probe'][i]['preferred_probe'] for a in rr]))) for i,r in enumerate(rr[0]['probe'])]
            summary[group][mode]['accuracy_seed_sd']=float(np.std([r['accuracy'] for r in rr],ddof=1))
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='Privileged diagnostic, not self-organization. Same output weights and update, oracle/sham replace hidden activity with three preallocated nonoverlapping four-unit gates (L2 norm sqrt(12)*.2); hidden fixed baseline uses dynamic activations, so active computation and exact feature norm are not matched. W/U allocated but unused in gates. Oracle sees context before prediction; sham random independent label. Frozen probes have different access to context; modal mapping scores differ from stochastic accuracy. Old paired and independent fresh seed groups use the same cyclic balanced environment family. No biological claim.',rows=rows,summary=summary),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
