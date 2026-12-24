"""Local sensory-state multiplicative output pilot, with weight-matched control."""
import sys,json,importlib.util
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'DS-E011-C'/'recurrent-controls.py'
spec=importlib.util.spec_from_file_location('prev',p);prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
N=prev.N; sigmoid=prev.sigmoid
class Net(prev.Net):
    def __init__(self,seed,rec,plastic,mode,adapt=True):
        super().__init__(seed,rec,adapt,plastic,False)
        self.mode=mode;self.bit=0;self.last_center=np.zeros(N)
    def observe(self,bit):
        oldmean=self.mean.copy();super().observe(bit);self.bit=bit;self.last_center=self.r-oldmean
        # All readouts have the same shape and same learning rule.
        if self.mode=='linear':self.feature=self.r
        elif self.mode=='centered':self.feature=self.last_center
        elif self.mode=='multiply':self.feature=self.last_center*(2*bit-1)
        elif self.mode=='multiply_raw':self.feature=self.r*(2*bit-1)
        else:raise ValueError(self.mode)
def trial(seed,obs,latent,rec,plastic,mode,adapt):
    net=Net(seed,rec,plastic,mode,adapt);q=[];r=[]
    for i,b in enumerate(obs):
        if i:
            p=net.predict();q.append(float(p[1]/p.sum()));net.feedback(int(b),p)
        net.observe(int(b));r.append(net.r.copy())
    q=np.array(q);y=obs[1:];a=np.where(q==.5,.5,(q>.5)==y)
    p=np.where(y,q,1-q)
    return dict(accuracy=float(a.mean()),last_half=float(a[len(a)//2:].mean()),logloss=float(-np.log(np.maximum(p,1e-12)).mean()),mean_weight=float(np.mean(abs(net.V))),mean_rate=float(np.mean(r)),params=482)
def main():
    rows=[]
    seeds=[104729,104743,104759,104761,104773,104779,104789,104801,104803,104827]
    config=[(rec,plastic,mode,True) for rec,plastic in ((False,False),(True,False),(True,True)) for mode in ('linear','centered','multiply','multiply_raw')]
    # one fixed no-adaptation control, as in E011-C
    config += [(True,False,m,False) for m in ('linear','multiply')]
    for seed in seeds:
        obs,latent=prev.pilot.env.generate(seed,10000,.01,np.array([.85,.15]))
        for c in config:
            d=trial(seed,obs,latent,*c);rows.append(dict(seed=seed,rec=c[0],plastic=c[1],mode=c[2],adapt=c[3],**d))
        print(seed,[(r['mode'],round(r['accuracy'],3)) for r in rows[-len(config):]],flush=True)
    summary=[]
    for c in config:
        rr=[r for r in rows if tuple(r[k] for k in ('rec','plastic','mode','adapt'))==c]
        summary.append(dict(config=c,**{k:float(np.mean([r[k] for r in rr])) for k in ('accuracy','last_half','logloss','mean_weight','mean_rate','params')}))
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='Exploratory same pilot seeds; 24 rate units, 482 allocated parameters. Output interaction multiplies activity by signed sensory bit which is explicitly engineered, not a discovered mechanism; no hidden labels or replay. Comparison isolates interaction under same learning rule and weight count, not same arithmetic operation count. Context labels unused. No biological claim or heldout confirmation.',rows=rows,summary=summary),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
