"""24 rate units on conflicting associations; frozen probe separates inference from weight changes."""
import sys,json,copy,hashlib,importlib.util
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'DS-E012-A'/'multi-context-controls.py'
spec=importlib.util.spec_from_file_location('env',p);env=importlib.util.module_from_spec(spec);spec.loader.exec_module(env)
N=12;X=6;Y=3
def softmax(z):
    e=np.exp(z-np.max(z));return e/e.sum()
class Net:
    # 6 cue inputs + 3 observed-outcome inputs + 12 hidden + 3 outputs.
    def __init__(self,seed,mode):
        rng=np.random.default_rng(seed);self.mode=mode
        self.W=rng.normal(0,.2,(N,N));np.fill_diagonal(self.W,0)
        self.U=rng.normal(0,.6,(N,X+Y));self.V=rng.normal(0,.02,(Y,X,N))
        self.r=np.zeros(N);self.mean=np.full(N,.2);self.th=np.zeros(N)
    def predict(self,x):
        # generic cue/state interaction; cue-specific paths do not encode context IDs.
        return softmax(self.V[:,x,:]@self.r)
    def observe(self,x,y,learn):
        old=self.r.copy();oldmean=self.mean.copy()
        inp=np.r_[np.eye(X)[x],np.eye(Y)[y]]
        z=self.U@inp-self.th+int(self.mode!='leak')*(self.W@old)
        new=.85*old+.15/(1+np.exp(-np.clip(z,-30,30)))
        if learn and self.mode=='hebb':
            post=new-oldmean;pre=old-oldmean
            self.W=np.clip(self.W+.003*(np.outer(post,pre)-.03*self.W),-.55,.55);np.fill_diagonal(self.W,0)
            self.U=np.clip(self.U+.003*(np.outer(post,inp-.2)-.03*self.U),-1.5,1.5)
        self.mean=.995*self.mean+.005*new
        # threshold change is intrinsic adaptation, not frozen in probe; no weight update.
        self.th=np.clip(self.th+.005*(new-.2),-3,3)
        self.r=new
    def update(self,x,y):
        pred=self.predict(x);self.V[:,x,:]+=.1*np.outer(np.eye(Y)[y]-pred,self.r)
        self.observe(x,y,True)
        return pred
    def digest(self):
        return hashlib.sha256(b''.join(a.tobytes() for a in (self.U,self.W,self.V))).hexdigest()
def acc(p,y):
    m=np.flatnonzero(p==p.max());return float(y in m)/len(m)
def probe(net,prob,seed):
    # Warm-up uses prior context-like observation examples, no weight learning,
    # no actual regime ID. Score preferred mapping on all six independent cues.
    rng=np.random.default_rng(seed);res=[]
    for c in range(len(prob)):
        clone=copy.deepcopy(net);clone.r[:]=0;clone.mean[:]=.2;clone.th[:]=0
        before=clone.digest()
        # neutral reset is evaluator intervention, not normal experience.
        for x in rng.integers(X,size=40):
            y=rng.choice(Y,p=prob[c,x]);clone.observe(x,y,False)
        res.append(float(np.mean([acc(clone.predict(x),int(np.argmax(prob[c,x]))) for x in range(X)])))
        assert clone.digest()==before
    return res
def trial(seed,mode,cue,ctx,out,prob):
    net=Net(seed,mode);hits=[];records=[]
    for t,(x,y) in enumerate(zip(cue,out)):
        if t in (0,1000,3000,6000):
            records.append(dict(t=t,preferred_probe=probe(net,prob,seed+1)))
        hits.append(acc(net.update(x,y),y))
    records.append(dict(t=len(cue),preferred_probe=probe(net,prob,seed+1)))
    h=np.array(hits);age=np.arange(len(ctx))-np.maximum.accumulate(np.where(np.r_[True,np.diff(ctx)!=0],np.arange(len(ctx)),0))
    seen=set();r=[];revisit=False
    for i,c in enumerate(ctx):
        if i==0 or ctx[i]!=ctx[i-1]:revisit=c in seen;seen.add(c)
        r.append(revisit)
    r=np.asarray(r)
    return dict(accuracy=float(h.mean()),return_first5=float(h[r&(age<5)].mean()),return_late=float(h[r&(age>=20)].mean()),probe=records,params=int(net.W.size+net.U.size+net.V.size),plastic_weights=int(net.V.size+(net.W.size+net.U.size if mode=='hebb' else 0)))
def main():
    rows=[]
    seeds=[300007,300017,300023,300043,300073,300089,300109,300119,300137,300149]
    for seed in seeds:
        x,c,y,p=env.generate(seed,10000,True)
        for mode in ('leak','fixed','hebb'):
            rows.append(dict(seed=seed,mode=mode,**trial(seed,mode,x,c,y,p)))
        print(seed,flush=True)
    summary={}
    for mode in ('leak','fixed','hebb'):
        rr=[r for r in rows if r['mode']==mode]
        summary[mode]={k:float(np.mean([r[k] for r in rr])) for k in ('accuracy','return_first5','return_late','params','plastic_weights')}
        summary[mode]['probe_steps']=[dict(t=r['t'],mean=float(np.mean([a['probe'][i]['preferred_probe'] for a in rr]))) for i,r in enumerate(rr[0]['probe'])]
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='Pilot on reused DS-E012-A seeds, 24 rate units and engineered cue-state interaction; no context label. Weight-frozen probes use evaluator-generated warmup history then predict modal outcomes, not same as stochastic accuracy. Clone dynamic state reset and adaptation continues, no weight changes verified via hash. Probes do not affect original learner. No biological or novelty claim.',rows=rows,summary=summary),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
