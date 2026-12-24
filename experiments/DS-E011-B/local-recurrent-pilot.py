"""Exploratory 24-unit rate-network pilot. No explicit context inference in learner."""
import sys, json, math, importlib.util
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'DS-E011-A'/'stream-controls.py'
spec=importlib.util.spec_from_file_location('stream',p);env=importlib.util.module_from_spec(spec);spec.loader.exec_module(env)
N=20
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-30,30)))
class Net:
    """2 sensory + 20 recurrent + 2 predictive units. Rate abstraction, not spiking."""
    def __init__(self,seed,mode):
        rng=np.random.default_rng(seed);self.mode=mode
        self.W=rng.normal(0,.25,(N,N));np.fill_diagonal(self.W,0.)
        self.U=rng.normal(0,.8,(N,2))
        self.V=rng.normal(0,.05,(2,N));self.bias=np.zeros(2)
        self.r=np.zeros(N);self.mean=np.full(N,.2);self.theta=np.zeros(N)
    def observe(self,bit):
        old=self.r.copy();x=np.eye(2)[bit]
        z=self.U@x-self.theta
        if self.mode!='no_recurrence':z+=self.W@old
        # intrinsic rate relaxation; no clock/task marker or explicit transition-count feature.
        new=.7*old+.3*sigmoid(z)
        if self.mode=='no_recurrence':new=sigmoid(z)
        if self.mode=='plastic':
            # Centered Hebb and local postsynaptic decay, signed abstract coefficients.
            post=new-self.mean;pre=old-self.mean
            self.W=np.clip(self.W+.003*(np.outer(post,pre)-.03*self.W),-.55,.55)
            np.fill_diagonal(self.W,0)
            self.U=np.clip(self.U+.003*(np.outer(post,x-.5)-.03*self.U),-1.5,1.5)
        self.mean=.995*self.mean+.005*new
        self.theta=np.clip(self.theta+.005*(new-.2),-3,3)
        self.r=new
    def predict(self):
        q=sigmoid(self.V@self.r+self.bias);return q
    def feedback(self,bit,q):
        # next observed sensation is available AFTER prediction; per-output local mismatch.
        diff=np.eye(2)[bit]-q
        self.V+=.03*np.outer(diff,self.r)
        self.bias+=.03*diff

def metrics(hits,a,b):
    return float(np.mean(hits[a:b]))
def decode(train,test,ytrain,ytest):
    # Read-only evaluator, fit on earlier neural activity, never feeds network.
    X=np.column_stack((np.ones(len(train)),train))
    Z=np.column_stack((np.ones(len(test)),test))
    w=np.linalg.solve(X.T@X+.01*np.eye(X.shape[1]),X.T@ytrain)
    pred=Z@w>=.5
    return float(np.mean([np.mean(pred[ytest==1]),np.mean(~pred[ytest==0])])) if len(np.unique(ytest))==2 else None

def run(seed,mode,obs,latent):
    model=Net(seed,mode);hits=[];states=[];preds=[]
    for i,b in enumerate(obs):
        if i:
            q=model.predict();hits.append(.5 if q[0]==q[1] else float(np.argmax(q)==b))
            preds.append(int(np.argmax(q)))
            model.feedback(int(b),q)
        model.observe(int(b));states.append(model.r.copy())
    r=np.array(states);h=np.array(hits)
    # Split by time and condition on the current observed symbol to prevent simple symbol decoding.
    m=len(obs)//2; dec=[]
    for x in (0,1):
        a=(obs[:m]==x);b=(obs[m:]==x)
        dec.append(decode(r[:m][a],r[m:][b],latent[:m][a],latent[m:][b]))
    # diagnostic retention after returning to a context: score the first 20 predictions after switches.
    sw=np.flatnonzero(np.diff(latent))+1
    early=[];late=[]
    for t in sw:
        stop=min(t+20,len(obs))
        early.extend(h[t-1:stop-1])
        if t+20<len(obs):late.extend(h[t+19:min(t+40,len(obs))-1])
    select=[]
    for x in (0,1):
        a=r[m:][(latent[m:]==0)&(obs[m:]==x)].mean(0)
        b=r[m:][(latent[m:]==1)&(obs[m:]==x)].mean(0)
        select.append(abs(a-b))
    sel=np.mean(select,axis=0)
    return dict(accuracy=float(h.mean()),first_half=metrics(h,0,m),second_half=metrics(h,m,len(h)),context_decode=float(np.mean(dec)),mean_rate=float(r.mean()),mean_context_selectivity=float(sel.mean()),max_context_selectivity=float(sel.max()),selectivity_by_unit=sel.tolist(),early_switch_accuracy=float(np.mean(early)),late_switch_accuracy=float(np.mean(late)),hidden_state_variance=float(r.var(0).mean()),weight_norm=float(np.linalg.norm(model.W)),parameter_count=int(model.W.size+model.U.size+model.V.size+model.bias.size),dynamic_state_count=3*N)
def ngram(obs,k):
    tables={};hits=[]
    for i,b in enumerate(obs):
        if i<k: continue
        key=tuple(obs[i-k:i]);c=tables.setdefault(key,np.ones(2));hits.append(.5 if c[0]==c[1] else float(np.argmax(c)==b));c[b]+=1
    return float(np.mean(hits)),len(tables)*2
def main():
    rows=[];seeds=[104729,104743,104759,104761,104773,104779,104789,104801,104803,104827]
    # Pilot seeds reused from E011-A, not heldout. No parameter search.
    for seed in seeds:
        obs,latent=env.generate(seed,10000,.01,np.array([.85,.15]))
        for mode in ('no_recurrence','fixed_recurrence','plastic'):
            result=run(seed,mode,obs,latent)
            rows.append(dict(seed=seed,mode=mode,**result))
        print(seed,[(r['mode'],round(r['accuracy'],4),round(r['context_decode'],4)) for r in rows[-3:]],flush=True)
    ctr=[]
    for seed in seeds:
        obs,latent=env.generate(seed,10000,.01,np.array([.85,.15]))
        for k in (1,2,4,8):
            acc,counts=ngram(obs,k);ctr.append(dict(seed=seed,k=k,accuracy=acc,counts=counts))
    summary={}
    for mode in ('no_recurrence','fixed_recurrence','plastic'):
        rs=[r for r in rows if r['mode']==mode];summary[mode]={k:float(np.mean([r[k] for r in rs])) for k in ['accuracy','first_half','second_half','context_decode','mean_context_selectivity','max_context_selectivity','early_switch_accuracy','late_switch_accuracy','mean_rate']}
    summary['ngram']={str(k):float(np.mean([r['accuracy'] for r in ctr if r['k']==k])) for k in (1,2,4,8)}
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='Exploratory rate units, no biological fidelity. 2 input, 20 hidden, 2 predictive. Synapse-local Hebb and prediction mismatch at output only, externally observed next symbol is not a context label. Signed coefficients, rate time constants and hyperparameters not physiologically calibrated. Same parameters allocated; recurrence-off uses fewer multiply-adds. Fixed/no-rec controls retain intrinsic threshold adaptation. Evaluator only context decoder, not learner. Pilot seeds reused; no heldout claim.',rows=rows,ngram=ctr,summary=summary),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
