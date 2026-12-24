"""Disentangle intrinsic relaxation, recurrent edges, threshold adaptation and local plasticity."""
import sys,json,importlib.util
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'DS-E011-B'/'local-recurrent-pilot.py'
spec=importlib.util.spec_from_file_location('pilot',p);pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)
N=pilot.N;sigmoid=pilot.sigmoid
class Net(pilot.Net):
    def __init__(self,seed,rec,adapt,plastic,centered):
        super().__init__(seed,'plastic' if plastic else 'fixed_recurrence')
        self.rec=rec;self.adapt=adapt;self.plastic=plastic;self.centered=centered;self.feature=np.zeros(N)
    def observe(self,bit):
        old=self.r.copy();oldmean=self.mean.copy();x=np.eye(2)[bit]
        z=self.U@x-self.theta+int(self.rec)*(self.W@old)
        new=.7*old+.3*sigmoid(z)
        if self.plastic:
            post=new-oldmean;pre=old-oldmean
            self.W=np.clip(self.W+.003*(np.outer(post,pre)-.03*self.W),-.55,.55)
            np.fill_diagonal(self.W,0.)
            self.U=np.clip(self.U+.003*(np.outer(post,x-.5)-.03*self.U),-1.5,1.5)
        self.mean=.995*self.mean+.005*new
        if self.adapt:self.theta=np.clip(self.theta+.005*(new-.2),-3,3)
        self.r=new;self.feature=new-oldmean if self.centered else new
    def predict(self):return sigmoid(self.V@self.feature+self.bias)
    def feedback(self,bit,q):
        diff=np.eye(2)[bit]-q;self.V+=.03*np.outer(diff,self.feature);self.bias+=.03*diff

def acc(y,q):return float(np.mean(np.where(q==.5,.5,(q>.5)==y)))
def linear(x,y):
    X=np.column_stack((np.ones(len(x)),x))
    w=np.linalg.solve(X.T@X+.01*np.eye(X.shape[1]),X.T@y)
    return w
def apply(w,x):return np.clip(np.column_stack((np.ones(len(x)),x))@w,0,1)
def run(seed,obs,latent,rec,adapt,plastic,centered):
    model=Net(seed,rec,adapt,plastic,centered);q=[];acts=[]
    for i,b in enumerate(obs):
        if i:
            p=model.predict()
            q.append(p[1]/p.sum());model.feedback(int(b),p)
        model.observe(int(b));acts.append(model.r.copy())
    r=np.array(acts[:-1]);y=obs[1:];ctx=latent[:-1];x=obs[:-1];q=np.array(q)
    n=len(y);m=n//2;tr=r[:m];te=r[m:]
    w=linear(tr,y[:m]);pred=apply(w,te)
    # Conditional on the current stimulus: nonlinear gain could require a multiplicative context/input interaction.
    cond=np.empty(len(te))
    ctxscores=[]
    for k in (0,1):
        a=x[:m]==k;b=x[m:]==k
        cond[b]=apply(linear(tr[a],y[:m][a]),te[b])
        ctxscores.append(pilot.decode(tr[a],te[b],ctx[:m][a],ctx[m:][b]))
    # Baseline context decoder with only the last 8 bits (not fed to the network).
    finite=np.array([np.pad(x[max(0,i-7):i+1],(max(0,7-i),0)) for i in range(n)])
    histctx=[]
    for k in (0,1):
        a=x[:m]==k;b=x[m:]==k
        # nonlinear transition features; no context label until offline analysis.
        f=np.column_stack((finite,finite[:,1:]==finite[:,:-1]))
        histctx.append(pilot.decode(f[:m][a],f[m:][b],ctx[:m][a],ctx[m:][b]))
    return dict(accuracy=acc(y,q),second_half_online=acc(y[m:],q[m:]),linear_holdout=acc(y[m:],pred),conditional_linear_holdout=acc(y[m:],cond),context_decode=float(np.mean(ctxscores)),history8_context_decode=float(np.mean(histctx)),mean_rate=float(r.mean()),variance=float(r.var(0).mean()),mean_threshold=float(model.theta.mean()),weight_change_norm=float(np.linalg.norm(model.W-pilot.Net(seed,'fixed_recurrence').W)),parameters=482)
def main():
    rows=[]
    seeds=[104729,104743,104759,104761,104773,104779,104789,104801,104803,104827]
    configs=[(rec,adapt,plastic,False) for rec,plastic in ((False,False),(True,False),(True,True)) for adapt in (False,True)]
    configs += [(True,True,False,True),(True,True,True,True)]
    for seed in seeds:
        obs,latent=pilot.env.generate(seed,10000,.01,np.array([.85,.15]))
        for rec,adapt,plastic,centered in configs:
            row=run(seed,obs,latent,rec,adapt,plastic,centered)
            rows.append(dict(seed=seed,rec=rec,adapt=adapt,plastic=plastic,centered=centered,**row))
        print(seed,[(round(r['accuracy'],3),round(r['linear_holdout'],3),round(r['conditional_linear_holdout'],3),round(r['context_decode'],3)) for r in rows[-len(configs):]],flush=True)
    summary=[]
    for c in configs:
        rr=[r for r in rows if tuple(r[k] for k in ('rec','adapt','plastic','centered'))==c]
        summary.append(dict(config=c,**{k:float(np.mean([r[k] for r in rr])) for k in rr[0] if k not in ('seed','rec','adapt','plastic','centered')}))
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='Exploratory same pilot seeds, same dynamics .7 relaxation in every condition; recurrence off still computes product gated to zero, plasticity off skips updates. Offline linear/conditional decoder uses past next observation targets, no context labels; offline context decoder uses evaluator-only labels conditional on current symbol. No decoder output feeds learner. Centered readout is exploratory local running mean subtraction, not a physiology claim.',rows=rows,summary=summary),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
