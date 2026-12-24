"""Rate-level diagnostic: local dendritic nonlinearity, learning and competition."""
import hashlib,copy,importlib.util,json,sys
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'DS-E012-D'/'state-separation.py'
s=importlib.util.spec_from_file_location('d',p);d=importlib.util.module_from_spec(s);s.loader.exec_module(d)
b=d.b;N,X,Y=b.N,b.X,b.Y
MODES=('A_point','B_branches','C_plastic','D_competitive')
INPUT=np.concatenate((np.eye(X)[np.repeat(np.arange(X),Y)],np.eye(Y)[np.tile(np.arange(Y),X)]),axis=1)

def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-30,30)))
class Net:
    def __init__(self,seed,mode):
        rng=np.random.default_rng(seed);self.mode=mode
        self.U=rng.uniform(.1,.9,(N,2,X+Y));self.V=rng.normal(0,.02,(Y,X,N))
        self.r=np.zeros(N);self.th=np.zeros(N);self.avg=np.full((N,2),.5)
    def observe(self,x,y,learn):
        inp=INPUT[x*Y+y];drive=self.U@inp
        if self.mode=='A_point':
            act=sigmoid(4*(drive.mean(axis=1)-1)-self.th);branch=np.repeat(act[:,None],2,axis=1)
        else:
            branch=sigmoid(4*(drive-1)-self.th[:,None]);act=branch.mean(axis=1)
        if learn and self.mode in ('C_plastic','D_competitive'):
            local=branch-self.avg
            if self.mode=='D_competitive':
                # Branch-local competition via the sister branch, not task labels.
                local=local-.5*local[:,::-1]
            self.U=np.clip(self.U+.005*(local[:,:,None]*(inp[None,None,:]-.2)-.01*(self.U-.5)),0,1)
        self.avg=.995*self.avg+.005*branch
        self.r=.85*self.r+.15*act
        self.th=np.clip(self.th+.005*(self.r-.2),-3,3)
    def predict(self,x):return b.softmax(self.V[:,x,:]@self.r)
    def update(self,x,y):
        pred=self.predict(x);self.V[:,x,:]+=.1*np.outer(np.eye(Y)[y]-pred,self.r);self.observe(x,y,True);return pred
    def digest(self):return hashlib.sha256(self.U.tobytes()+self.V.tobytes()).hexdigest()

def generate(seed,n,family):
    if family=='cyclic':return b.env.generate(seed,n,True)
    rng=np.random.default_rng(seed);base=np.array([0,0,1,1,2,2]);maps=[]
    while len(maps)<3:
        m=rng.permutation(base)
        if all(np.sum(m!=prev)>=3 for prev in maps):maps.append(m)
    prob=np.full((3,X,Y),.1)
    for c,m in enumerate(maps):prob[c,np.arange(X),m]=.8
    if family=='null':prob[:]=1/3
    x=rng.integers(X,size=n);c=np.zeros(n,dtype=int);y=np.empty(n,dtype=int);c[0]=rng.integers(3)
    for i in range(n):
        if i:c[i]=(c[i-1]+rng.integers(1,3))%3 if rng.random()<.01 else c[i-1]
        y[i]=rng.choice(Y,p=prob[c[i],x[i]])
    return x,c,y,prob

def probe(net,prob,seed):
    rng=np.random.default_rng(seed);scores=[];before=net.digest()
    for c in range(3):
        for rep in range(8):
            clone=copy.deepcopy(net);clone.r[:]=0;clone.th[:]=0;clone.avg[:]=.5
            for x in rng.integers(X,size=40):clone.observe(x,rng.choice(Y,p=prob[c,x]),False)
            scores.append(np.mean([b.acc(clone.predict(x),np.argmax(prob[c,x])) for x in range(X)]))
            assert clone.digest()==before
    return float(np.mean(scores))

def feature(net,h):
    c,x,y=h;r=np.zeros((len(c),N));th=np.zeros_like(r)
    for j in range(40):
        drive=np.einsum('nbi,si->snb',net.U,INPUT[x[:,j]*Y+y[:,j]])
        if net.mode=='A_point':act=sigmoid(4*(drive.mean(axis=2)-1)-th)
        else:act=sigmoid(4*(drive-1)-th[:,:,None]).mean(axis=2)
        r=.85*r+.15*act;th=np.clip(th+.005*(r-.2),-3,3)
    return r

def trial(seed,mode,x,c,y,p,family):
    net=Net(seed,mode);hits=[];loss=[];rec=[];start=net.U.copy();h=[d.histories(p,seed+i) for i in (100001,200001)]
    for t,(xx,yy) in enumerate(zip(x,y)):
        if t in (1000,3000,6000) and family!='null':rec.append([t,probe(net,p,seed+321)])
        pred=net.update(xx,yy);hits.append(b.acc(pred,yy));loss.append(-np.log(max(pred[yy],1e-12)))
    if family!='null':rec.append([len(x),probe(net,p,seed+321)])
    scores=d.compare(feature(net,h[0]),h[0][0],feature(net,h[1]),h[1][0]);hit=np.array(hits)
    age=np.arange(len(c))-np.maximum.accumulate(np.where(np.r_[True,np.diff(c)!=0],np.arange(len(c)),0));seen=set();ret=[]
    for i,cc in enumerate(c):
        if i==0 or cc!=c[i-1]:revisit=cc in seen;seen.add(cc)
        ret.append(revisit)
    ret=np.array(ret)
    return dict(accuracy=float(hit.mean()),first_half=float(hit[:len(hit)//2].mean()),second_half=float(hit[len(hit)//2:].mean()),logloss=float(np.mean(loss)),return_first5=float(hit[ret&(age<5)].mean()),return_late=float(hit[ret&(age>=20)].mean()),recall=rec,decoder=scores,weight_change=float(np.mean(np.abs(net.U-start))),allocated=int(net.U.size+net.V.size))

def main():
    seeds=[530003,530017,530027,530041,530057,530069,530081,530093,530101,530123];rows=[]
    for family in ('cyclic','noncyclic','null'):
        for seed in seeds:
            x,c,y,p=generate(seed,10000,family)
            for mode in MODES:rows.append(dict(seed=seed,family=family,mode=mode,**trial(seed,mode,x,c,y,p,family)))
            print(family,seed,flush=True)
    summary={}
    for family in ('cyclic','noncyclic','null'):
        summary[family]={}
        for mode in MODES:
            rr=[r for r in rows if (r['family'],r['mode'])==(family,mode)]
            stats={k:float(np.mean([r[k] for r in rr])) for k in ('accuracy','first_half','second_half','logloss','return_first5','return_late','weight_change','allocated')}
            stats.update({k:float(np.mean([r['decoder'][k] for r in rr])) for k in ('ridge','centroid','separation')})
            if family!='null':stats['recall']=[[rr[0]['recall'][i][0],float(np.mean([r['recall'][i][1] for r in rr]))] for i in range(4)]
            summary[family][mode]=stats
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='Exploratory four-way controlled rate model; new seeds, no context label or pair-coded inputs. Both branches see raw separate sensory channels. 432 allocated weights each; A/B train 216 output weights, C/D also train 216 input weights. Branch sigmoid is not a physiological dendrite, competition only modifies local covariance update. No recurrence. Same sigmoid gain, no parameter tuning. Fixed context offline decoder external only, frozen probes with 8 independent histories/context. Null modal recall undefined. Noncyclic maps balanced per context but may overlap; chance modal mapping depends on mapping overlap, compare paired variants. Not reproduction of cited physiology.',rows=rows,summary=summary),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
