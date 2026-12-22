from digital_seed.generalization import *
from digital_seed.synapse import Network,Edge
class TemporalEncoder(InvariantEncoder):
    def __init__(self,seed,mode,dt,scale=1250):
        super().__init__(seed,'homeostasis',True,dt);self.scale=scale
        self.pretrace=np.zeros(D);self.prev=np.zeros(M);self.vmode=mode
    def response(self,x,raw=False):
        edges=[Edge(i,D+j,float(min(500,self.scale*self.w[j,i])),1,8) for j in range(M) for i in range(D)]
        edges += [Edge(D+j,D+k,-300,1,8) for j in range(M) for k in range(M) if j!=k]
        n=Network(D+M,edges,self.dt,recurrent=True)
        for j in range(M):n.cells[D+j].params['threshold']=-50+float(self.theta[j]*6)
        n.run(20,list(x*440)+[0.]*M).run(20,[0.]*(D+M))
        return np.array([len(s) for s in n.spikes[D:]],float),n
    def train(self,x):
        a,n=self.response(x);pre=np.array([len(s) for s in n.spikes[:D]],float);pre/=max(1.,pre.max());post=a/max(1.,a.max())
        if self.vmode=='temporal':
            # local trace reinforces features persisting across successive views;
            # previous state decays, no reset/labels at object boundary.
            p=pre*(.3+.7*self.pretrace)
            q=np.maximum(post,.35*self.prev)
        else:p=pre;q=post
        self.w+=.065/(1+2*self.meta)*q[:,None]*(p[None,:]-3*self.w)
        self.w=np.maximum(.001,self.w);self.w/=self.w.sum(axis=1,keepdims=True)
        self.meta=np.minimum(2,.985*self.meta+.05*q[:,None]*pre[None,:])
        self.theta=np.clip(.995*self.theta+.012*(post-.15),0,.4)
        self.pretrace=.3*self.pretrace+.7*pre;self.prev=.3*self.prev+.7*post
        return a
def ordered(phase):
    # environmental schedule: adjacency alternates views of one object; no target given to model
    groups={}
    for c,k,x in phase:groups.setdefault(c,{0:[],1:[]})[k].append(x)
    out=[]
    for c in groups:
        for a,b in zip(groups[c][0],groups[c][1]):out.extend((a,b))
    return out
for mode,sc in [('temporal',1250),('temporal',1400),('ordinary',1250)]:
 try:
    tr,ref,te,*_=environment(12345);e=TemporalEncoder(12345,mode,.1,sc)
    for x in ordered(tr[0]):e.train(x)
    old=centroids(observe(e,ref),(0,1))
    for x in ordered(tr[1]):e.train(x)
    met=metrics(observe(e,te),centroids(observe(e,ref)),old)
    print(mode,sc,[(k,v['correct'],v['old_frozen'],v['new_correct'],v['silent']) for k,v in met.items()],flush=True)
 except Exception as e: print(mode,sc,'STOP',e,flush=True)
