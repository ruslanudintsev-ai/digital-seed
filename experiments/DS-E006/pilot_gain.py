from digital_seed.generalization import *
from digital_seed.synapse import Network,Edge
import itertools
class GainEncoder(InvariantEncoder):
    def __init__(self,seed,mode,dt,scale,theta_gain):
        super().__init__(seed,mode,True,dt);self.scale=scale;self.theta_gain=theta_gain
    def response(self,x,raw=False):
        edges=[Edge(i,D+j,float(min(500,self.scale*self.w[j,i])),1,8) for j in range(M) for i in range(D)]
        if self.mode!='fixed':
            edges += [Edge(D+j,D+k,-300,1,8) for j in range(M) for k in range(M) if j!=k]
        n=Network(D+M,edges,self.dt,recurrent=True)
        for j in range(M):
            n.cells[D+j].params['threshold']=-50+float(self.theta[j]*self.theta_gain)
        n.run(20,list(x*440)+[0.]*M).run(20,[0.]*(D+M))
        return np.array([len(s) for s in n.spikes[D:]],float),n
def run(mode,scale,theta_gain):
    tr,ref,te,*_=environment(12345);e=GainEncoder(12345,mode,.1,scale,theta_gain)
    for _,_,x in tr[0]:e.train(x)
    old=centroids(observe(e,ref),(0,1))
    for _,_,x in tr[1]:e.train(x)
    refs=centroids(observe(e,ref));m=metrics(observe(e,te),refs,old)
    return [(k,v['correct'],v['old_frozen'],v['new_correct'],v['silent']) for k,v in m.items()]
for mode,sc,g in [('fixed',1600,0),('adapted',1600,6),('adapted',1750,6),('adapted',1600,12),('homeostasis',1600,6)]:
 try:print(mode,sc,g,run(mode,sc,g),flush=True)
 except (ValueError,ArithmeticError) as e: print(mode,sc,g,'STOP',e,flush=True)
