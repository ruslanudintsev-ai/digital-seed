from digital_seed.memory_c import *
import itertools
def build(seed,dt,mode,cap=1000):
 n=build_b(seed,'hebb',dt);n.scaling=[];n.state=[0.]*30;n.mode=mode;n.cap=cap
 return n
def train(n,p):
 old=weights(n)
 # preserve acquisition until synapse exceeds maturity threshold, then continuous soft resistance to weakening
 exposure_b(n,p)
 for i,r in enumerate(n.rules[:30]):
  n.state[i]=.98*n.state[i]+.02*max(0,(r.w-200)/150)
 for j in range(6):
  ix=[k for k,e in enumerate(n.edges) if e.target==j and e.source<6]
  tot=sum(n.rules[k].w for k in ix)
  if tot>n.cap:
   if n.mode:
    excess=tot-n.cap
    for _ in range(5):
     denom=sum(n.rules[k].w/(1+n.mode*n.state[k]) for k in ix)
     if denom<=0 or excess<=1e-9:break
     for k in ix:n.rules[k].w=max(0,n.rules[k].w-excess*(n.rules[k].w/(1+n.mode*n.state[k]))/denom)
     excess=sum(n.rules[k].w for k in ix)-n.cap
   else:
    for k in ix:n.rules[k].w*=n.cap/tot
 n.rows=[n.sample()];n.inputs.clear()
def hits(n,ps):
 out=[]
 for i,p in enumerate(ps):
  es=[]
  for k in p:
   c=tuple(j for j in p if j!=k)
   if sum(set(c)<=set(q) for q in ps)>1:continue
   es.append(score_b(probe_b(n,c),p,c)['exact'])
  out.append((sum(es),len(es)))
 return out
if __name__=='__main__':
 for strength,cap in itertools.product((1,3,6),(950,1000)):
  n=build(12345,.1,strength,cap);p,_=design_b(12345)
  try:
   for i,k in enumerate(('A','B','C')):
    for _ in range(40):train(n,p[k])
    print(strength,cap,k,hits(n,[p[j] for j in ('A','B','C')[:i+1]]),flush=True)
  except ArithmeticError as e:print(strength,cap,'STOP',e,flush=True)
