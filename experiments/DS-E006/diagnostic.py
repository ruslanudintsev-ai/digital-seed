"""External sensory-information diagnostic; never used to train encoder."""
from digital_seed.generalization import *
for seed in SEEDS:
    tr,ref,tests,*_=environment(seed)
    rr=[dict(label=c,response=x.tolist()) for c,k,x in ref]
    tt=[dict(label=c,stress=s,context=k,response=x.tolist()) for c,k,s,x in tests]
    m=metrics(tt,centroids(rr),centroids(rr,(0,1)))
    print(seed,[m[s]['correct'] for s in NOISE])
