"""Paired checks and simple recency baseline for DS-E012-E."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
p=Path(__file__).with_name('dendrite-controls.py');s=importlib.util.spec_from_file_location('e',p);e=importlib.util.module_from_spec(s);s.loader.exec_module(e)
d=json.loads(p.with_name('dendrite-controls.json').read_text());assert len(d['rows'])==120
summary={}
for family in ('cyclic','noncyclic','null'):
    get=lambda m:[r for r in d['rows'] if r['family']==family and r['mode']==m]
    a=get('A_point');b=get('D_competitive');delta=np.array([y['accuracy']-x['accuracy'] for x,y in zip(a,b)]);rec=[];upper=[]
    for r in a:
        x,c,y,p=e.generate(r['seed'],10000,family);tab=np.ones((6,3))/3;hits=[]
        for xx,yy in zip(x,y):
            hits.append(e.b.acc(tab[xx],yy));tab[xx]*=.7;tab[xx,yy]+=.3
        rec.append(np.mean(hits))
        if family!='null':upper.append(np.max(np.eye(3)[p.argmax(axis=2)].sum(axis=0),axis=1).mean()/3)
    summary[family]=dict(delta_D_A=float(delta.mean()),delta_seed_sd=float(delta.std(ddof=1)),wins=int(sum(delta>0)),recency_03=float(np.mean(rec)),context_independent_modal_upper=float(np.mean(upper)) if upper else None)
for mode in e.MODES:
    net=e.Net(530003,mode);_,_,_,p=e.generate(530003,20,'cyclic');h=e.d.histories(p,91,2);feat=e.feature(net,h)
    for i in range(len(h[0])):
        n=e.Net(530003,mode)
        for x,y in zip(h[1][i,:40],h[2][i,:40]):n.observe(x,y,False)
        assert np.max(np.abs(n.r-feat[i]))<1e-12
summary['scalar_batched_checks']=24
Path(sys.argv[1]).write_text(json.dumps(summary,indent=2,allow_nan=False))
print(summary)
