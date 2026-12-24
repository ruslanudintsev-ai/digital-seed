import json, numpy as np, importlib.util
from pathlib import Path
p=Path('experiments/DS-E013-A/sequential-all.py');s=importlib.util.spec_from_file_location('a',p);a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
d=json.load(open('experiments/DS-E013-B/branch-capture.json'));out={}
for fam in ('disjoint','overlap'):
    rr=[r for r in d['rows'] if r['family']==fam and r['mode']=='raw_winner'];fr=[];fpa=[];changes=[]
    for r in rr:
        A=r['checks'][0];w=np.array(A['weights']);eta=np.array(A['eta']);x=a.stream(r['seed']+800,tuple(sorted((lambda p: p[2:] if fam=='disjoint' else p[1:3])(np.random.default_rng(r['seed']).permutation(4).tolist()))));pair=(x>0).sum(axis=1)>1;z=x@w.T;winners=z.argmax(axis=1);frozen=eta[winners]<1e-12
        fr.append([frozen[~pair].mean(),frozen[pair].mean()]);changes.append(np.max(np.abs(np.array(r['checks'][1]['weights'])-w),axis=1).tolist())
    out[fam]={'initial_B_frozen_winner_single_pair':np.mean(fr,axis=0).tolist(),'per_seed':fr,'max_weight_changes_by_branch':changes}
print(out['disjoint']['initial_B_frozen_winner_single_pair'],out['overlap']['initial_B_frozen_winner_single_pair']);Path('experiments/DS-E013-B/initial-capture.json').write_text(json.dumps(out,indent=2))
