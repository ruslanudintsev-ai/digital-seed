"""Replay published two-input ALL script, plus a single disabled-annealing control."""
import os,sys,types,runpy,json,hashlib,contextlib,io,pathlib,time
import numpy as np
sys.modules['winsound']=types.ModuleType('winsound') # unused in selected script
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
src=pathlib.Path('ALL_rule_two_inputs_histograms_Figs_4B_and_5.py');code=src.read_text();rows=[]
# Keep plot files local; no upstream source edited. Suppress only file output for repeated runs.
original_save=plt.savefig
plt.savefig=lambda *a,**k:None
for seed in (1,2,3,4,5,6,7,8,9,10):
    for mode in ('original','no_annealing'):
        np.random.seed(seed)
        start=time.time();s=code
        if mode=='no_annealing':
            assert s.count('anneal=0.1 #annealing rate')==1
            s=s.replace('anneal=0.1 #annealing rate','anneal=0.0 #annealing rate')
        d={'__name__':'__main__','__file__':str(src)}
        with contextlib.redirect_stdout(io.StringIO()):exec(compile(s,str(src),'exec'),d)
        arr=d['firing_nos'];test=arr[-1000:];both=(test[:,7]>0)&(test[:,8]>0);positive=test[:,6]>.5;acc=(both==positive).mean()
        assert np.isclose(acc,1-d['errors']);assert np.allclose(arr[-1000:,4:6],arr[-1001,4:6]);assert np.isfinite(arr).all()
        row=dict(seed=seed,mode=mode,accuracy=float(acc),false_positive=float(d['false_pos']),false_negative=float(d['false_neg']),mean_both=float(test[both,6].mean()),mean_single=float(test[~both,6].mean()),mean_w=arr[-1,4:6].tolist(),final_eta=float(arr[-1,3]),n_both=int(both.sum()),runtime_s=time.time()-start)
        rows.append(row);print(row,flush=True)
        if seed==1 and mode=='original':np.savez_compressed(pathlib.Path(sys.argv[1]).with_suffix('.npz'),trace=arr)
        pathlib.Path(sys.argv[1]).write_text(json.dumps(dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),rows=rows),indent=2,allow_nan=False))
